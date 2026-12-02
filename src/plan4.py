#!/usr/bin/env python3
"""G: control cruzado de arquitectura con GPT-2 (124M).

GPT-2 es post-norm, LayerNorm con sesgo, MLP GELU y Conv1D (pesos traspuestos:
shape (in, out)). Si el mecanismo es el gauge del junction norm->linear y no
algo especifico de RMSNorm/SwiGLU, la misma cuantificacion debe aparecer aqui.

  G1  gauge en las 12 capas (sigma=ln2) -> B_mid, y tras canonicalizar -> 0
  G2  dosis-respuesta en sigma
  G3  permutacion del MLP (c_fc cols / c_proj rows)

Salida: plan4.jsonl
"""
import os, re, json, math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan4.jsonl")
MODEL = os.environ.get("GPT2_ID", "gpt2")
CORPUS = os.environ.get("GQ_CORPUS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus"))
NLAYER = 12


def jlog(obj):
    with open(OUT, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def build_blocks(tok, n_tokens=1024, seq_len=64):
    srcs = [("wiki_Large_language_model.txt", 0), ("wiki_Large_language_model.txt", 1024),
            ("wiki_Linear_algebra.txt", 0), ("wiki_Linear_algebra.txt", 1024),
            ("wiki_ann.txt", 0), ("wiki_transformer.txt", 0),
            ("wiki_Cross-entropy.txt", 0), ("wiki_Perplexity.txt", 0)]
    blocks = []
    for fn, start in srcs:
        path = os.path.join(CORPUS, fn)
        if not os.path.exists(path):
            continue
        txt = open(path, encoding="utf-8").read()
        ids = tok(txt, add_special_tokens=False, return_tensors="pt").input_ids[0]
        if ids.numel() < start + n_tokens:
            continue
        blocks.append((f"{fn}@{start}", ids[start:start + n_tokens].reshape(-1, seq_len)))
    return blocks


def evaluate(model, ids):
    ids = ids.to(torch.long)
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits.float()
    sl = logits[:, :-1, :]
    lab = ids[:, 1:]
    V = sl.shape[-1]
    ce = F.cross_entropy(sl.reshape(-1, V), lab.reshape(-1), reduction="none")
    pred = sl.argmax(-1)
    return {"ce": round(ce.mean().item(), 6),
            "top1": round(100.0 * (pred == lab).float().mean().item(), 4)}


# ---------------- transforms sobre state_dict ----------------
def gauge_tf(sd, sigma, layers, seed=2026):
    """Gauge en GPT-2: (g, b, W) -> (lam*g, lam*b, W/lam).

    LayerNorm con sesgo: y = LN(x)*g + b. Para que W'y' = Wy hace falta
    escalar g Y b por lam, y dividir las filas de la lineal consumidora.
    Sin tocar b el transform no es exacto (lo medimos: 0.73 nats a sigma=ln2).
    """
    rng = np.random.default_rng(seed)
    lams = {}
    for L in layers:
        lams[L] = (torch.from_numpy(np.exp(rng.normal(0, sigma, 768))).float(),
                   torch.from_numpy(np.exp(rng.normal(0, sigma, 768))).float())
    out = dict(sd)
    for L in layers:
        for lam, ln, w in ((lams[L][0], "ln_1", "attn.c_attn"),
                           (lams[L][1], "ln_2", "mlp.c_fc")):
            out[f"transformer.h.{L}.{ln}.weight"] = sd[f"transformer.h.{L}.{ln}.weight"] * lam
            kb = f"transformer.h.{L}.{ln}.bias"
            if kb in sd:
                out[kb] = sd[kb] * lam
            kw = f"transformer.h.{L}.{w}.weight"
            out[kw] = sd[kw] / lam[:, None]
    return out, lams


def canon(sd):
    """Forma canonica: gains a 1, bias/g, filas de la lineal consumidora x g."""
    out = dict(sd)
    for L in range(NLAYER):
        for ln, w in (("ln_1", "attn.c_attn"), ("ln_2", "mlp.c_fc")):
            k = f"transformer.h.{L}.{ln}.weight"
            g = sd[k]
            out[k] = torch.ones_like(g)
            kb = f"transformer.h.{L}.{ln}.bias"
            if kb in sd:
                out[kb] = sd[kb] / g
            kw = f"transformer.h.{L}.{w}.weight"
            out[kw] = sd[kw] * g[:, None]
    # ln_f NO se canonicaliza: su consumidor es lm_head (atado a wte) y
    # reescalarlo rompe los embeddings. Un junction suelto no aporta nada.
    return out


def perm_tf(sd, seed=2026):
    """Permutacion consistente del intermedio MLP: c_fc cols + bias, c_proj rows."""
    out = dict(sd)
    for L in range(NLAYER):
        kf = f"transformer.h.{L}.mlp.c_fc.weight"
        n = sd[kf].shape[1]
        pi = torch.from_numpy(np.random.default_rng(seed + L).permutation(n))
        out[kf] = sd[kf][:, pi]
        out[f"transformer.h.{L}.mlp.c_fc.bias"] = sd[f"transformer.h.{L}.mlp.c_fc.bias"][pi]
        kp = f"transformer.h.{L}.mlp.c_proj.weight"
        out[kp] = sd[kp][pi, :]
    return out


def mix(sd_a, sd_b, alpha):
    if alpha <= 0:
        return sd_a
    if alpha >= 1:
        return sd_b
    return {k: torch.lerp(sd_a[k], sd_b[k], alpha) for k in sd_a}


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    blocks = build_blocks(tok)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32,
                                                 attn_implementation="eager")
    model.eval()
    print(f"[blocks] {len(blocks)}", flush=True)
    sd0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    name, ids = blocks[0]
    base = evaluate(model, ids)
    jlog({"phase": "g0", "what": "baseline", "model": MODEL, "block": name, **base})
    ce0 = base["ce"]
    all_layers = list(range(NLAYER))

    def run(tag, sd_end, alpha=0.5):
        model.load_state_dict(mix(sd0, sd_end, alpha))
        return evaluate(model, ids)

    # --- exactitud del endpoint
    sd_g, lams = gauge_tf(sd0, math.log(2), all_layers)
    ep = run("ep", sd_g, 1.0)
    jlog({"phase": "g1", "what": "endpoint_gauged", "dce": round(ep["ce"] - ce0, 8), **ep})

    # --- naive vs canonicalizado
    mid = run("mid", sd_g, 0.5)
    jlog({"phase": "g1", "what": "naive_mid", "ce_mid": mid["ce"],
          "B_mid": round(mid["ce"] - ce0, 6), **mid})
    sd_gc = canon(sd_g)
    sd0c = canon(sd0)
    model.load_state_dict(mix(sd0c, sd_gc, 0.5))
    cmc = evaluate(model, ids)
    model.load_state_dict(sd0c)
    c0 = evaluate(model, ids)
    jlog({"phase": "g1", "what": "canon_mid", "ce_mid": cmc["ce"],
          "ce0": c0["ce"], "B_mid": round(cmc["ce"] - c0["ce"], 6), **cmc})

    # --- dosis
    for sigma in [0.1, 0.25, 0.5, math.log(2), 1.0]:
        sd_s, lm = gauge_tf(sd0, sigma, all_layers)
        e1 = run("dose", sd_s, 1.0)
        m = run("dose", sd_s, 0.5)
        g = []
        for L in all_layers:
            for lam in lm[L]:
                g.extend(((1 + lam) ** 2 / (4 * lam)).tolist())
        jlog({"phase": "g2", "sigma": round(sigma, 6),
              "dce_endpoint": round(e1["ce"] - ce0, 8),
              "B_mid": round(m["ce"] - ce0, 6), "top1_mid": m["top1"],
              "g_mean": round(float(np.mean(g)), 6)})

    # --- profundidad: 1, 4, 12 capas con sigma=ln2
    for nl in (1, 4, NLAYER):
        sd_s, lm = gauge_tf(sd0, math.log(2), list(range(nl)))
        e1 = run("depth", sd_s, 1.0)
        m = run("depth", sd_s, 0.5)
        jlog({"phase": "g4", "n_layers": nl, "sigma": round(math.log(2), 6),
              "dce_endpoint": round(e1["ce"] - ce0, 8),
              "B_mid": round(m["ce"] - ce0, 6), "top1_mid": m["top1"]})

    # --- permutacion
    sd_p = perm_tf(sd0)
    e1 = run("perm", sd_p, 1.0)
    m = run("perm", sd_p, 0.5)
    jlog({"phase": "g3", "what": "perm", "dce_endpoint": round(e1["ce"] - ce0, 8),
          "B_mid": round(m["ce"] - ce0, 6), "top1_mid": m["top1"]})

    model.load_state_dict(sd0)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
