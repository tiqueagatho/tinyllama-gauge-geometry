#!/usr/bin/env python3
"""Reproduccion controlada del paper TinyLlama interpolation/gauge.

Fases:
  barrier : CE(alpha), top-1, entropia en N bloques de 1024 tokens (16x64).
  perm    : control positivo FFN (pi_L = rng(2026+L)) + recuperacion coseno.
  gamma   : gauge continuo gamma (capa 0 y todas) -> test de B_mid.
  canon   : ||dW|| antes/despues de canonicalizar gamma + barrera.
"""
import os, sys, json, re, math, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors import safe_open

ROOT = os.path.dirname(os.path.abspath(__file__))
# El repo guarda los scripts en src/ y los modelos en ./models; el arnes original
# tenia todo en el mismo directorio. Se acepta cualquier layout via GQ_ROOT.
_LOCAL_MODELS = os.path.join(ROOT, "models")
if not os.path.isdir(_LOCAL_MODELS):
    ROOT = os.environ.get("GQ_ROOT", os.path.dirname(ROOT))
BASE = os.path.join(ROOT, "models", "base")
CHAT = os.path.join(ROOT, "models", "chat")
BSF = os.path.join(BASE, "model.safetensors")
CSF = os.path.join(CHAT, "model.safetensors")
OUT = os.path.join(ROOT, "results.jsonl")

torch.set_num_threads(int(os.environ.get("THREADS", "24")))
torch.set_grad_enabled(False)
torch.manual_seed(0)


def jlog(obj):
    with open(OUT, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def rss_gb():
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / 1e9, 3)
    except Exception:
        return None


class Lerp:
    """Interpola por tensor leyendo ambos endpoints con mmap."""
    def __init__(self, bpath, cpath):
        self.b = safe_open(bpath, framework="pt", device="cpu")
        self.c = safe_open(cpath, framework="pt", device="cpu")
        self.keys = sorted(self.b.keys())
        assert set(self.keys) == set(self.c.keys()), "key mismatch"

    def apply(self, model, alpha, base_tf=None, chat_tf=None):
        sd = model.state_dict()
        for k in self.keys:
            if k not in sd:
                continue
            bt = self.b.get_tensor(k)
            ct = self.c.get_tensor(k)
            if bt.dtype != torch.float32:
                bt = bt.float()
            if ct.dtype != torch.float32:
                ct = ct.float()
            if base_tf is not None:
                bt = base_tf(k, bt)
            if chat_tf is not None:
                ct = chat_tf(k, ct)
            if alpha <= 0.0:
                out = bt
            elif alpha >= 1.0:
                out = ct
            else:
                out = torch.lerp(bt, ct, alpha)
            sd[k].copy_(out)


def load_model():
    t0 = time.time()
    m = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.float32, attn_implementation="eager"
    )
    m.eval()
    m.config.use_cache = False
    print(f"[model] loaded in {time.time()-t0:.1f}s rss={rss_gb()}GB", flush=True)
    return m


def tokenizer():
    return AutoTokenizer.from_pretrained(CHAT)


def build_blocks(tok, n_tokens=1024, seq_len=64):
    srcs = [
        ("wiki_Large_language_model.txt", 0),
        ("wiki_Large_language_model.txt", 1024),
        ("wiki_Linear_algebra.txt", 0),
        ("wiki_Linear_algebra.txt", 1024),
        ("wiki_ann.txt", 0),
        ("wiki_transformer.txt", 0),
        ("wiki_Cross-entropy.txt", 0),
        ("wiki_Perplexity.txt", 0),
    ]
    blocks = []
    for fn, start in srcs:
        path = os.path.join(ROOT, "corpus", fn)
        if not os.path.exists(path):
            continue
        txt = open(path, encoding="utf-8").read()
        ids = tok(txt, add_special_tokens=False, return_tensors="pt").input_ids[0]
        if ids.numel() < start + n_tokens:
            print(f"[block] skip {fn}@{start}: {ids.numel()} tok", flush=True)
            continue
        chunk = ids[start:start + n_tokens].reshape(-1, seq_len)
        blocks.append((f"{fn}@{start}", chunk))
    return blocks


def evaluate(model, ids):
    ids = ids.to(torch.long)
    B, T = ids.shape
    out = model(input_ids=ids, use_cache=False)
    logits = out.logits.float()
    sl = logits[:, :-1, :]
    lab = ids[:, 1:]
    V = sl.shape[-1]
    flat = sl.reshape(-1, V)
    ce_seq = F.cross_entropy(flat, lab.reshape(-1), reduction="none").reshape(B, T - 1).mean(dim=1)
    logp = torch.log_softmax(sl, dim=-1)
    ent = (-(logp.exp() * logp).sum(-1)).mean().item()
    pred = sl.argmax(-1)
    correct = (pred == lab).sum().item()
    n = lab.numel()
    return {
        "ce": round(ce_seq.mean().item(), 6),
        "ce_seq": [round(x, 6) for x in ce_seq.tolist()],
        "top1": round(100.0 * correct / n, 4),
        "entropy": round(ent, 6),
        "n_pred": n,
    }


def barrier(alpha, ce0, ce1):
    return round(ce0 - 0.5 * (ce0 + ce1), 6)


def summary_grid(rows):
    ce = {r["alpha"]: r["ce"] for r in rows}
    top = {r["alpha"]: r["top1"] for r in rows}
    ce0, ce1 = ce[0.0], ce[1.0]
    b_mid = ce[0.5] - 0.5 * (ce0 + ce1)
    b_max = max(ce.values()) - 0.5 * (ce0 + ce1)
    h = max(ce.values()) - max(ce0, ce1)
    return {
        "ce0": ce0, "ce1": ce1, "ce_mid": ce[0.5],
        "B_mid": round(b_mid, 6),
        "B_max_grid": round(b_max, 6),
        "h_true_barrier": round(h, 6),
        "top1_mid_minus_avg": round(top[0.5] - 0.5 * (top[0.0] + top[1.0]), 4),
    }


# ---------------- permutation control ----------------
def perm_for_layer(L, n):
    return torch.from_numpy(np.random.default_rng(2026 + L).permutation(n))


def make_perm_tf(inverse=False):
    def f(k, t):
        m = re.match(r"model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight", k)
        if not m:
            return t
        L = int(m.group(1)); kind = m.group(2)
        if kind == "down_proj":
            n = t.shape[1]
            pi = perm_for_layer(L, n)
            if inverse:
                inv = torch.empty_like(pi); inv[pi] = torch.arange(n)
                return t[:, inv]
            return t[:, pi]
        n = t.shape[0]
        pi = perm_for_layer(L, n)
        if inverse:
            inv = torch.empty_like(pi); inv[pi] = torch.arange(n)
            return t[inv, :]
        return t[pi, :]
    return f


def cosine_match(A, B, chunk=512):
    """Para cada fila de A, indice de la fila de B con mayor coseno."""
    An = A / A.norm(dim=1, keepdim=True).clamp_min(1e-12)
    Bn = B / B.norm(dim=1, keepdim=True).clamp_min(1e-12)
    out = []
    for i in range(0, A.shape[0], chunk):
        sim = An[i:i + chunk] @ Bn.T
        out.append(sim.argmax(dim=1))
    return torch.cat(out)


def recover_perm(bsf, csf, layer, use_up=False):
    gate = csf.get_tensor(f"model.layers.{layer}.mlp.gate_proj.weight").float()
    pi = perm_for_layer(layer, gate.shape[0])
    target = gate[pi, :]
    B = gate
    if use_up:
        up = csf.get_tensor(f"model.layers.{layer}.mlp.up_proj.weight").float()
        target = torch.cat([target / target.norm(dim=1, keepdim=True),
                            up[pi, :] / up[pi, :].norm(dim=1, keepdim=True)], dim=1)
        B = torch.cat([gate / gate.norm(dim=1, keepdim=True),
                       up / up.norm(dim=1, keepdim=True)], dim=1)
    rec = cosine_match(target, B)
    exact = int((rec == pi).sum().item())
    n = pi.numel()
    # colisiones: filas de B elegidas mas de una vez
    uniq = torch.unique(rec).numel()
    return {"layer": layer, "n": n, "exact": exact, "frac_exact": exact / n,
            "collisions": n - uniq}


# ---------------- gamma gauge ----------------
def make_gamma_tf(layers, sigma, seed=2026, norm_only=False):
    rng = np.random.default_rng(seed)
    lams = {}
    for L in sorted(layers):
        lams[L] = (
            torch.from_numpy(np.exp(rng.normal(0, sigma, 2048))).float(),
            torch.from_numpy(np.exp(rng.normal(0, sigma, 2048))).float(),
        )

    def f(k, t):
        m = re.match(r"model\.layers\.(\d+)\.(input_layernorm|post_attention_layernorm)\.weight", k)
        if m:
            L = int(m.group(1))
            if L in lams:
                lam = lams[L][0] if m.group(2) == "input_layernorm" else lams[L][1]
                return t * lam
            return t
        if norm_only:
            return t
        m2 = re.match(r"model\.layers\.(\d+)\.(self_attn\.[qkv]_proj|mlp\.(gate|up)_proj)\.weight", k)
        if m2:
            L = int(m2.group(1))
            if L in lams:
                lam = lams[L][0] if m2.group(2).startswith("self_attn") else lams[L][1]
                return t / lam[None, :]
        return t
    return f, lams


def make_canon_tf(reader, norm_only=False):
    def f(k, t):
        if k.endswith("input_layernorm.weight") or k.endswith("post_attention_layernorm.weight") or k == "model.norm.weight":
            return torch.ones_like(t)
        if norm_only:
            return t
        m = re.match(r"model\.layers\.(\d+)\.(self_attn\.[qkv]_proj|mlp\.(gate|up)_proj)\.weight", k)
        if m:
            L = int(m.group(1))
            gk = f"model.layers.{L}." + ("input_layernorm.weight" if m.group(2).startswith("self_attn") else "post_attention_layernorm.weight")
            g = reader(gk).float()
            return t * g[None, :]
        if k == "lm_head.weight":
            g = reader("model.norm.weight").float()
            return t * g[None, :]
        return t
    return f


def delta_norm(bpath, cpath, canon=None):
    b = safe_open(bpath, framework="pt", device="cpu")
    c = safe_open(cpath, framework="pt", device="cpu")
    readers = {"b": lambda k: b.get_tensor(k), "c": lambda k: c.get_tensor(k)}
    tot = 0.0
    for k in sorted(b.keys()):
        bt = b.get_tensor(k).float()
        ct = c.get_tensor(k).float()
        if canon:
            bt = canon["b"](k, bt)
            ct = canon["c"](k, ct)
        d = (ct - bt).double()
        tot += float((d * d).sum())
    return math.sqrt(tot)


# ---------------- fases ----------------
def phase_barrier(model, tok, blocks, alphas):
    lerp = Lerp(BSF, CSF)
    for name, ids in blocks:
        rows = []
        for a in alphas:
            lerp.apply(model, a)
            r = evaluate(model, ids)
            r.update(block=name, alpha=a, phase="barrier", rss=rss_gb())
            jlog(r)
            rows.append(r)
        s = summary_grid(rows)
        s.update(block=name, phase="barrier_summary")
        jlog(s)


def phase_perm(model, tok, blocks, alphas):
    name, ids = blocks[0]
    lerp = Lerp(CSF, CSF)
    # baseline chat
    lerp.apply(model, 1.0)
    base_eval = evaluate(model, ids)
    jlog({"phase": "perm", "what": "chat_baseline", **base_eval})
    # endpoint invariance con permutacion
    lerp.apply(model, 1.0, chat_tf=make_perm_tf())
    perm_eval = evaluate(model, ids)
    jlog({"phase": "perm", "what": "permuted_endpoint", "dce": round(perm_eval["ce"] - base_eval["ce"], 8), **perm_eval})
    # barrera cruda
    rows = []
    for a in alphas:
        lerp.apply(model, a, chat_tf=make_perm_tf())
        r = evaluate(model, ids)
        r.update(alpha=a, phase="perm_raw")
        jlog(r)
        rows.append(r)
    jlog({"phase": "perm_summary_raw", **summary_grid(rows)})
    # recuperacion
    csf = safe_open(CSF, framework="pt", device="cpu")
    for use_up in (False, True):
        recs = [recover_perm(None, csf, L, use_up) for L in range(22)]
        exacts = sum(r["exact"] for r in recs)
        ns = sum(r["n"] for r in recs)
        coll = sum(r["collisions"] for r in recs)
        jlog({"phase": "perm_match", "use_up": use_up, "layers": 22,
              "frac_exact": round(exacts / ns, 6), "collisions": coll,
              "per_layer": recs})
    # barrera alineada (chat vs chat) -> debe ser 0 exacto
    rows = []
    for a in alphas:
        lerp.apply(model, a, chat_tf=make_perm_tf(inverse=True))
        r = evaluate(model, ids)
        r.update(alpha=a, phase="perm_aligned")
        jlog(r)
        rows.append(r)
    jlog({"phase": "perm_summary_aligned", **summary_grid(rows)})


def phase_gamma(model, tok, blocks, alphas, sigma, layers):
    name, ids = blocks[0]
    lerp = Lerp(CSF, CSF)
    # baseline
    lerp.apply(model, 1.0)
    base_eval = evaluate(model, ids)
    jlog({"phase": "gamma", "what": "chat_baseline", "layers": str(layers), "sigma": sigma, **base_eval})
    tf, lams = make_gamma_tf(layers, sigma)
    # invariancia de endpoint
    lerp.apply(model, 1.0, chat_tf=tf)
    g_eval = evaluate(model, ids)
    jlog({"phase": "gamma", "what": "gauged_endpoint", "dce": round(g_eval["ce"] - base_eval["ce"], 8), **g_eval})
    # prediccion teorica: multiplicador compuesto g(lam) = (1+lam)^2/(4 lam)
    import statistics
    gs = []
    for L in sorted(layers):
        for lam in lams[L]:
            gs.extend(((1 + lam) ** 2 / (4 * lam)).tolist())
    print(f"[gamma] g(lam): min={min(gs):.4f} med={statistics.median(gs):.4f} max={max(gs):.4f}", flush=True)
    rows = []
    for a in alphas:
        lerp.apply(model, a, chat_tf=tf)
        r = evaluate(model, ids)
        r.update(alpha=a, phase="gamma_interp", layers=str(layers), sigma=sigma)
        jlog(r)
        rows.append(r)
    s = summary_grid(rows)
    s.update(phase="gamma_summary", layers=str(layers), sigma=sigma,
             g_min=round(min(gs), 6), g_med=round(statistics.median(gs), 6), g_max=round(max(gs), 6))
    jlog(s)


def phase_canon(model, tok, blocks, alphas):
    name, ids = blocks[0]
    bsf = safe_open(BSF, framework="pt", device="cpu")
    csf = safe_open(CSF, framework="pt", device="cpu")
    db = delta_norm(BSF, CSF)
    jlog({"phase": "canon", "what": "deltaW_raw", "norm": round(db, 6)})
    canon = {"b": make_canon_tf(lambda k: bsf.get_tensor(k)),
             "c": make_canon_tf(lambda k: csf.get_tensor(k))}
    dc = delta_norm(BSF, CSF, canon=canon)
    jlog({"phase": "canon", "what": "deltaW_canon", "norm": round(dc, 6),
          "fraction": round(dc / db, 6)})
    lerp = Lerp(BSF, CSF)
    rows = []
    for a in alphas:
        lerp.apply(model, a, base_tf=canon["b"], chat_tf=canon["c"])
        r = evaluate(model, ids)
        r.update(alpha=a, phase="canon_interp")
        jlog(r)
        rows.append(r)
    jlog({"phase": "canon_summary", **summary_grid(rows)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    choices=["all", "barrier", "perm", "gamma", "canon"])
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=math.log(2))
    ap.add_argument("--gamma-layers", default="0", help="'0' | 'all'")
    args = ap.parse_args()

    if os.environ.get("RESET") == "1":
        open(OUT, "w").close()
    elif not os.path.exists(OUT):
        open(OUT, "a").close()
    tok = tokenizer()
    blocks = build_blocks(tok)[: args.blocks]
    print(f"[blocks] {len(blocks)}: " + ", ".join(n for n, _ in blocks), flush=True)
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    model = load_model()

    if args.phase in ("all", "barrier"):
        phase_barrier(model, tok, blocks, alphas)
    if args.phase in ("all", "perm"):
        phase_perm(model, tok, blocks, alphas)
    if args.phase in ("all", "gamma"):
        if args.gamma_layers == "all":
            layers = list(range(22))
        else:
            layers = [int(x) for x in args.gamma_layers.split(",")]
        phase_gamma(model, tok, blocks, alphas, args.sigma, layers)
    if args.phase in ("all", "canon"):
        phase_canon(model, tok, blocks, alphas)
    print("[done] rss=" + str(rss_gb()) + "GB", flush=True)


if __name__ == "__main__":
    main()
