#!/usr/bin/env python3
"""Fase 3: los tres experimentos que cierran el argumento del paper.

D1  dosis-respuesta del gauge continuo: B_mid(sigma, n_layers)
    Ambos endpoints son el MISMO modelo (chat). Uno se perturba con el gauge
    continuo de LayerNorm (lambda_c = exp(sigma * N(0,1)) per channel), que
    preserva la funcion EXACTAMENTE. Cualquier barrera medida es puramente
    artefacto de coordenadas, sin cambio de funcion.
    Prediccion teorica: multiplicador efectivo g(lam) = (1+lam)^2 / (4 lam) >= 1.

D2  barrera vs fraccion de permutacion recuperada f in {1.0,...,0.5}
    Endpoint B = sigma(A) con sigma = pi_hat o pi^-1, que es una simetria exacta.
    f=1 -> sigma=id -> barrera 0. Responde: cuanto tiene que acertar el matching.

D3  alpha fino (paso 0.125) base<->instruct en 3 bloques: localizar alpha*.

Salida: plan3.jsonl
"""
import os, re, json, math, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

import exp as E

ROOT = E.ROOT
OUT = os.path.join(ROOT, "plan3.jsonl")
CSF = E.CSF
BSF = E.BSF


def jlog(obj):
    with open(OUT, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(json.dumps(obj, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- D1
def d1_gauge_dose(model, ids):
    """B_mid como funcion de (sigma, n_layers). Endpoints = chat, uno gauged."""
    lerp = E.Lerp(CSF, CSF)
    lerp.apply(model, 1.0)
    base = E.evaluate(model, ids)
    ce_base = base["ce"]
    jlog({"phase": "d1", "what": "baseline", "ce": ce_base})

    sigmas = [0.02, 0.05, 0.1, 0.25, 0.5, math.log(2), 1.0]
    layer_counts = [1, 4, 11, 22]
    for nl in layer_counts:
        layers = list(range(nl))
        for sigma in sigmas:
            tf, lams = E.make_gamma_tf(layers, sigma)
            # invariancia de funcion del endpoint gauged (debe ser ~0)
            lerp.apply(model, 1.0, chat_tf=tf)
            ep = E.evaluate(model, ids)
            dce_ep = ep["ce"] - ce_base
            # punto medio
            lerp.apply(model, 0.5, chat_tf=tf)
            mid = E.evaluate(model, ids)
            B = mid["ce"] - ce_base
            # prediccion analitica: media de g(lam) sobre canales/layers
            g = []
            for L in layers:
                for lam in lams[L]:
                    g.extend(((1 + lam) ** 2 / (4 * lam)).tolist())
            g_mean = float(np.mean(g))
            jlog({"phase": "d1", "n_layers": nl, "sigma": round(sigma, 6),
                  "dce_endpoint": round(dce_ep, 8),
                  "ce_mid": mid["ce"], "B_mid": round(B, 6),
                  "top1_mid": mid["top1"], "top1_base": base["top1"],
                  "g_mean": round(g_mean, 6)})


# ---------------------------------------------------------------- D2
def _perm_tf_from_maps(maps):
    """maps[L] = index map sigma (LongTensor n). Aplica sigma consistentemente."""
    def f(k, t):
        m = re.match(r"model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight", k)
        if not m:
            return t
        L = int(m.group(1))
        if L not in maps:
            return t
        s = maps[L]
        if m.group(2) == "down_proj":
            return t[:, s]
        return t[s, :]
    return f


def _recovered_map(pi, f, seed):
    """pi_hat con ~f*n puntos fijos (pi_hat[i]==pi[i]). Sigue siendo permutacion."""
    rng = np.random.default_rng(seed)
    n = pi.numel()
    fixed = rng.random(n) < f
    vals = pi.clone()
    idx = torch.from_numpy(np.where(~fixed)[0])
    if idx.numel() > 1:
        perm = torch.from_numpy(rng.permutation(idx.numel()))
        vals[idx] = vals[idx][perm]
    return vals


def d2_perm_fraction(model, ids):
    lerp = E.Lerp(CSF, CSF)
    lerp.apply(model, 1.0)
    base = E.evaluate(model, ids)
    ce_base = base["ce"]
    jlog({"phase": "d2", "what": "baseline", "ce": ce_base})

    n_layers = 22
    csf = safe_open(CSF, framework="pt", device="cpu")
    dims = {L: int(csf.get_tensor(f"model.layers.{L}.mlp.gate_proj.weight").shape[0])
            for L in range(n_layers)}
    pi = {L: E.perm_for_layer(L, dims[L]) for L in range(n_layers)}
    for f in [1.0, 0.999, 0.99, 0.95, 0.90, 0.75, 0.50, 0.25]:
        maps = {}
        for L in range(n_layers):
            n = dims[L]
            ph = _recovered_map(pi[L], f, seed=2026 + L)
            # sigma = pi_hat o pi^-1 : sigma[j] = pi_hat[pi^-1[j]]
            inv = torch.empty_like(pi[L]); inv[pi[L]] = torch.arange(n)
            maps[L] = ph[inv]
        tf = _perm_tf_from_maps(maps)
        # endpoint: sigma es simetria exacta -> dce ~ 0
        lerp.apply(model, 1.0, chat_tf=tf)
        ep = E.evaluate(model, ids)
        dce_ep = ep["ce"] - ce_base
        lerp.apply(model, 0.5, chat_tf=tf)
        mid = E.evaluate(model, ids)
        # fraccion real de puntos fijos de sigma
        nfix = 0
        for L in range(n_layers):
            nfix += int((maps[L] == torch.arange(dims[L])).sum())
        f_real = nfix / sum(dims.values())
        jlog({"phase": "d2", "f_nominal": f, "f_real": round(f_real, 6),
              "dce_endpoint": round(dce_ep, 8),
              "ce_mid": mid["ce"], "B_mid": round(mid["ce"] - ce_base, 6),
              "top1_mid": mid["top1"]})


# ---------------------------------------------------------------- D3
def d3_alpha_fine(model, blocks, alphas):
    lerp = E.Lerp(BSF, CSF)
    for name, ids in blocks:
        rows = []
        for a in alphas:
            lerp.apply(model, a)
            r = E.evaluate(model, ids)
            r.update(block=name, alpha=round(a, 6), phase="d3")
            jlog(r)
            rows.append(r)
        ce = {r["alpha"]: r["ce"] for r in rows}
        al = sorted(ce)
        amin = min(al, key=lambda a: ce[a])
        ep = min(ce[0.0], ce[1.0])
        jlog({"phase": "d3_summary", "block": name, "alpha_star": amin,
              "ce_at_star": ce[amin], "ce0": ce[0.0], "ce1": ce[1.0],
              "gain_vs_best_endpoint": round(ce[amin] - ep, 6),
              "monotone_increasing": all(ce[al[i]] <= ce[al[i + 1]] + 1e-9
                                         for i in range(len(al) - 1))})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "d1", "d2", "d3"])
    ap.add_argument("--blocks", type=int, default=3)
    args = ap.parse_args()

    tok = E.tokenizer()
    blocks = E.build_blocks(tok)[: args.blocks]
    print(f"[blocks] {len(blocks)}", flush=True)
    model = E.load_model()

    if args.phase in ("all", "d1"):
        d1_gauge_dose(model, blocks[0][1])
    if args.phase in ("all", "d2"):
        d2_perm_fraction(model, blocks[0][1])
    if args.phase in ("all", "d3"):
        alphas = [i / 8 for i in range(9)]
        d3_alpha_fine(model, blocks, alphas)
    print("[done] rss=" + str(E.rss_gb()) + "GB", flush=True)


if __name__ == "__main__":
    main()
