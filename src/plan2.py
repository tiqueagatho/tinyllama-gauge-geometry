#!/usr/bin/env python3
"""Ejecucion del plan H1-H9 sobre TinyLlama base<->chat."""
import os, json, math, argparse, zlib
import numpy as np
import torch
import exp as E
from safetensors import safe_open

OUT = os.path.join(E.ROOT, "plan2.jsonl")


def jlog(obj):
    with open(OUT, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def eval_tokens(model, ids, keep_logits=False):
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    logits = out.logits.float()
    sl = logits[:, :-1, :]
    lab = ids[:, 1:]
    logp = torch.log_softmax(sl, -1)
    nll = -logp.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
    pred = sl.argmax(-1)
    correct = pred == lab
    res = {"ce": round(nll.mean().item(), 6), "top1": round(100 * correct.float().mean().item(), 4),
           "nll": nll.cpu(), "pred": pred.cpu(), "correct": correct.cpu()}
    if keep_logits:
        res["logits"] = sl.cpu()
    return res


def ce_hi(model, ids):
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    logits = out.logits.float()[:, :-1, :]
    lab = ids[:, 1:]
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), lab.reshape(-1)).item()


# ---------------- H1 ----------------
def phase_h1(model, blocks):
    name, ids = blocks[0]
    lerp = E.Lerp(E.CSF, E.CSF)
    j = 0
    s = math.log(2.0)
    lam = torch.ones(2048)
    lam[j] = math.exp(s)

    def tf(k, t):
        pre = "model.layers.0."
        if k == pre + "input_layernorm.weight":
            return t * lam
        if k in (pre + "self_attn.q_proj.weight", pre + "self_attn.k_proj.weight", pre + "self_attn.v_proj.weight"):
            return t / lam[None, :]
        return t

    cap = {}
    hy = model.model.layers[0].input_layernorm.register_forward_hook(lambda m, i, o: cap.__setitem__("y0", o.detach().clone()))
    hq = model.model.layers[0].self_attn.q_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("q0", o.detach().clone()))
    lerp.apply(model, 0.0)
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    hy.remove(); hq.remove()
    W0 = model.model.layers[0].self_attn.q_proj.weight.detach().clone()

    cap2 = {}
    hy2 = model.model.layers[0].input_layernorm.register_forward_hook(lambda m, i, o: cap2.__setitem__("y", o.detach().clone()))
    hq2 = model.model.layers[0].self_attn.q_proj.register_forward_hook(lambda m, i, o: cap2.__setitem__("q", o.detach().clone()))
    lerp.apply(model, 0.5, chat_tf=tf)
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    hy2.remove(); hq2.remove()

    y0 = cap["y0"].reshape(-1, 2048)
    q0 = cap["q0"].reshape(-1, W0.shape[0])
    ym = cap2["y"].reshape(-1, 2048)
    qm = cap2["q"].reshape(-1, W0.shape[0])

    ratio_y = ym / y0
    pred_y = torch.ones(2048)
    pred_y[j] = (1 + math.exp(s)) / 2
    err_y = (ratio_y - pred_y[None, :]).abs().max().item()

    mj = math.cosh(s / 2) ** 2
    actual = qm - q0
    denom = torch.outer(y0[:, j], W0[:, j])
    pred = (mj - 1) * denom
    resid = actual - pred
    rel_fro = float(resid.norm() / (actual.norm() + 1e-12))
    corr = float(torch.corrcoef(torch.stack([actual.flatten(), pred.flatten()]))[0, 1])
    thr = 1e-2 * denom.abs().max()
    mask = denom.abs() > thr
    ratios = actual[mask] / denom[mask]

    jlog({"phase": "h1", "channel": j, "s": s, "m_theory": round(mj, 8),
          "norm_ratio_max_err": err_y,
          "q_resid_rel_fro": rel_fro, "q_corr": corr,
          "q_ratio_median": round(float(ratios.median()), 8),
          "q_ratio_std_filtered": float(ratios.std()),
          "q_ratio_n": int(mask.sum()),
          "q_ratio_expected": round(mj - 1, 8)})


# ---------------- H2 ----------------
def phase_h2(model, blocks):
    name, ids = blocks[0]
    lerp = E.Lerp(E.CSF, E.CSF)
    ds = [1, 2, 4, 8, 16, 22]
    sigmas = [0.1, 0.25, 0.5, math.log(2), math.log(4)]
    for d in ds:
        for sigma in sigmas:
            tf, _ = E.make_gamma_tf(list(range(d)), sigma, seed=2026)
            ce = {}
            for a in (0.0, 0.5, 1.0):
                lerp.apply(model, a, chat_tf=tf)
                ce[a] = ce_hi(model, ids)
            h = ce[0.5] - ce[0.0]
            jlog({"phase": "h2", "d": d, "sigma": round(sigma, 6),
                  "ce0": ce[0.0], "ce_mid": ce[0.5], "ce1": ce[1.0],
                  "h_signed": h, "h": max(0.0, h)})


# ---------------- H2b (multi-seed) ----------------
def phase_h2b(model, blocks):
    name, ids = blocks[0]
    lerp = E.Lerp(E.CSF, E.CSF)
    ds = [1, 4, 8, 16, 22]
    sigmas = [0.25, 0.5, math.log(2)]
    seeds = [2026, 7, 99]
    for d in ds:
        for sigma in sigmas:
            hs = []
            for seed in seeds:
                tf, _ = E.make_gamma_tf(list(range(d)), sigma, seed=seed)
                ce = {}
                for a in (0.0, 0.5, 1.0):
                    lerp.apply(model, a, chat_tf=tf)
                    ce[a] = ce_hi(model, ids)
                hs.append(ce[0.5] - ce[0.0])
            m = sum(hs) / len(hs)
            sd = (sum((x - m) ** 2 for x in hs) / (len(hs) - 1)) ** 0.5
            jlog({"phase": "h2b", "d": d, "sigma": round(sigma, 6), "n": len(hs),
                  "h_mean": m, "h_sd": sd, "h_vals": hs})


# ---------------- H3 ----------------
def phase_h3(model, blocks):
    name, ids = blocks[0]
    sigma = math.log(2)
    layers = list(range(22))
    gamma_tf, _ = E.make_gamma_tf(layers, sigma, seed=2026)
    csf = safe_open(E.CSF, framework="pt", device="cpu")
    canon0 = E.make_canon_tf(lambda k: csf.get_tensor(k).float())
    canonG = E.make_canon_tf(lambda k: gamma_tf(k, csf.get_tensor(k)).float())

    num = den = 0.0
    for k in csf.keys():
        t0 = csf.get_tensor(k).float()
        tg = gamma_tf(k, t0)
        c0 = canon0(k, t0)
        cg = canonG(k, tg)
        num += float(((c0 - cg) ** 2).sum())
        den += float((c0 ** 2).sum())
    jlog({"phase": "h3", "what": "canon_diff", "relative": math.sqrt(num / den)})

    def chat_tf(k, t):
        return canonG(k, gamma_tf(k, t))

    lerp = E.Lerp(E.CSF, E.CSF)
    ce = {}
    for a in (0.0, 0.5, 1.0):
        lerp.apply(model, a, base_tf=canon0, chat_tf=chat_tf)
        r = E.evaluate(model, ids)
        ce[a] = r["ce"]
        jlog({"phase": "h3", "alpha": a, "ce": r["ce"], "top1": r["top1"]})
    jlog({"phase": "h3_summary", "h": round(max(0.0, ce[0.5] - ce[0.0]), 10),
          "B_mid": round(ce[0.5] - 0.5 * (ce[0.0] + ce[1.0]), 10)})


# ---------------- H4 ----------------
def phase_h4(model, blocks):
    name, ids = blocks[0]
    layers = list(range(22))
    sigma = math.log(2)
    tf1, _ = E.make_gamma_tf(layers, sigma, seed=2026)
    tf2, _ = E.make_gamma_tf(layers, sigma, seed=9999)
    csf = safe_open(E.CSF, framework="pt", device="cpu")
    canon1 = E.make_canon_tf(lambda k: tf1(k, csf.get_tensor(k)).float())
    canon2 = E.make_canon_tf(lambda k: tf2(k, csf.get_tensor(k)).float())
    lerp = E.Lerp(E.CSF, E.CSF)

    for a in (0.0, 0.5, 1.0):
        lerp.apply(model, a, base_tf=tf1, chat_tf=tf2)
        r = E.evaluate(model, ids)
        jlog({"phase": "h4_naive", "alpha": a, "ce": r["ce"], "top1": r["top1"]})

    def c1(k, t):
        return canon1(k, tf1(k, t))

    def c2(k, t):
        return canon2(k, tf2(k, t))

    for a in (0.0, 0.5, 1.0):
        lerp.apply(model, a, base_tf=c1, chat_tf=c2)
        r = E.evaluate(model, ids)
        jlog({"phase": "h4_canon", "alpha": a, "ce": r["ce"], "top1": r["top1"]})


# ---------------- H5 ----------------
def phase_h5(model, blocks):
    name, ids = blocks[0]
    lerp = E.Lerp(E.CSF, E.CSF)
    lerp.apply(model, 1.0)
    W = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    d_out, d_in = W.shape
    r = 8

    def ce_with(D):
        lerp.apply(model, 1.0)
        model.model.layers[0].self_attn.q_proj.weight.data = W + D
        rr = E.evaluate(model, ids)
        model.model.layers[0].self_attn.q_proj.weight.data = W
        return rr["ce"]

    base_ce = ce_with(torch.zeros_like(W))
    for frac in (0.1, 0.2, 0.3):
        g = torch.Generator().manual_seed(7)
        B1 = torch.randn(d_out, r, generator=g) * 0.02
        A1 = torch.randn(r, d_in, generator=g) * 0.02
        B2 = torch.randn(d_out, r, generator=g) * 0.02
        A2 = torch.randn(r, d_in, generator=g) * 0.02
        target = frac * W.norm()

        def rescale(B, A):
            return B, A * (target / (B @ A).norm())

        B1, A1 = rescale(B1, A1)
        B2, A2 = rescale(B2, A2)
        D1 = B1 @ A1
        D2 = B2 @ A2
        Q = torch.diag(torch.tensor([8.0, 1, 1, 1, 1, 1, 1, 0.125]))
        Qinv = torch.linalg.inv(Q)
        B2g = B2 @ Q
        A2g = Qinv @ A2
        assert torch.allclose(B2g @ A2g, D2, atol=1e-5)
        D_naive_g = ((B1 + B2g) / 2) @ ((A1 + A2g) / 2)
        D_naive_id = ((B1 + B2) / 2) @ ((A1 + A2) / 2)
        D_delta = (D1 + D2) / 2
        jlog({"phase": "h5", "frac": frac, "base_ce": base_ce,
              "ce_D1": ce_with(D1), "ce_D2": ce_with(D2),
              "ce_delta_avg": ce_with(D_delta),
              "ce_factor_avg_Qid": ce_with(D_naive_id),
              "ce_factor_avg_Qstretch": ce_with(D_naive_g),
              "rel_err_Qid": float((D_naive_id - D_delta).norm() / D_delta.norm()),
              "rel_err_Qstretch": float((D_naive_g - D_delta).norm() / D_delta.norm())})


# ---------------- H6 ----------------
def phase_h6(model, blocks):
    lerp = E.Lerp(E.BSF, E.CSF)
    for name, ids in blocks:
        lerp.apply(model, 0.0)
        e0 = eval_tokens(model, ids)
        lerp.apply(model, 0.5)
        em = eval_tokens(model, ids)
        lerp.apply(model, 1.0)
        e1 = eval_tokens(model, ids)
        p0, p1, pm = e0["pred"], e1["pred"], em["pred"]
        c0, c1, cm = e0["correct"], e1["correct"], em["correct"]
        agree = (p0 == p1)
        dis = ~agree

        def acc(c, mask):
            return round(c[mask].float().mean().item() * 100, 4) if mask.any() else None

        jlog({"phase": "h6", "block": name,
              "agreement": round(agree.float().mean().item(), 4),
              "acc0": round(c0.float().mean().item() * 100, 4),
              "acc1": round(c1.float().mean().item() * 100, 4),
              "accm": round(cm.float().mean().item() * 100, 4),
              "acc_dis_0": acc(c0, dis), "acc_dis_1": acc(c1, dis), "acc_dis_m": acc(cm, dis),
              "acc_agr_0": acc(c0, agree), "acc_agr_m": acc(cm, agree),
              "n_dis": int(dis.sum())})


# ---------------- H7 ----------------
def phase_h7(model, blocks):
    name, ids = blocks[0]
    lerp = E.Lerp(E.BSF, E.CSF)
    lerp.apply(model, 0.0)
    e0 = eval_tokens(model, ids, keep_logits=True)
    lerp.apply(model, 1.0)
    e1 = eval_tokens(model, ids, keep_logits=True)
    A = e0["logits"].reshape(-1, 32000)
    B = e1["logits"].reshape(-1, 32000)
    idx = torch.randperm(A.shape[0])[:2048]
    A = A[idx]
    B = B[idx]
    Ac = A - A.mean(dim=1, keepdim=True)
    Bc = B - B.mean(dim=1, keepdim=True)
    num = (Ac * Bc).mean().item()
    den = (Ac * Ac).mean().item()
    # f(T)=||Ac/T - Bc||^2 ; optimo T = sum(Ac^2)/sum(Ac*Bc)
    T = den / num if num != 0 else float("nan")
    mse1 = ((Ac - Bc) ** 2).mean().item()
    mseT = ((Ac / T - Bc) ** 2).mean().item()
    r2 = 1 - mseT / mse1 if mse1 > 0 else float("nan")
    # temperatura por token (optimo cerrado)
    numt = (Ac * Bc).sum(dim=1)
    dent = (Ac * Ac).sum(dim=1)
    Tt = (dent / numt.clamp_min(1e-12)).clamp(0.2, 5.0)
    mse_pt = ((Ac / Tt[:, None] - Bc) ** 2).mean(dim=1)
    mse_t1 = ((Ac - Bc) ** 2).mean(dim=1)
    r2_pt = float(1 - mse_pt.mean().item() / mse_t1.mean().item())
    # entropias
    lp = torch.log_softmax(A, -1)
    ent_base = float(-(lp.exp() * lp).sum(-1).mean())
    lp2 = torch.log_softmax(A / T, -1)
    ent_temp = float(-(lp2.exp() * lp2).sum(-1).mean())
    lp3 = torch.log_softmax(B, -1)
    ent_chat = float(-(lp3.exp() * lp3).sum(-1).mean())
    jlog({"phase": "h7", "T_fit": round(T, 6), "R2_global": round(r2, 6),
          "T_token_median": round(float(Tt.median()), 6),
          "T_token_q10": round(float(Tt.quantile(0.1)), 6),
          "T_token_q90": round(float(Tt.quantile(0.9)), 6),
          "R2_per_token": round(r2_pt, 6),
          "mse_raw": round(mse1, 6), "mse_T": round(mseT, 6),
          "entropy_base": round(ent_base, 6), "entropy_base_over_T": round(ent_temp, 6),
          "entropy_chat": round(ent_chat, 6)})


# ---------------- H8 (proxy random init) ----------------
def random_tf(k, t):
    if t.dim() == 1:
        return torch.ones_like(t)
    seed = zlib.crc32(k.encode()) & 0xFFFFFFFF
    g = torch.Generator().manual_seed(seed)
    return torch.randn(t.shape, generator=g) * 0.02


def phase_h8(model, blocks):
    name, ids = blocks[0]
    lerp = E.Lerp(E.BSF, E.CSF)
    ce = {}
    for a in (0.0, 0.5, 1.0):
        lerp.apply(model, a, base_tf=random_tf)
        r = E.evaluate(model, ids)
        ce[a] = r["ce"]
        jlog({"phase": "h8_random", "alpha": a, "ce": r["ce"], "top1": r["top1"]})
    h = max(ce.values()) - max(ce[0.0], ce[1.0])
    jlog({"phase": "h8_summary", "h": round(h, 6),
          "ce0": ce[0.0], "ce_mid": ce[0.5], "ce1": ce[1.0]})


# ---------------- H9 ----------------
def phase_h9(model, blocks):
    csf = safe_open(E.CSF, framework="pt", device="cpu")
    sigmas = [0.0, 0.05, 0.10, 0.13, 0.15, 0.20, 0.30, 0.50, 1.0, 2.0]
    for sigma in sigmas:
        g = torch.Generator().manual_seed(42)
        exact = total = coll = 0
        for L in range(22):
            gate = csf.get_tensor(f"model.layers.{L}.mlp.gate_proj.weight").float()
            pi = E.perm_for_layer(L, gate.shape[0])
            target = gate[pi, :]
            if sigma > 0:
                target = target + torch.randn(target.shape, generator=g) * sigma
            rec = E.cosine_match(target, gate)
            exact += int((rec == pi).sum().item())
            total += pi.numel()
            coll += pi.numel() - int(torch.unique(rec).numel())
        jlog({"phase": "h9", "sigma": sigma, "frac_exact": round(exact / total, 6),
              "collisions": coll})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--blocks", type=int, default=1)
    args = ap.parse_args()
    tok = E.tokenizer()
    blocks = E.build_blocks(tok)
    model = E.load_model()
    fn = {"h1": phase_h1, "h2": phase_h2, "h2b": phase_h2b, "h3": phase_h3, "h4": phase_h4,
          "h5": phase_h5, "h6": phase_h6, "h7": phase_h7, "h8": phase_h8,
          "h9": phase_h9}[args.phase]
    if args.phase == "h6":
        fn(model, blocks[: args.blocks])
    else:
        fn(model, blocks)
    print("[done] " + args.phase, flush=True)


if __name__ == "__main__":
    main()
