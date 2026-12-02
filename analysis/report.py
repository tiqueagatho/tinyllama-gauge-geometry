#!/usr/bin/env python3
"""Genera todas las tablas del paper a partir de results/*.jsonl.

Uso:  python3 analysis/report.py [--markdown] > tables.md
Sin dependencias mas alla de la stdlib.
"""
import json, os, sys, math, statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def by(recs, key, val):
    return [r for r in recs if r.get(key) == val]


def fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    return f"{x:.{nd}f}"


def table(header, rows, align=None):
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = []
    for a in align:
        sep.append(":---" if a == "l" else "---:")
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


# ------------------------------------------------------------------ T0
def t0_gauge_gap():
    """Diferencia relativa de los pesos de normalizacion base vs instruct."""
    try:
        from safetensors import safe_open
    except Exception:
        return "_safetensors no disponible: tabla omitida_\n"
    bpath = os.environ.get("BASE_SF")
    cpath = os.environ.get("CHAT_SF")
    if not (bpath and cpath and os.path.exists(bpath) and os.path.exists(cpath)):
        return "_define BASE_SF y CHAT_SF para calcular el gauge gap_\n"
    b = safe_open(bpath, framework="pt", device="cpu")
    c = safe_open(cpath, framework="pt", device="cpu")
    keys = [k for k in b.keys() if "layernorm.weight" in k or k == "model.norm.weight"]
    gaps = []
    for k in sorted(keys):
        x = b.get_tensor(k).float()
        y = c.get_tensor(k).float()
        gaps.append(float((y - x).norm() / x.norm()))
    return (f"n={len(gaps)}  media={st.mean(gaps):.5f}  "
            f"mediana={st.median(gaps):.5f}  max={max(gaps):.5f}\n")


# ------------------------------------------------------------------ T1
def t1_base_instruct(r3):
    rows = by(r3, "phase", "d3")
    blocks = []
    for r in rows:
        if r["block"] not in blocks:
            blocks.append(r["block"])
    alphas = sorted({r["alpha"] for r in rows})
    lines = []
    for b in blocks:
        d = {r["alpha"]: r["ce"] for r in rows if r["block"] == b}
        cells = [fmt(d.get(a)) for a in alphas]
        amin = min(d, key=lambda a: d[a])
        ep = min(d[min(d)], d[max(d)])
        cells += [f"{amin:.3f}", f"{d[amin]-ep:+.4f}"]
        lines.append([b] + cells)
    # media
    mean_row = ["**media**"]
    for a in alphas:
        v = [r["ce"] for r in rows if r["alpha"] == a]
        mean_row.append(fmt(st.mean(v)) if v else "-")
    mean_row += ["", ""]
    lines.append(mean_row)
    hdr = ["bloque"] + [f"α={a:.3f}" for a in alphas] + ["α*", "Δ vs extremo"]
    return table(hdr, lines) + "\n"


def t1_summaries(recs):
    s = by(recs, "phase", "d3_summary")
    if not s:
        return ""
    rows = [[r["block"], f"{r['alpha_star']:.3f}", fmt(r["ce_at_star"]),
             fmt(r["ce0"]), fmt(r["ce1"]),
             f"{r['gain_vs_best_endpoint']:+.4f}",
             "sí" if r["monotone_increasing"] else "no"] for r in s]
    return table(["bloque", "α*", "CE(α*)", "CE(0)", "CE(1)", "Δ", "monótona"], rows) + "\n"


def t1b_coarse(recs):
    """Rejilla gruesa de 8 bloques: el par real base<->instruct."""
    s = by(recs, "phase", "barrier_summary")
    if not s:
        return "_pendiente_\n"
    rows = []
    for r in s:
        rows.append([r["block"], fmt(r["ce0"]), fmt(r["ce_mid"]), fmt(r["ce1"]),
                     f"{r['B_mid']:+.4f}", fmt(r["top1_mid_minus_avg"], 3)])
    b = [r["B_mid"] for r in s]
    rows.append(["**media**", fmt(st.mean(r["ce0"] for r in s)),
                 fmt(st.mean(r["ce_mid"] for r in s)), fmt(st.mean(r["ce1"] for r in s)),
                 f"{st.mean(b):+.4f}", ""])
    txt = table(["bloque", "CE(0) base", "CE(0.5)", "CE(1) instruct", "B_mid", "Δtop-1"], rows)
    txt += (f"\n\nB_mid negativo en {sum(1 for x in b if x < 0)}/{len(b)} bloques "
            f"(rango {min(b):+.4f} a {max(b):+.4f}).\n")
    return txt


# ------------------------------------------------------------------ T2
def t2_dose(r3):
    rows = by(r3, "phase", "d1")
    rows = [r for r in rows if "n_layers" in r]
    if not rows:
        return "_pendiente_\n"
    sigmas = sorted({r["sigma"] for r in rows})
    layers = sorted({r["n_layers"] for r in rows})
    out = []
    for nl in layers:
        cells = [f"{nl}"]
        for s in sigmas:
            hit = [r for r in rows if r["n_layers"] == nl and r["sigma"] == s]
            cells.append(fmt(hit[0]["B_mid"]) if hit else "-")
        out.append(cells)
    hdr = ["capas"] + [f"σ={s:.3f}" for s in sigmas]
    # columna theory (promedio sobre el mayor numero de capas)
    nlmax = max(layers)
    gm = []
    for s in sigmas:
        hit = [r for r in rows if r["sigma"] == s and r["n_layers"] == nlmax]
        gm.append(fmt(hit[0]["g_mean"] - 1.0) if hit else "-")
    out.append(["**E[g]−1**"] + gm)
    dce = [r["dce_endpoint"] for r in rows]
    txt = table(hdr, out)
    txt += (f"\n\nInvariancia del endpoint gauged: max |ΔCE| = "
            f"{max(abs(x) for x in dce):.2e} nats (la función no cambia; "
            f"solo las coordenadas).\n")
    return txt


# ------------------------------------------------------------------ T3
def t3_perm_fraction(r3):
    rows = by(r3, "phase", "d2")
    rows = [r for r in rows if "f_nominal" in r]
    if not rows:
        return "_pendiente_\n"
    out = [[f"{r['f_nominal']:.3f}", f"{r['f_real']:.4f}", fmt(r["B_mid"]),
            fmt(r["top1_mid"], 2), f"{r['dce_endpoint']:+.1e}"] for r in rows]
    return table(["f nominal", "f real", "B_mid", "top-1", "ΔCE extremo"], out) + "\n"


# ------------------------------------------------------------------ T4
def t4_h4(recs, r2):
    naive = {r["alpha"]: r for r in by(r2, "phase", "h4_naive")}
    canon = {r["alpha"]: r for r in by(r2, "phase", "h4_canon")}
    if not naive:
        return "_pendiente_\n"
    out = []
    for a in sorted(naive):
        n = naive[a]
        c = canon.get(a, {})
        out.append([f"{a:.1f}", fmt(n.get("ce")), fmt(n.get("top1"), 2),
                    fmt(c.get("ce")), fmt(c.get("top1"), 2)])
    bn = naive[0.5]["ce"] - naive[0.0]["ce"]
    bc = canon[0.5]["ce"] - canon[0.0]["ce"] if canon else float("nan")
    txt = table(["α", "CE naive", "top-1 naive", "CE canon", "top-1 canon"], out)
    txt += f"\n\nB_mid naive = **{bn:.3f}** nats · B_mid canonicalizado = **{bc:.4f}** nats\n"
    return txt


# ------------------------------------------------------------------ T5
def t5_permutation(recs, r2):
    raw = by(recs, "phase", "perm_summary_raw")
    match = by(r2, "phase", "perm_match")
    h9 = by(r2, "phase", "h9")
    parts = []
    if raw:
        r = raw[0]
        parts.append(f"Barrera de permutación (chat vs π(chat), π única): "
                     f"B_mid = **{r['B_mid']:.3f}** nats, top-1 midpoint "
                     f"{r['top1_mid_minus_avg']:+.1f} pp.")
    for m in match:
        parts.append(f"Recuperación de π con coseno ('use_up'={m['use_up']}): "
                     f"frac_exact = {m['frac_exact']:.4f}, colisiones = {m['collisions']}.")
    if h9:
        out = [[f"{r['sigma']:.3f}", f"{r['frac_exact']:.4f}", r["collisions"]] for r in h9]
        parts.append(table(["σ ruido", "frac exacta", "colisiones"], out))
    return "\n\n".join(parts) + "\n"


# ------------------------------------------------------------------ T6
def t6_gamma(recs):
    g = by(recs, "phase", "gamma_summary")
    if not g:
        return "_pendiente_\n"
    out = []
    for r in g:
        n = r["layers"].count(",") + 1
        out.append([n, f"{r['sigma']:.4f}", fmt(r["B_mid"]), f"{r['h_true_barrier']:.4f}",
                    fmt(r["g_min"], 3), fmt(r["g_med"], 3), fmt(r["g_max"], 3)])
    return table(["n capas", "σ", "B_mid", "barrera máx", "g min", "g med", "g max"], out) + "\n"


# ------------------------------------------------------------------ T7
def t7_temperature(r2):
    rows = by(r2, "phase", "h7")
    if not rows:
        return "_pendiente_\n"
    out = []
    for r in rows:
        out.append([f"{r['T_fit']:.4f}", f"{r['R2_global']:+.4f}",
                    f"{r['R2_per_token']:+.4f}",
                    fmt(r["mse_raw"]), fmt(r["mse_T"])])
    return table(["T ajustada", "R² global", "R² por token", "MSE crudo", "MSE con T"], out) + "\n"


# ------------------------------------------------------------------ T8
def t8_ensemble(r2):
    rows = by(r2, "phase", "h6")
    if not rows:
        return "_pendiente_\n"
    out = []
    for r in rows:
        dismax = max(r["acc_dis_0"], r["acc_dis_1"])
        out.append([r["block"], f"{r['agreement']*100:.1f}", r["n_dis"],
                    fmt(r["accm"], 2), fmt(dismax, 2),
                    f"{r['acc_dis_m'] - dismax:+.3f}"])
    dd = [r["acc_dis_m"] - max(r["acc_dis_0"], r["acc_dis_1"]) for r in rows]
    txt = table(["bloque", "acuerdo %", "n discrepan", "top-1 mid", "mejor extremo",
                 "Δ en discrepantes (pp)"], out)
    txt += (f"\n\nMedia Δ en tokens discrepantes: **{st.mean(dd):+.3f} pp** "
            f"(sd {st.stdev(dd):.3f}, gana en {sum(1 for x in dd if x > 0)}/{len(dd)} bloques)")
    return txt


# ------------------------------------------------------------------ T9
def t9_h1_h3(r2):
    h1 = by(r2, "phase", "h1")
    h3 = by(r2, "phase", "h3")
    parts = []
    if h1:
        r = h1[0]
        parts.append(f"H1: canal gauge con s=ln2 → m_teórico−1 = {r['m_theory']-1:.6f}, "
                     f"ratio q medido = {r['q_ratio_median']:.6f}, "
                     f"error de norma = {r['norm_ratio_max_err']:.1e}")
    if h3:
        diff = [r for r in h3 if r.get("what") == "canon_diff"]
        ces = [r["ce"] for r in h3 if "ce" in r]
        if diff:
            parts.append(f"H3: ‖canon(θ)−canon(θ^γ)‖/‖canon(θ)‖ = {diff[0]['relative']:.1e}")
        if ces:
            parts.append(f"H3: CE en α∈{{0,0.5,1}} = {', '.join(f'{c:.6f}' for c in ces)} "
                         f"→ barrera = {max(ces)-min(ces):.2e}")
    return "\n\n".join(parts)


def write_latex():
    """Escribe paper/tables/tab_dose.tex y tab_perm.tex desde plan3.jsonl."""
    r3 = load("plan3.jsonl")
    outdir = os.path.join(ROOT, "paper", "tables")
    os.makedirs(outdir, exist_ok=True)

    # ---- dosis ----
    rows = [r for r in by(r3, "phase", "d1") if "n_layers" in r]
    if rows:
        sigmas = sorted({r["sigma"] for r in rows})
        layers = sorted({r["n_layers"] for r in rows})
        lines = [r"\begin{tabular}{l" + "r" * len(sigmas) + "}", r"\toprule",
                 "blocks & " + " & ".join(f"$\\sigma={s:.2f}$" for s in sigmas) + r" \\",
                 r"\midrule"]
        for nl in layers:
            cells = []
            for s in sigmas:
                hit = [r for r in rows if r["n_layers"] == nl and r["sigma"] == s]
                cells.append(f"${hit[0]['B_mid']:.4f}$" if hit else "-")
            lines.append(f"{nl} & " + " & ".join(cells) + r" \\")
        gm = []
        nlmax = max(layers)
        for s in sigmas:
            hit = [r for r in rows if r["sigma"] == s and r["n_layers"] == nlmax]
            gm.append(f"${hit[0]['g_mean']-1:.3f}$" if hit else "-")
        lines += [r"\midrule", r"$\mathbb{E}[g]-1$ & " + " & ".join(gm) + r" \\",
                  r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(outdir, "tab_dose.tex"), "w").write("\n".join(lines) + "\n")
        print("wrote paper/tables/tab_dose.tex")

    # ---- permutacion ----
    rows = [r for r in by(r3, "phase", "d2") if "f_nominal" in r]
    if rows:
        lines = [r"\begin{tabular}{rrrr}", r"\toprule",
                 r"$f$ nominal & $f$ real & $\Bmid$ (nats) & top-1 (\%) \\", r"\midrule"]
        for r in rows:
            lines.append(f"${r['f_nominal']:.3f}$ & ${r['f_real']:.4f}$ & "
                         f"${r['B_mid']:.4f}$ & ${r['top1_mid']:.2f}$" + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(outdir, "tab_perm.tex"), "w").write("\n".join(lines) + "\n")
        print("wrote paper/tables/tab_perm.tex")


def t10_cross(r4):
    if not r4:
        return "_plan4.jsonl no encontrado_\n"
    g0 = by(r4, "phase", "g0")
    ce0 = g0[0]["ce"] if g0 else None
    parts = []
    g1 = {r["what"]: r for r in by(r4, "phase", "g1")}
    if "endpoint_gauged" in g1:
        parts.append(f"Endpoint gauged (σ=ln2, 12 capas): ΔCE = "
                     f"{g1['endpoint_gauged']['dce']:.1e} (la función no cambia)")
    if "naive_mid" in g1:
        parts.append(f"Midpoint naive (dos endpoints = mismo modelo, uno gauged): "
                     f"B_mid = **{g1['naive_mid']['B_mid']:.4f}** nats, "
                     f"top-1 {g1['naive_mid']['top1']:.2f}%")
    if "canon_mid" in g1:
        parts.append(f"Midpoint canonicalizado: B_mid = "
                     f"**{g1['canon_mid']['B_mid']:.4f}** nats, "
                     f"top-1 {g1['canon_mid']['top1']:.2f}%")
    dose = by(r4, "phase", "g2")
    if dose:
        out = [[f"{r['sigma']:.4f}", f"{r['dce_endpoint']:.1e}", fmt(r["B_mid"]),
                fmt(r["top1_mid"], 2), fmt(r["g_mean"] - 1, 4)] for r in dose]
        parts.append(table(["σ", "ΔCE extremo", "B_mid", "top-1", "E[g]−1"], out))
    dep = by(r4, "phase", "g4")
    if dep:
        out = [[r["n_layers"], f"{r['dce_endpoint']:.1e}", fmt(r["B_mid"])] for r in dep]
        parts.append("Profundidad (σ=ln2):\n\n" +
                     table(["capas", "ΔCE extremo", "B_mid"], out))
    perm = by(r4, "phase", "g3")
    if perm:
        parts.append(f"Permutación del MLP: B_mid = **{perm[0]['B_mid']:.4f}** nats, "
                     f"top-1 midpoint {perm[0]['top1_mid']:.2f}%")
    return "\n\n".join(parts) + "\n"


def main():
    r1 = load("results.jsonl")
    r2 = load("plan2.jsonl")
    r3 = load("plan3.jsonl")
    r4 = load("plan4.jsonl")

    if "--latex" in sys.argv:
        write_latex()
        return

    sections = [
        ("Tabla 0. Gauge gap base↔instruct (pesos de normalización)",
         t0_gauge_gap()),
        ("Tabla 9. Verificación analítica (H1) y simetría exacta (H3)",
         t9_h1_h3(r2) + "\n"),
        ("Tabla 4. Mismo modelo, dos gauges: merge ingenuo vs canonicalizado (H4)",
         t4_h4(r1, r2)),
        ("Tabla 2. Dosis-respuesta del gauge continuo (D1)",
         t2_dose(r3)),
        ("Tabla 6. Gauge γ de exp.py (capa 0 vs todas)",
         t6_gamma(r1)),
        ("Tabla 3. Barrera vs exactitud de la permutación recuperada (D2)",
         t3_perm_fraction(r3)),
        ("Tabla 5. Permutaciones: barrera cruda y recuperación (H4/H9)",
         t5_permutation(r1, r2)),
        ("Tabla 1. Base↔instruct: perfil CE(α) fino (D3)",
         t1_base_instruct(r3) + "\n" + t1_summaries(r3)),
        ("Tabla 1b. Base↔instruct: rejilla gruesa de 8 bloques",
         t1b_coarse(r1)),
        ("Tabla 10. Control cruzado de arquitectura: GPT-2 (post-norm LayerNorm)",
         t10_cross(r4)),
        ("Tabla 7. Escalado de temperatura como explicación (H7, falsado)",
         t7_temperature(r2)),
        ("Tabla 8. Punto medio vs mejor extremo en tokens discrepantes (H6)",
         t8_ensemble(r2)),
    ]
    out = []
    for title, body in sections:
        out.append(f"## {title}\n\n{body}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
