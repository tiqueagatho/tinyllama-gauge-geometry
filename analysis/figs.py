#!/usr/bin/env python3
"""Figuras del paper en SVG puro (sin matplotlib).

Uso:  python3 analysis/figs.py
Salida: paper/figures/*.svg  (convertir a PDF con `inkscape --export-type=pdf`)
"""
import json, os, math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")

FS = 11
W, H = 450, 310
ML, MR, MT, MB = 64, 16, 34, 48

PALETTE = ["#1f4e79", "#c0504d", "#4f81bd", "#9bbb59", "#8064a2", "#e09015"]


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def by(recs, k, v):
    return [r for r in recs if r.get(k) == v]


def fnum(x):
    """Formato compacto de tick."""
    if x == 0:
        return "0"
    a = abs(x)
    if a >= 1:
        return f"{x:g}"
    if a >= 0.01:
        return f"{x:.2f}"
    s = f"{x:.0e}"
    return s.replace("e-0", "e-").replace("e+0", "e").replace("e+", "e")


class Plot:
    def __init__(self, xlim, ylim, xlabel, ylabel, logx=False, logy=False,
                 w=W, h=H, xticks=None, yticks=None):
        self.x0, self.x1 = xlim
        self.y0, self.y1 = ylim
        self.logx, self.logy = logx, logy
        self.w, self.h = w, h
        self.px0, self.px1 = ML, w - MR
        self.py0, self.py1 = h - MB, MT
        self.xlabel, self.ylabel = xlabel, ylabel
        self.items = []
        self.legend = []
        if xticks:
            self.xticks(*(xticks if isinstance(xticks, tuple) else (xticks,)))
        if yticks:
            self.yticks(*(yticks if isinstance(yticks, tuple) else (yticks,)))

    def _t(self, v, lo, hi, log):
        if log:
            return (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        return (v - lo) / (hi - lo)

    def sx(self, x):
        return self.px0 + self._t(x, self.x0, self.x1, self.logx) * (self.px1 - self.px0)

    def sy(self, y):
        return self.py0 - self._t(y, self.y0, self.y1, self.logy) * (self.py0 - self.py1)

    def xticks(self, ticks, labels=None, grid=False):
        for i, t in enumerate(ticks):
            x = self.sx(t)
            self.items.append(f'<line x1="{x:.1f}" y1="{self.py0}" x2="{x:.1f}" '
                              f'y2="{self.py0+4}" stroke="#333" stroke-width="1"/>')
            lab = labels[i] if labels else fnum(t)
            self.items.append(f'<text x="{x:.1f}" y="{self.py0+17}" font-size="{FS-1}" '
                              f'text-anchor="middle" fill="#222">{lab}</text>')
        return self

    def yticks(self, ticks, labels=None):
        for i, t in enumerate(ticks):
            y = self.sy(t)
            self.items.append(f'<line x1="{self.px0-4}" y1="{y:.1f}" x2="{self.px0}" '
                              f'y2="{y:.1f}" stroke="#333" stroke-width="1"/>')
            self.items.append(f'<line x1="{self.px0}" y1="{y:.1f}" x2="{self.px1}" '
                              f'y2="{y:.1f}" stroke="#ececec" stroke-width="1"/>')
            lab = labels[i] if labels else fnum(t)
            self.items.append(f'<text x="{self.px0-7}" y="{y+3.5:.1f}" font-size="{FS-1}" '
                              f'text-anchor="end" fill="#222">{lab}</text>')
        return self

    def series(self, xs, ys, color, label=None, marker="o", width=1.8, dash=None,
               msize=3.2):
        pts = " ".join(f"{self.sx(x):.1f},{self.sy(y):.1f}"
                       for x, y in zip(xs, ys) if y is not None and y > 0 or not self.logy)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        if pts and width > 0:
            self.items.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                              f'stroke-width="{width}" stroke-linejoin="round"{d}/>')
        for x, y in zip(xs, ys):
            if y is None or (self.logy and y <= 0):
                continue
            cx, cy = self.sx(x), self.sy(y)
            if marker == "o":
                self.items.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{msize}" '
                                  f'fill="{color}"/>')
            elif marker == "s":
                self.items.append(f'<rect x="{cx-msize:.1f}" y="{cy-msize:.1f}" '
                                  f'width="{2*msize}" height="{2*msize}" fill="{color}"/>')
            elif marker == "^":
                self.items.append(f'<polygon points="{cx:.1f},{cy-msize-0.8:.1f} '
                                  f'{cx-msize-0.4:.1f},{cy+msize:.1f} '
                                  f'{cx+msize+0.4:.1f},{cy+msize:.1f}" fill="{color}"/>')
            elif marker == "d":
                self.items.append(f'<polygon points="{cx:.1f},{cy-msize-0.9:.1f} '
                                  f'{cx-msize:.1f},{cy:.1f} {cx:.1f},{cy+msize+0.9:.1f} '
                                  f'{cx+msize:.1f},{cy:.1f}" fill="{color}"/>')
        if label:
            self.legend.append((label, color, marker))

    def hline(self, y, color="#888", dash="4,3"):
        self.items.append(f'<line x1="{self.px0}" y1="{self.sy(y):.1f}" x2="{self.px1}" '
                          f'y2="{self.sy(y):.1f}" stroke="{color}" stroke-width="1" '
                          f'stroke-dasharray="{dash}"/>')

    def vline(self, x, color="#c0504d", dash="4,3"):
        self.items.append(f'<line x1="{self.sx(x):.1f}" y1="{self.py0}" x2="{self.sx(x):.1f}" '
                          f'y2="{self.py1}" stroke="{color}" stroke-width="1.2" '
                          f'stroke-dasharray="{dash}"/>')

    def render(self, legend_pos="tl"):
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
             f'viewBox="0 0 {self.w} {self.h}" font-family="Helvetica, Arial, sans-serif">',
             f'<rect width="{self.w}" height="{self.h}" fill="white"/>']
        o.append(f'<line x1="{self.px0}" y1="{self.py0}" x2="{self.px1}" y2="{self.py0}" '
                 f'stroke="#333" stroke-width="1.2"/>')
        o.append(f'<line x1="{self.px0}" y1="{self.py0}" x2="{self.px0}" y2="{self.py1}" '
                 f'stroke="#333" stroke-width="1.2"/>')
        o.extend(self.items)
        o.append(f'<text x="{(self.px0+self.px1)/2:.1f}" y="{self.h-13}" font-size="{FS}" '
                 f'text-anchor="middle" fill="#111">{self.xlabel}</text>')
        yc = (self.py0 + self.py1) / 2
        o.append(f'<text x="15" y="{yc:.1f}" font-size="{FS}" text-anchor="middle" '
                 f'fill="#111" transform="rotate(-90 15 {yc:.1f})">{self.ylabel}</text>')
        if self.legend:
            lw = 118
            lh = 15 * len(self.legend)
            if legend_pos == "tl":
                lx, ly = self.px0 + 10, self.py1 + 12
            elif legend_pos == "tr":
                lx, ly = self.px1 - lw - 6, self.py1 + 12
            elif legend_pos == "br":
                lx, ly = self.px1 - lw - 6, self.py0 - lh - 6
            else:
                lx, ly = self.px0 + 10, self.py0 - lh - 6
            for i, (lab, color, marker) in enumerate(self.legend):
                cy = ly + i * 15
                if marker == "line":
                    o.append(f'<line x1="{lx:.1f}" y1="{cy:.1f}" x2="{lx+7:.1f}" '
                             f'y2="{cy:.1f}" stroke="{color}" stroke-width="1.4" '
                             f'stroke-dasharray="4,3"/>')
                    o.append(f'<text x="{lx+11:.1f}" y="{cy+3.6:.1f}" font-size="{FS-2}" '
                             f'fill="#222">{lab}</text>')
                    continue
                if marker == "s":
                    o.append(f'<rect x="{lx:.1f}" y="{cy-3.2:.1f}" width="6.4" height="6.4" '
                             f'fill="{color}"/>')
                elif marker == "^":
                    o.append(f'<polygon points="{lx+3.2},{cy-4} {lx-0.4},{cy+3.2} '
                             f'{lx+6.8},{cy+3.2}" fill="{color}"/>')
                elif marker == "d":
                    o.append(f'<polygon points="{lx+3.2},{cy-4.4} {lx-0.8},{cy} '
                             f'{lx+3.2},{cy+4.4} {lx+7.2},{cy}" fill="{color}"/>')
                else:
                    o.append(f'<circle cx="{lx+3.2:.1f}" cy="{cy:.1f}" r="3.2" fill="{color}"/>')
                o.append(f'<text x="{lx+11:.1f}" y="{cy+3.6:.1f}" font-size="{FS-2}" '
                         f'fill="#222">{lab}</text>')
        o.append('</svg>')
        return "\n".join(o)


def write(name, svg):
    path = os.path.join(FIG, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    print("wrote", path)


# --------------------------------------------------------------- fig 1
def fig_dose():
    r3 = load("plan3.jsonl")
    rows = [r for r in by(r3, "phase", "d1") if "n_layers" in r]
    if not rows:
        print("[fig1] sin datos d1")
        return
    layers = sorted({r["n_layers"] for r in rows})
    pos = [r["B_mid"] for r in rows if r["B_mid"] > 0]
    ymax = max(pos) * 3 if pos else 1.0
    p = Plot((0.02, 1.0), (1e-5, ymax), "σ (gauge scale, log-normal)",
             "B_mid (nats)", logx=True, logy=True,
             xticks=([0.02, 0.05, 0.1, 0.25, 0.5, 1.0],
                     ["0.02", "0.05", "0.1", "0.25", "0.5", "1"]),
             yticks=([1e-4, 1e-3, 1e-2, 1e-1, 1.0]))
    # guia B = 0.16 σ² (ajustada a σ<=0.1, 22 capas)
    sig = [0.02 * (1.5 ** i) for i in range(1, 14)]
    p.series(sig, [0.16 * s * s for s in sig], "#999", "guide 0.16 σ²",
             marker="line", width=1.2, dash="5,4")
    for i, nl in enumerate(layers):
        sub = sorted([r for r in rows if r["n_layers"] == nl], key=lambda r: r["sigma"])
        mk = {1: "o", 4: "s", 11: "^", 22: "d"}.get(nl, "o")
        p.series([r["sigma"] for r in sub], [r["B_mid"] for r in sub],
                 PALETTE[i % len(PALETTE)], f"{nl} block" + ("s" if nl > 1 else ""), marker=mk)
    write("fig1_dose.svg", p.render("tl"))


# --------------------------------------------------------------- fig 2
def fig_perm():
    r3 = load("plan3.jsonl")
    rows = [r for r in by(r3, "phase", "d2") if "f_nominal" in r]
    if not rows:
        print("[fig2] sin datos d2")
        return
    rows = sorted(rows, key=lambda r: r["f_real"])
    pos = [r["B_mid"] for r in rows if r["B_mid"] > 0]
    ymax = (max(pos) * 1.6) if pos else 1.0
    p = Plot((0, 1.02), (1e-4, ymax), "fraction of π indices recovered",
             "B_mid (nats)", logy=True,
             xticks=([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"]),
             yticks=([1e-3, 1e-2, 1e-1, 1.0, 10.0]))
    p.series([r["f_real"] for r in rows], [r["B_mid"] for r in rows],
             PALETTE[0], "chat vs π̂⁻¹π(chat)")
    p.vline(0.95, "#888")
    write("fig2_perm.svg", p.render("tr"))


# --------------------------------------------------------------- fig 3
def fig_alpha():
    r3 = load("plan3.jsonl")
    r1 = load("results.jsonl")
    fine = by(r3, "phase", "d3")
    coarse = by(r1, "phase", "barrier")
    rows = fine if fine else coarse
    if not rows:
        print("[fig3] sin datos alpha")
        return
    ys = [r["ce"] for r in (fine + coarse)] or [r["ce"] for r in rows]
    lo, hi = min(ys), max(ys)
    if hi - lo < 1e-9:
        lo, hi = lo - 0.01, hi + 0.01
    pad = (hi - lo) * 0.10
    span = hi - lo
    raw = span / 4
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1e-3
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if raw <= m * mag)
    t0 = math.ceil((lo - pad) / step) * step
    ticks, t = [], t0
    while t <= hi + pad:
        ticks.append(round(t, 6))
        t += step
    p = Plot((0, 1), (lo - pad, hi + pad), "α   (0 = base, 1 = instruct)",
             "cross-entropy (nats)",
             xticks=([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"]),
             yticks=(ticks, [f"{x:.3f}" for x in ticks]))
    # lineas finas: los 8 bloques de la rejilla gruesa (si existen)
    thin = coarse if coarse else fine
    thin_blocks = []
    for r in thin:
        if r["block"] not in thin_blocks:
            thin_blocks.append(r["block"])
    for b in thin_blocks:
        sub = sorted([r for r in thin if r["block"] == b], key=lambda r: r["alpha"])
        p.series([r["alpha"] for r in sub], [r["ce"] for r in sub],
                 "#d2d2d2", None, marker=None, width=1.0)
    # media gruesa: media por alpha sobre todos los registros disponibles
    alphas = sorted({r["alpha"] for r in thin})
    mean = [sum(r["ce"] for r in thin if r["alpha"] == a) /
            len([r for r in thin if r["alpha"] == a]) for a in alphas]
    p.series(alphas, mean, PALETTE[0], f"mean of {len(thin_blocks)} blocks", width=2.4)
    p.vline(0.25)
    write("fig3_alpha.svg", p.render("tl"))


# --------------------------------------------------------------- fig 4
def fig_h4():
    r2 = load("plan2.jsonl")
    naive = {r["alpha"]: r for r in by(r2, "phase", "h4_naive")}
    canon = {r["alpha"]: r for r in by(r2, "phase", "h4_canon")}
    if not naive:
        print("[fig4] sin datos h4")
        return
    bn = naive[0.5]["ce"] - naive[0.0]["ce"]
    bc = canon[0.5]["ce"] - canon[0.0]["ce"]
    ymax = max(bn, bc, 0.1) * 1.3
    p = Plot((0, 1), (0, ymax), "", "B_mid (nats)", w=310, h=255,
             yticks=([round(ymax * i / 4, 1) for i in range(5)]))
    for i, (lab, val, col) in enumerate([("naive", bn, PALETTE[1]),
                                         ("canonicalised", bc, PALETTE[3])]):
        cx = p.sx(0.3 if i == 0 else 0.7)
        bw = 48
        p.items.append(f'<rect x="{cx-bw/2:.1f}" y="{p.sy(val):.1f}" width="{bw}" '
                       f'height="{max(p.sy(0)-p.sy(val),0.6):.1f}" fill="{col}"/>')
        p.items.append(f'<text x="{cx:.1f}" y="{p.sy(val)-6:.1f}" font-size="{FS}" '
                       f'text-anchor="middle" fill="#111">{val:.2f}</text>')
        p.items.append(f'<text x="{cx:.1f}" y="{p.py0+17}" font-size="{FS-1}" '
                       f'text-anchor="middle" fill="#222">{lab}</text>')
    write("fig4_h4.svg", p.render())


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_h4()
    fig_dose()
    fig_perm()
    fig_alpha()
