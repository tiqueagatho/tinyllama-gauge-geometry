# Gauge symmetries set the floor of weight-space interpolation barriers

Reproducibility package for the paper *"Continuous gauge symmetries, not just
permutations, set the floor of weight-space interpolation barriers"*.

We show that every residual-stream-normalisation → linear junction in a modern
decoder (Llama / TinyLlama / Mistral …) carries an **exact, continuous,
per-channel scale symmetry** that is *not* a permutation. Linear interpolation
between two checkpoints that differ by such a rescaling produces a loss barrier
even though **both endpoints compute the identical function**. Permutation-only
alignment (Git Re-Basin, C2M3, OT-fusion …) cannot remove it by construction;
one line of weight canonicalisation can, to zero.

## Key numbers (TinyLlama-1.1B, 8 Wikipedia blocks, frozen seed)

| experiment | barrier at the midpoint |
|---|---|
| two independent gauge draws, σ = ln 2, naive merge | **+4.50 nats** (top-1 47.4 → 8.4 %) |
| same pair, after canonicalisation | **0.0000 nats** (top-1 47.4 → 47.4 %) |
| base ↔ instruct (real pair) | **−0.039 nats** (no barrier: they share the gauge) |
| permutation mismatch, π vs identity | **+8.88 nats** |
| random-init vs trained (sanity: metric is not blind) | +4.05 nats |
| single gauge vs identity, σ = ln 2 (TinyLlama / GPT-2) | +0.235 / +0.350 nats |
| single gauge vs identity, σ = 1 (TinyLlama / GPT-2) | +4.52 / +3.19 nats |

Two independent draws at σ cost what a single draw at √2·σ costs, because the
midpoint depends on λ₁/λ₂: 4.50 at σ = ln 2 == the dose curve at σ ≈ 0.98.

Dose–response: the barrier tracks `0.16 σ²` up to σ ≈ 0.3 and then compounds
super-exponentially across depth (log–log figure in `paper/figures/fig1_dose`).
Permutation accuracy: the barrier is 0.41 nats when 75 % of the indices are
recovered, 0.093 at 95 %, 0.024 at 99 % and collapses to 6.6 nats below 50 %.

The base↔instruct pair is the interesting control: instruction tuning leaves the
RMSNorm gains within **0.18 %** of the base model, i.e. *inside the same gauge*,
and the interpolation path is therefore barrier-free and slightly **concave**
(B_mid < 0 in 8/8 blocks), with an interior optimum at α\* ≈ 0.25.

## Layout

```
src/exp.py        # harness: mmap lerp, forward eval, gauge/perm transforms
src/plan2.py      # H1–H9 (analytic law, exact symmetry, ensemble, temperature…)
src/plan3.py      # D1 dose-response, D2 permutation-accuracy, D3 fine α sweep
src/plan4.py      # cross-architecture control on GPT-2 (post-norm LayerNorm)
analysis/report.py# every table in the paper, from results/*.jsonl
analysis/figs.py  # every figure, SVG only (no matplotlib)
results/*.jsonl   # raw records (one JSON object per line)
paper/main.tex    # the paper (LaTeX, arXiv-ready)
paper/refs.bib
```

## Reproduce

```sh
# 1. environment (CPU only, ~5 GB RAM, no GPU)
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 2. weights (not shipped; ~2.2 GB each in fp32)
huggingface-cli download TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T \
  --local-dir models/base
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir models/chat

# 3. corpus: eight 1024-token blocks of English Wikipedia (see corpus/README.md)
#    any 8 blocks ≥ 1024 tokens work; we ship the exact token offsets.

# 4. run
python src/exp.py   --phase all          # barrier / perm / gamma / canon
python src/plan2.py --phase h1 && ...    # see plan2.py --help for the 9 phases
python src/plan3.py --phase all          # D1 D2 D3
python src/plan4.py                      # GPT-2 cross-architecture control

# 5. tables + figures
python3 analysis/report.py > tables.md
python3 analysis/figs.py
inkscape --export-type=pdf paper/figures/*.svg
```

Every script appends JSON lines to `results/`, so runs are resumable and the
tables are regenerated from the raw records — no numbers are hard-coded.

## The transform, in one paragraph

For a RMSNorm/LayerNorm gain vector `g ∈ R^d` followed by a linear map `W`, pick
any `λ ∈ R^d_{>0}` and replace

```
g  ->  λ ⊙ g            W  ->  W · diag(1/λ)
```

The layer output is unchanged (`y = LN(h) ⊙ g`, then `W y`), because `LN(·)`
does not see `g`. This is an exact symmetry of the *function*, with a
`d`-dimensional continuous orbit per junction. At the midpoint of a linear
interpolation between `(g, W)` and `(λg, W/λ)`, each channel is multiplied by

```
g(λ) = (1+λ)² / (4λ)  ≥ 1,   equality iff λ = 1
```

so the arithmetic mean of two admissible rescalings is *never* admissible: it
inflates the activation of every channel by `g(λ)`. Under a log-normal gauge
draw `λ = exp(σ·N(0,1))` the mean inflation is `E[g] = (1+e^{σ²/2})/2`.

## Cite

```bibtex
@misc{gauge2026,
  title  = {Continuous gauge symmetries, not just permutations, set the floor
            of weight-space interpolation barriers},
  author = {Independent},
  year   = {2026},
  note   = {Preprint}
}
```

## Licence

Code MIT. Text CC-BY-4.0. Model weights remain under their original licences
(TinyLlama: Apache-2.0).
