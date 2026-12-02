# Submission checklist

Nothing here is executed automatically: publishing is a human decision.

## Before you upload

- [x] **Author name / affiliation.** `paper/main.tex` says `Independent`, with
      no email. If you later want a real name on the record, change it *before*
      the arXiv submission: arXiv is permanent and authorship is not editable.
- [ ] **Compile locally.** `pdflatex main && bibtex main && pdflatex main && pdflatex main`
      (twice more after bibtex). No TeX is installed on this host; use Overleaf
      or `nix shell nixpkgs#texlive.combined.scheme-medium -c pdflatex`.
      Figures: `inkscape --export-type=pdf paper/figures/*.svg` first.
- [ ] **Read §4.5 again.** It is the only section that depends on the third
      fine-α block; regenerate `paper/tables/*.tex` and `tables.md` with
      `python analysis/report.py --latex` so the numbers match.
- [ ] **Check the two 2026 citations** (`bump2026`, `lischen2026`,
      `identifiability2026`, `scaleredundancy2026`, `weightspacesurvey2026`):
      their arXiv IDs were taken from search results. Open each abstract page
      and confirm title + authors before submitting.

## arXiv metadata (suggested)

```
Title:    Continuous gauge symmetries, not just permutations, set the floor
          of weight-space interpolation barriers
Primary:  cs.LG
Cross:    cs.AI
License:  CC BY 4.0
Comments: 9 pages, 4 figures; code and raw records at <repo URL>
```

## What to say in the abstract page (if asked for a summary)

Permutation alignment (re-basin) is the standard fix for LMC. We show that
modern decoders carry a second, continuous symmetry — per-channel rescaling
between a normalisation gain and the consuming linear map — that is invisible
to permutations. Two function-identical checkpoints that differ only by such a
rescale interpolate with a +4.50 nat barrier and lose 39 points of top-1; one
line of weight canonicalisation removes it exactly. Base and instruct
TinyLlama share the gauge to 0.18% and are correspondingly barrier-free.

## Outward-facing actions that need your explicit go-ahead

- creating a public GitHub/GitLab repository (the local repo is already
  committed at `~/scratch/tinyllama-gauge-geometry`)
- pushing it anywhere
- submitting to arXiv
- announcing it

I will not do any of these without you saying so.
