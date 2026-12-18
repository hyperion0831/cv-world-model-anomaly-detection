# Course report: Catching Broken Dreams: Check-Guided Reinforcement Learning in World Models

Copied into the repository on 2026-12-18 from the workstation's `outputs/report_20261217/` so that the work can continue on another
computer; **this copy is now the one to edit**.

- `main.tex`, `refs.bib`: IEEEtran, also builds on Overleaf (upload `main.tex`, `refs.bib`, `figs/`).
- `build_pdf.sh`: local build with [tectonic](https://tectonic-typesetting.github.io) (on PATH, or `TECTONIC=/path/to/tectonic`) -> `main.pdf` (git-ignored).
- `figs/`: the figures as the paper uses them (force-added; `*.png` is ignored repo-wide).
- `fig_src/`: the scripts that draw them (`build_teaser.py` + `assets/` + `teaser.pptx` for Fig. 1, `make_hacking.py`, `make_fixcurve.py`,
  `make_hold.py`, ...). They read results from the workstation's `outputs/diagnostics/...` by absolute path, so they rerun only there.
- `refs_check.md`: how each reference was checked.

Analysis code behind the numbers: `ood/rope/analysis/` (rope_fix, ood_rope, cz_compare) and `ood/general/` (PushT task-agnostic detector).
Small weights: `repro_assets/ood/rope/verifier_v2.ts` (the clamp verifier the check-guided rope RL uses),
`repro_assets/ood/general/clfG_s*.pt` (the task-agnostic GRU). The data, rollouts and labels stay in the workstation's `outputs/`.
