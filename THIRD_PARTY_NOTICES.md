# Third-party sources

Interactive World Simulator is obtained separately from https://github.com/WangYixuan12/interactive_world_sim at commit `3ba69b41d070d7a56e79c287da5b24a7d90742aa`. Its checkpoint, configuration and data revisions are pinned in `research/references/DOWNLOAD_MANIFEST.json`. The upstream repository is not vendored or relicensed here; its own license remains in its checkout. A reference copy is retained in `LICENSES/interactive_world_sim.txt`.

The upstream license contains the following required attribution (referring to the upstream repository):

"This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research template
[repo](https://github.com/buoyancy99/research-template). By its license,
you must keep the above sentence in `README.md` and the `LICENSE` file to
credit the author."

The VX300S URDF is distributed with its source notice and MIT license in `local_runtime/assets/SOURCES.md` and `local_runtime/assets/LICENSE.yixuan_utilities`. Only initialization kinematics use this file; it does not supply a physics engine.

Official real-video download references retain their repository, revision and file hashes in `config/official_sources.json`. Frozen CV states and synthetic sample metadata preserve their source identifiers. Generated demonstration HDF5 files and derived outputs are project artifacts, identified in `docs/experiments.md`.

The MPPI extension was imported from `iws_mppi_min.zip` (SHA-256 `930a8cd9d839fa21f3a0bc0994cfde5980b35fdff4f0865ad3380c7b03ae4247`). `mppi/pose.py` retains the supplied attribution to the ALOHA evaluation implementation and its stated MIT license. The source headers in `mppi/planner.py` and `mppi/wm.py` retain their implementation provenance. Local compatibility changes are described in `docs/mppi.md`; the received planner and pose/reward file are unchanged.
