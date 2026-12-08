# robotwin_collect — RoboTwin `adjust_bottle` → IWS world-model data

All new code for the RoboTwin data line lives in this folder. Design doc:
`docs/robotwin_adjust_bottle_wm_feasibility_zh.md`. Decisions locked 2026-08-19:
action space = **A1** (14-d: measured qpos ×12 + commanded gripper ×2);
rollout = **Phase 0 first** (HF pre-collected episodes, commanded-joint actions).

## Files

| file | role |
|---|---|
| `convert_to_iws.py` | RoboTwin hdf5 (XPolicyLab AND legacy layouts, auto-detected) → IWS `episode_*.hdf5` |
| `iws_dataset.py` | `RoboTwinDataset` — verbatim fork of `sim_aloha_dataset.py`, reads `/action` directly (all deviations marked `# CHANGED`) |
| `setup_env.sh` | Phase 1: the dedicated collection conda env (SAPIEN 3 + CuRobo on the RTX 5090) |

Outside this folder (2 small hooks, see the delivery template):
`interactive_world_sim/experiments/exp_latent_dyn.py` (+guarded registration),
`configurations/dataset/robotwin_dataset.yaml` (new config-group file).

## Phase 0 walkthrough (iws env, no new environment needed)

```bash
# 1. fetch pre-collected clean episodes (~300 MB, 50 eps)
mkdir -p data/robotwin_raw && cd data/robotwin_raw
wget "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/main/dataset/adjust_bottle/aloha-agilex_clean_50.zip"
unzip -q aloha-agilex_clean_50.zip -d clean_50 && cd ../..
# NOTE: demo_clean.zip is the SAME 50 episodes re-exported in the XPolicyLab
# layout (verified: same-index action diff 2.7e-8) — do NOT merge both.

# 2. convert (auto-detects layout; last 2 episodes -> val/)
python robotwin_collect/convert_to_iws.py \
    --src "data/robotwin_raw/clean_50/**/*.hdf5" \
    --out data/robotwin/adjust_bottle --val_n 2

# 3. train stage 1 (AE). Stage-1 memory scales with horizon (frames are
#    flattened into the batch): on the 32 GB 5090 use batch 1 x horizon <= 4.
python main.py +name=robotwin_ae experiment=exp_latent_dyn \
    dataset=robotwin_dataset algorithm=latent_world_model \
    algorithm.action_dim=14 algorithm.training_stage=1 \
    dataset.horizon=2 dataset.val_horizon=4 dataset.pad_after=1 \
    experiment.training.batch_size=1 experiment.training.max_steps=<N> \
    wandb.entity=local wandb.mode=disabled

# 4. train stage 2 (dynamics) from the stage-1 ckpt — NOTE: load via
#    algorithm.load_ae (encoder/decoder weights). `load=` is the Lightning
#    full-state resume path and is blocked by torch>=2.6 weights_only on
#    fresh cross-stage loads.
python main.py +name=robotwin_dyn experiment=exp_latent_dyn \
    dataset=robotwin_dataset algorithm=latent_world_model \
    algorithm.action_dim=14 algorithm.training_stage=2 \
    algorithm.sampling_strategy=terminal_only \
    algorithm.noise_scheduler.loss_weighting=uniform \
    'algorithm.load_ae=<stage1_run>/checkpoints/<ckpt>' \
    experiment.training.batch_size=4 \
    wandb.entity=local wandb.mode=disabled
```

## Data contract written by the converter

```
/action                  (T,14) float32   [qL1..6, gL | qR1..6, gR]
/obs/joint_pos           (T,14) float32   == /action in Phase 0
/obs/ee_pos              (T,2,4,4) float32  measured world-frame EE (arm0=left)
/obs/images/head_camera  (T,128,128,3) uint8 RGB, chunks (1,128,128,3)
root attrs: action_semantics ("commanded_drive_target" in Phase 0 —
            measured qpos is NOT in stock RoboTwin files; it leads achieved
            by ~1 frame / 60 ms), action_layout, source_format, source_file,
            frequency, converter_version
```

Alignment: action[i] and frame[i] come from the same RoboTwin pkl frame
(IWS colocated/INBOUND convention). Images: cv2.imdecode gives RGB directly
(RoboTwin encodes RGB arrays; never cvtColor), center-crop 240² → 128
INTER_AREA — same preprocessing family as the PushT collector.

## Known caveats (Phase 0)

- Frame Δt is NOT uniform (save_freq=15 plus segment-boundary frames; no
  timestamps stored) — acceptable for pipeline validation, fixed in Phase 1
  by recording physics-step indices ourselves.
- Actions are commanded drive targets, not measured qpos (Phase 1 fixes).
- Stage-1 A100 flash-attention detection bug (`major >= 8` matches sm_120)
  is already fixed in the main working tree (`attention.py`, `major == 8`);
  a fresh origin/main checkout needs that fix or stage 2 dies with
  "No available kernel" under 32-true precision.
