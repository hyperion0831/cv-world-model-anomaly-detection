#!/usr/bin/env bash
# Phase 1: dedicated RoboTwin collection env on the RTX 5090 (sm_120).
# NOT run automatically — every step is deliberate; read before executing.
# Sources: feasibility report docs/robotwin_adjust_bottle_wm_feasibility_zh.md
# (RoboTwin #52/#108, SAPIEN #243, curobo #596 verified fixes).
set -euo pipefail

CONDA_ROOT=/home/yiru/Downloads/yes
ENV_NAME=robotwin
RT_DIR="${RT_DIR:-$HOME/Documents/RoboTwin}"

# ── 0. preflight: Vulkan must see the 5090 before anything else ──────────
command -v vulkaninfo >/dev/null || {
    echo "vulkaninfo missing: sudo apt install vulkan-tools"; exit 1; }
vulkaninfo --summary | grep -i "deviceName" || {
    echo "Vulkan does not enumerate a GPU — fix the NVIDIA ICD first"; exit 1; }

# ── 1. env: python 3.10, torch cu128 FIRST (overrides the repo's 2.4.1 pin) ─
"$CONDA_ROOT/bin/conda" create -n "$ENV_NAME" python=3.10 -y
PIP="$CONDA_ROOT/envs/$ENV_NAME/bin/pip"
PY="$CONDA_ROOT/envs/$ENV_NAME/bin/python"
"$PIP" install torch==2.7.1 torchvision --index-url https://download.pytorch.org/whl/cu128

# ── 2. RoboTwin + deps (minus torch; numpy MUST stay 1.26.4) ─────────────
[ -d "$RT_DIR" ] || git clone --recurse-submodules \
    https://github.com/RoboTwin-Platform/RoboTwin.git "$RT_DIR"
cd "$RT_DIR"
grep -v "^torch==" scripts/requirements.txt > /tmp/rt_requirements.txt
"$PIP" install -r /tmp/rt_requirements.txt
# pytorch3d SKIPPED on purpose: only needed for pointcloud collection.

# ── 3. CuRobo v0.7.8 from source against torch cu128 (sm_120) ────────────
#    Do NOT upgrade to 0.8.0 (API break: motion_gen/types.math/util.logger gone).
cd envs
[ -d curobo ] || git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git
cd curobo
TORCH_CUDA_ARCH_LIST="12.0" "$PIP" install -e . --no-build-isolation
"$PIP" install warp-lang==1.12.0 setuptools==69.5.1
cd ../..

# ── 4. mplib screw-plan patch (official _install.sh does the same sed) ───
MPLIB_PLANNER=$("$PY" -c "import mplib, os; print(os.path.join(os.path.dirname(mplib.__file__), 'planner.py'))")
sed -i 's/if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:/if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:/' "$MPLIB_PLANNER"

# ── 5. OIDN 2.3.3 swap (Blackwell fix, RoboTwin #52 / SAPIEN #243) ───────
SAPIEN_DIR=$("$PY" -c "import sapien, os; print(os.path.dirname(sapien.__file__))")
OIDN_VER=2.3.3
cd /tmp
wget -nc "https://github.com/RenderKit/oidn/releases/download/v${OIDN_VER}/oidn-${OIDN_VER}.x86_64.linux.tar.gz"
tar xf "oidn-${OIDN_VER}.x86_64.linux.tar.gz"
cp "oidn-${OIDN_VER}.x86_64.linux/lib/libOpenImageDenoise.so.${OIDN_VER}" \
   "oidn-${OIDN_VER}.x86_64.linux/lib/libOpenImageDenoise_core.so.${OIDN_VER}" \
   "oidn-${OIDN_VER}.x86_64.linux/lib/libOpenImageDenoise_device_cuda.so.${OIDN_VER}" \
   "$SAPIEN_DIR/oidn_library/"
sed -i "s/2\.0\.1/${OIDN_VER}/g" "$SAPIEN_DIR/_oidn_tricks.py"

# ── 6. assets (~15 GB from HF) + config path fix ─────────────────────────
cd "$RT_DIR"
bash scripts/_download_assets.sh
"$PY" scripts/update_embodiment_config_path.py || true

# ── 7. smoke: renderer, then 2 clean episodes ────────────────────────────
"$PY" scripts/test_render.py          # must print "Render Well", no OIDN errors
# bash collect_data.sh adjust_bottle demo_clean 0   # uncomment when ready

echo "robotwin env ready. Watchdog + resume advice: see README.md"
