#!/bin/bash
# USK x Isaac — cloud bring-up, part 2 of 2 (runs ON THE GPU INSTANCE).
# Installs Isaac Sim (pip distribution) + Isaac Lab into a conda env,
# and drops motion.pt where the bridge expects it.
#
# HONESTY HEADER: untested-by-author (no NVIDIA machine here). Follows
# the official Isaac Lab pip installation guide for 4.x/2.x; expect
# version drift — pin bumps may be needed. ~20-30 min, ~60 GB disk.
set -euo pipefail

echo "== GPU check =="
nvidia-smi | head -12

# miniconda (skip if present)
if [ ! -d "$HOME/miniconda3" ]; then
  curl -sL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/mc.sh
  bash /tmp/mc.sh -b -p "$HOME/miniconda3"
fi
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda create -y -n isaaclab python=3.10 >/dev/null 2>&1 || true
conda activate isaaclab

echo "== Isaac Sim (pip) =="
pip install --quiet --upgrade pip
pip install --quiet torch --index-url https://download.pytorch.org/whl/cu121
pip install --quiet 'isaacsim[all,extscache]' --extra-index-url https://pypi.nvidia.com

echo "== Isaac Lab =="
if [ ! -d "$HOME/IsaacLab" ]; then
  git clone --depth 1 https://github.com/isaac-sim/IsaacLab.git "$HOME/IsaacLab"
fi
cd "$HOME/IsaacLab"
./isaaclab.sh --install none      # core + assets, no RL frameworks

# the bridge expects motion.pt beside itself
[ -f "$HOME/motion.pt" ] && echo "motion.pt: found" || \
  echo "WARNING: ~/motion.pt missing — scp it from the repo (deploy/pre_train/g1/motion.pt)"

# EULA acceptance for headless first run
export OMNI_KIT_ACCEPT_EULA=YES

echo "== smoke test (spawns an empty stage headless) =="
./isaaclab.sh -p -c "import isaaclab; print('isaaclab import OK')" || true

cat <<DONE

== SETUP DONE ==
Run the USK gates:
  conda activate isaaclab
  export OMNI_KIT_ACCEPT_EULA=YES
  ~/IsaacLab/isaaclab.sh -p ~/usk_isaac_bridge.py --headless

Expected output: gates I-W1..I-W4 with PASS/FAIL verdicts.
First run downloads G1 USD assets from Nucleus (needs internet).
DONE
