#!/bin/bash
# Build the authors pinned SGLang 0.5.8 stack (VAGEN 544ee90 scripts/install_sglang.sh) in a fresh venv.
set -eo pipefail
module purge >/dev/null 2>&1; module load singularityce/4.3.1-gcc-8.5.0
SIF=/projects/p53316/containers/sglang-0.5.13-cu130.sif
W=/projects/p53267/vagen-wm
singularity exec -B /projects/p53316,/projects/p53267 --env TMPDIR=$W/tmp,MAX_JOBS=8 $SIF bash -c "
set -eo pipefail
python3 -m venv $W/envs/sglang058
source $W/envs/sglang058/bin/activate
python3 -m pip install -q --upgrade pip
cd $W/VAGEN-0904 && bash scripts/install_sglang.sh
# Added after jobs 9713672/9750676 failed: gym_sokoban needs pkg_resources, and the authors pin these.
python3 -m pip install -q setuptools==79.0.1 gymnasium==1.3.0
"
echo "== INSTALL EXIT $?"
