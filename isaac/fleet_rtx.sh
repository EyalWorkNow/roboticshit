#!/usr/bin/env bash
set -e
test "$OMNI_KIT_ACCEPT_EULA" = YES
source_dir=$(cd "$(dirname "$0")" && pwd)
cd /content/usk-rtx
export LD_LIBRARY_PATH=$PWD/graphics:$PWD/local/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export VK_ICD_FILENAMES=$PWD/icd.json
export VK_DRIVER_FILES=$VK_ICD_FILENAMES OMNI_KIT_ALLOW_ROOT=1 XDG_RUNTIME_DIR=$PWD/runtime
unset JPY_PARENT_PID JUPYTERHUB_USER
export USK_OUTPUT=$(mktemp -d "$PWD/run.XXXXXX")/video
export USK_TRACE="${1:?Provide a fleet trace file}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_PRELOAD=/usr/lib64-nvidia/libcuda.so.1
cat >warm.py <<'PYTHON'
import ctypes,runpy,sys,os
lib=ctypes.CDLL('libcuda.so.1')
if lib.cuInit(0)!=0:
    raise RuntimeError('CUDA initialization failed')
p=sys.argv[1]
sys.argv=[p,'--/plugins/carb.tasking.plugin/threadCount=4','--/plugins/omni.tbb.globalcontrol/maxThreadCount=4','--/rtx/post/aa/op=1','--/app/asyncRendering=false']
sys.path.insert(0,os.path.dirname(os.path.abspath(p)))
runpy.run_path(p,run_name='__main__')
PYTHON
log="$USK_OUTPUT.log"
timeout -k 15 1500 kit/bin/python -u warm.py "$source_dir/isaac_fleet.py" >"$log" 2>&1 || { tail -25 "$log"; exit 1; }
grep -E '^USK |Tesla T4' "$log"
test -s "$USK_OUTPUT/result.json"
printf '%s' "$USK_OUTPUT" > latest-fleet.txt
