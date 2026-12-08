#!/bin/bash
#SBATCH -J articlesense
#SBATCH -p compute1
#SBATCH -N 1
#SBATCH -n 36
#SBATCH --array=0-6
#SBATCH -t 2-00:00:00
#SBATCH -o %x-%A_%a.out
# Second-stage exploratory study, AFTER reviewing the fixed-form convergence control.
# First argument is an explicit CFD budget; 2000 is not assumed sufficient for moment.
# sbatch cluster/article_sensitivity.slurm CFD_ITERATIONS [30|45]
set -euo pipefail
B=${SLURM_SUBMIT_DIR:?Submit from project root}
P=${NOS6_DIAG_PYTHON:-/home/016/apps/dashboard/anaconda3/bin/python}
ITERS=${1:?Supply the CFD iteration budget chosen after the convergence control}
ANGLE=${2:-30}
TASK=${SLURM_ARRAY_TASK_ID:?Submit as an array}
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
export OMP_NUM_THREADS=1
"$P" "$B/coupled/article_sensitivity.py" "$TASK" --cfd-iters "$ITERS" --angle "$ANGLE" --plan-only
W="$B/run/article_sensitivity/${SLURM_ARRAY_JOB_ID:?}/a${ANGLE}_p${TASK}"
mkdir -p "$(dirname "$W")"
mkdir "$W"
cp -a "$B/coupled" "$W/code"
cd "$W"
"$P" - <<'PY'
from pathlib import Path
import hashlib,json
p=Path('code');h={f.relative_to(p).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p.rglob('*')) if f.is_file() and f.suffix in {'.py','.txt','.cpp','.h'}}
Path('source_sha256.json').write_text(json.dumps(h,indent=2)+'\n')
PY
"$P" code/article_sensitivity.py "$TASK" --cfd-iters "$ITERS" --angle "$ANGLE" 2>&1 | tee solve.log
# No cluster rendering; collect numeric evidence with article_collect.slurm later.
