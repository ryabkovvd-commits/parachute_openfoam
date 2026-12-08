#!/bin/bash
#SBATCH -J sectorrecover
#SBATCH -p compute1
#SBATCH --nodes=1-3
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=36
#SBATCH --threads-per-core=1
#SBATCH -t 2-00:00:00
#SBATCH -o %x-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
python=${NOS6_PYTHON:-}
if [[ -z "$python" ]]; then
    python=/home/016/apps/dashboard/anaconda3/bin/python
    [[ -x "$python" ]] || python=python3
fi
"$python" -B -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Set NOS6_PYTHON to Python 3.10 or newer")'
"$python" -B -c 'import numpy; print("NumPy", numpy.__version__)'
# Match the controller to the layout granted when this allocation starts.
exec "$python" -B -u -c '
import os
import sys
sys.path.insert(0, "cluster")
import sector_recover as recovery
nodes = int(os.environ["SLURM_JOB_NUM_NODES"])
if not 1 <= nodes <= 3:
    sys.exit("Expected from one to three Slurm nodes.")
recovery.trim.NODES = nodes
recovery.trim.WORKERS = recovery.trim.SLOTS_PER_NODE * nodes
sys.exit(recovery.main())
' "$@"
