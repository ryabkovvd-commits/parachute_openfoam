#!/bin/bash
#SBATCH -J sectorcampaign
#SBATCH -p compute1
#SBATCH --nodes=2
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=36
#SBATCH --threads-per-core=1
#SBATCH -t 2-00:00:00
#SBATCH -o %x-%j.out
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
module load "${NOS6_OPENFOAM_MODULE:-openfoam/2212}"
python=${NOS6_PYTHON:-}
if [[ -z "$python" ]]; then
    python=/home/016/apps/dashboard/anaconda3/bin/python
    [[ -x "$python" ]] || python=python3
fi
"$python" -B -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Set NOS6_PYTHON to Python 3.10 or newer")'
"$python" -B -c 'import numpy; print("NumPy", numpy.__version__)'
exec "$python" -B -u cluster/sector_campaign.py --work-root "run/sector_campaign/${SLURM_JOB_ID:?}" "$@"
