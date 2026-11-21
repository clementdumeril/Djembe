#!/bin/bash
# The study: GNN, MLP and transformers on the soloist, and the design study of the GNN.
# One task = (test unit, seed): PROTOCOL=take -> 45 tasks (15 takes x 3 seeds), PROTOCOL=piece -> 9 (3 pieces x 3 seeds).
# GROUP=families (GNN, MLP, both transformers, plus B1/B2 and the real soloist) or GROUP=design (the GNN variants).
# Submit from the repository root on the cluster, e.g.:
#
#   PROTOCOL=take  GROUP=families DJEMBE_VENV=$HOME/envs/djembe DJEMBE_OUT=$HOME/djembe_runs sbatch -A <account> --array=0-44 slurm/study_array.sbatch
#   PROTOCOL=take  GROUP=design   DJEMBE_VENV=$HOME/envs/djembe DJEMBE_OUT=$HOME/djembe_runs sbatch -A <account> --array=0-44 slurm/study_array.sbatch
#   PROTOCOL=piece GROUP=families ... --array=0-8      PROTOCOL=piece GROUP=design ... --array=0-8
#
#SBATCH --job-name=djembe-study
#SBATCH --partition=savio2_htc
#SBATCH --cpus-per-task=2
#SBATCH --time=05:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out

# No -u: the ml/pytorch module's activation script reads unset variables.
set -eo pipefail
module load ml/pytorch/2.3.1-py3.11.7
source "${DJEMBE_VENV:-/global/scratch/users/$USER/envs/djembe}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

PROTOCOL=${PROTOCOL:?set PROTOCOL to take or piece}
GROUP=${GROUP:?set GROUP to families or design}
SEEDS=${SEEDS:-"0 1 2"}
case "$GROUP" in
  families) MODELS="GNN MLP Transformer Transformer_matched"; REFS=--references ;;
  design)   MODELS="GNN_sum GNN_max GNN_attn GNN_shared GNN_no_next_pulse GNN_no_same_pulse GNN_no_prev_cycle GNN_L1 GNN_L2 GNN_L4 GNN_L6 GNN_d32 GNN_d128"; REFS=--no-references ;;
  *) echo "GROUP must be families or design"; exit 1 ;;
esac
OUT_DIR=${DJEMBE_OUT:-/global/scratch/users/$USER/djembe_runs}/study_${PROTOCOL}_${GROUP}/$SLURM_ARRAY_JOB_ID
mkdir -p "$OUT_DIR/grids"

echo "task $SLURM_ARRAY_TASK_ID: protocol $PROTOCOL, group $GROUP"
python experiments/study/run.py --protocol "$PROTOCOL" --index "$SLURM_ARRAY_TASK_ID" --seeds $SEEDS --device cpu \
    --models $MODELS $REFS --out "$OUT_DIR/part_${SLURM_ARRAY_TASK_ID}.json" --save-dir "$OUT_DIR/grids"
