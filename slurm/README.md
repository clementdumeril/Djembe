# Running the study on a Slurm cluster

One task of the job array = one training set and seed: (held-out take, seed) for the `take` protocol (45 tasks), (held-out piece, seed) for the `piece` protocol (9 tasks). Each task trains its models, scores them on the held-out take(s), generates a soloist with each and writes one JSON part; the parts are then merged into one result file. Partition, module and scratch paths in the scripts are those of the cluster the runs used; adapt them to yours.

## 1. Once: code and environment

```bash
cd /global/scratch/users/$USER
git clone https://github.com/clementdumeril/Djembe.git && cd Djembe
bash slurm/setup_env.sh        # venv in scratch on top of the ml/pytorch module
```

## 2. Once: the annotations (about 10 MB)

The corpus is CC BY-NC-ND 4.0: it stays in your scratch space and is never committed. Compute nodes may not reach the internet, so prepare the data before submitting:

```bash
module load ml/pytorch/2.3.1-py3.11.7 && source /global/scratch/users/$USER/envs/djembe/bin/activate
python -m djembe.dataset download   # from OSF
python -m djembe.dataset build      # output/events.csv
python -m pytest -q                 # optional check
```

## 3. Submit

`GROUP=families` trains the GNN, the MLP and both transformers (with B1, B2 and the real soloist as references); `GROUP=design` trains the 13 variants of the GNN. About one hour per task.

```bash
mkdir -p slurm/logs
export DJEMBE_VENV=$HOME/envs/djembe DJEMBE_OUT=$HOME/djembe_runs
PROTOCOL=take  GROUP=families sbatch -A <account> --array=0-44 slurm/study_array.sbatch
PROTOCOL=take  GROUP=design   sbatch -A <account> --array=0-44 slurm/study_array.sbatch
PROTOCOL=piece GROUP=families sbatch -A <account> --array=0-8  slurm/study_array.sbatch
PROTOCOL=piece GROUP=design   sbatch -A <account> --array=0-8  slurm/study_array.sbatch
squeue -u $USER
```

## 4. Merge

Both groups of one protocol are summarised together (the design variants are compared with the GNN of the families run):

```bash
python experiments/study/summarise.py $DJEMBE_OUT/study_take_families/<JOBID>/part_*.json $DJEMBE_OUT/study_take_design/<JOBID>/part_*.json \
    --out $DJEMBE_OUT/study_take.json --expect-seeds 3
python experiments/study/summarise.py $DJEMBE_OUT/study_piece_families/<JOBID>/part_*.json $DJEMBE_OUT/study_piece_design/<JOBID>/part_*.json \
    --out $DJEMBE_OUT/study_piece.json --expect-seeds 3
```

Rerun only failed indices with `--array=3,17`. The scripts of the earlier experiments are in [`archive/slurm/`](../archive/slurm/).
