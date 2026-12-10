#!/bin/bash -l

# SLURM SUBMIT SCRIPT
#SBATCH --nodes=4             # This needs to match Trainer(num_nodes=...)
#SBATCH --ntasks-per-node=1   # This needs to match Trainer(devices=...)
#SBATCH --partition=$PARTITION
#SBATCH --time=0-02:00:00

cd $WORKDIR

srun uv run main.py fit --config config_pretrain.yaml


