#!/bin/sh -l

# SLURM SUBMIT SCRIPT
#SBATCH --nodes=1
#SBATCH --partition=$PARTITION
#SBATCH --time=0-02:00:00

cd $WORKDIR

srun uv run main.py fit --config "$1"
