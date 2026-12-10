# Distributed parallel training for SPNN pretraining

These scripts pre-train a transformer backbone with randomly generated metriplectic systems using distributed data parallel training. Jobs are submitted via SLURM

To submit a job, 

`sbatch run.sh`

The scripts provide logging via mlflow,

`mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000`
