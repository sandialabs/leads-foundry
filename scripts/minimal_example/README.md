# SPNN pretraining/Poisson fine tuning 

These scripts pre-train a transformer backbone with randomly generated metriplectic systems and finetunes to learn the mapping from the RHS to a nonlinear poisson equation to the solution. We compare this training strategy to monolithicly training an identical model for the poisson task.

To run, 

`./run.sh`

The scripts provide logging via mlflow,

`mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000`
