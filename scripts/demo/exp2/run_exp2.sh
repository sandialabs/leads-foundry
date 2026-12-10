#!/bin/sh

# Find the package root; should change eventually 
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../" && pwd)"
BASE_CONFIG_PATH="$PROJECT_ROOT/src/leads_foundry/configs/burgers.yaml"
# BASE_CONFIG_PATH_FINETUNE="$PROJECT_ROOT/src/leads_foundry/configs/allen_cahn_finetune.yaml"

# Remove old stuff 
just cleanexperiment

python -m leads_foundry.train_network fit -c $BASE_CONFIG_PATH \
     -c pretrain_specific.yaml \
     --trainer.devices 6,7 \
     --trainer.max_epochs 10 \
     --model.init_args.backbone.init_args.num_layers 4 \

mlflow server --backend-store-uri sqlite:///mlflow.db --port 5001