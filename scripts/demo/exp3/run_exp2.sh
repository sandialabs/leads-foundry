#!/bin/sh

# Find the package root; should change eventually 
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../" && pwd)"
# BASE_CONFIG_PATH: configs removed; provide your own config path here
# BASE_CONFIG_PATH="path/to/your/config.yaml"

# Remove old stuff 
just cleanexperiment

python -m leads_foundry.train_network fit -c $BASE_CONFIG_PATH \
     -c pretrain_specific.yaml \
     --trainer.devices 6,7 \
     --trainer.max_epochs 10 \
     --model.init_args.backbone.init_args.num_layers 4 \

