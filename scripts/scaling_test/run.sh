#!/bin/sh -l

cd $WORKDIR

srun uv run main.py fit --config mae_pretrain.yaml --trainer.num_nodes=$NUM_NODES 

