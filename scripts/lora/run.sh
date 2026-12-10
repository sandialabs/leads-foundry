#!/bin/sh

echo pretraining
uv run main.py fit --config config_pretrain.yaml

echo finetuning
uv run main.py fit --config config_finetune.yaml
