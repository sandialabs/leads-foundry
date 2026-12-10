YAML_PRE=$(mktemp)
YAML_FREEZE=$(mktemp)
YAML_LORA=$(mktemp)


sbatch run.sh "$(cat config.yaml)"


yq eval-all 'select(fi == 0).trainer.callbacks += select(fi == 1).Load' config.yaml mods.yaml | \
            yq 'select(document_index == 0)' > $YAML_PRE
yq eval -i '.trainer.logger[1].init_args.run_name="pre"' $YAML_PRE
sbatch run.sh "$(cat $YAML_PRE)"


yq eval-all 'select(fi == 0).trainer.callbacks += select(fi == 1).Freeze' $YAML_PRE mods.yaml | \
            yq 'select(document_index == 0)' > $YAML_FREEZE
yq eval -i '.trainer.logger[1].init_args.run_name="freeze"' $YAML_FREEZE
sbatch run.sh "$(cat $YAML_FREEZE)"


for RANK in 8 32 128; do
  yq '.LoRa.init_args.rank = '$RANK'' mods.yaml | \
        yq eval-all  'select(fi == 0).trainer.callbacks += select(fi == 1).LoRa' $YAML_PRE - | \
        yq 'select(document_index == 0)' > $YAML_LORA
  yq eval -i '.trainer.logger[1].init_args.run_name="lora'$RANK'"' $YAML_LORA
  sbatch run.sh "$(cat $YAML_LORA)"
done
