#!/bin/sh -l

# SLURM SUBMIT SCRIPT
#SBATCH --nodes=1             # This needs to match Trainer(num_nodes=...)
#SBATCH --ntasks-per-node=2
#SBATCH --partition=$PARTITION
#SBATCH --time=0-24:00:00
#SBATCH --gpus-per-node=1

cd $WORKDIR

export ptcount=$1

if [ "$ptcount" -eq 0 ]; then

    for ftcount in 100 1000 10000; do
        export ftcount
        yq \
            'del(.trainer.callbacks[1]) |
             .trainer.logger[1].init_args.experiment_name = "finetune_" + strenv(ptcount) + "_" + strenv(ftcount) |
             .data.init_args.n_samps = env(ftcount)'\
         mae_finetune.yaml | uv run main.py fit --config -
    done

else

    #yq \
    #    '.trainer.callbacks[0].init_args.dirpath = "ckpts/mae_" + strenv(ptcount) |
    #     .trainer.logger[1].init_args.experiment_name = "pretrain_" + strenv(ptcount) |
    #     .data.init_args.n_samps = env(ptcount)'\
    # mae_pretrain.yaml | uv run main.py fit --config -
    
    for ftcount in 100 1000 10000; do
        export ftcount
        yq \
            '.trainer.callbacks[1].init_args.path = "ckpts/mae_" + strenv(ptcount) + "/last.ckpt" |
             .trainer.logger[1].init_args.experiment_name = "finetune_" + strenv(ptcount) + "_" + strenv(ftcount) |
             .data.init_args.n_samps = env(ftcount)'\
         mae_finetune.yaml | uv run main.py fit --config -
    done

fi
