#!/bin/bash

# Source the parse_args.sh script to access the function
. ./scripts/parse_args.sh

# Call parse_args and pass variable names to set them indirectly
parse_args "$@"

. ./scripts/dtu/set_env_vars.sh -n $N_CTXT_VIEWS -m $MODEL_DIR -i $ITER

#################################################################
echo "STARTING THE TRAINING"
echo "Running on $(hostname)"
echo "Submitting the job from directory: $SLURM_SUBMIT_DIR"
echo "Home directory: $HOME"
echo "Using conda environment: $CONDA_PREFIX"
echo "Current working directory: $PWD"
echo "Current node: $SLURM_NODELIST"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
#################################################################
#################################################################
python --version
nvcc --version

MODEL_DIR=outputs/2024-11-01/18-22-37
OUTPUT_DIR=$MODEL_DIR/finetuning
INDEX_PATH=assets/evaluation_index_dtu.json
N_CTXT_VIEWS=4
ITERATION=70000

# evaluate on re10k
CUDA_VISIBLE_DEVICES=0 python -m src.optimize_scene +experiment=dtu \
    wandb.mode=disabled \
    mode=test \
    dataset.name=camera_dtu \
    dataset.scene_ids=["scan63_train"] \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=$INDEX_PATH \
    dataset.is_finetuning=true \
    model.encoder.upsample_factor=8 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.gaussian_regressor_channels=16 \
    model.encoder.feature_upsampler_channels=64 \
    finetuning.colmap_dir=datasets/dtu_colmap
    # train.viewer=true
    # checkpointing.resume=true \
