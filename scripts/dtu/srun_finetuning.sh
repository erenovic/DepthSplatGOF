#!/bin/bash

# Source the parse_args.sh script to access the function
. ./scripts/parse_args.sh

# Call parse_args and pass variable names to set them indirectly
parse_args "$@"

. ./scripts/dtu/set_env_vars.sh -n $N_CTXT_VIEWS -m $MODEL_DIR -i $ITER

#################################################################
echo "Running on $(hostname)"
echo "Submitting the job from directory: $SLURM_SUBMIT_DIR"
echo "Home directory: $HOME"
echo "Using conda environment: $CONDA_PREFIX"
echo "Current working directory: $PWD"
echo "Current node: $SLURM_NODELIST"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

python --version
nvcc --version

echo ""
echo "----> STARTING FINETUNING"
#################################################################
#################################################################

echo "SCENE_PARENT_DIR= $MESH_SCENE_PARENT_DIR"
echo "N_CTXT_VIEWS    = $N_CTXT_VIEWS"
echo "CHECKPOINT_PATH = $CHECKPOINT_PATH"
echo "ITER            = $ITER"
echo "INDEX_PATH      = $MESH_INDEX_PATH"

PLY_PATH=$MESH_SCENE_PARENT_DIR/$SCENE

# evaluate on re10k
CUDA_VISIBLE_DEVICES=0 python -m src.optimize_scene +experiment=dtu \
    wandb.mode=disabled \
    mode=train \
    dataset.name=camera_dtu \
    dataset.scene_ids=[] \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=$MESH_INDEX_PATH \
    dataset.is_finetuning=true \
    model.encoder.upsample_factor=8 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.gaussian_regressor_channels=16 \
    model.encoder.feature_upsampler_channels=64 \
    finetuning.ply_path=$PLY_PATH \
    finetuning.colmap_dir=datasets/dtu_colmap
    # train.viewer=true
    # checkpointing.resume=true \
    # finetuning.model_path=outputs/2024-11-04/14-39-45/checkpoints/epoch_0-step_15000.ckpt \
