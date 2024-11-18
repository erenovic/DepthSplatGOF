#!/bin/bash

# Source the parse_args.sh script to access the function
. ./scripts/parse_args.sh

# Call parse_args and pass variable names to set them indirectly
parse_args "$@"

. ./scripts/dl3dv/set_env_vars.sh -n $N_CTXT_VIEWS -m $MODEL_DIR -i $ITER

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
echo "----> STARTING MESHING"
#################################################################
#################################################################

echo "N_CTXT_VIEWS    = $N_CTXT_VIEWS"
echo "CHECKPOINT_PATH = $CHECKPOINT_PATH"
echo "ITER            = $ITER"
echo "INDEX_PATH      = $INDEX_PATH"
echo "OUTPUT_DIR      = $OUTPUT_DIR"

# evaluate on re10k
CUDA_VISIBLE_DEVICES=0 python -m src.extract_mesh +experiment=dl3dv \
    wandb.mode=disabled \
    mode=test \
    dataset.name=camera_dl3dv \
    dataset.near=1. \
    dataset.far=200. \
    dataset.scene_ids=[] \
    dataset.image_shape=[256,256] \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=$INDEX_PATH \
    model.encoder.upsample_factor=8 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.gaussian_regressor_channels=16 \
    model.encoder.feature_upsampler_channels=64 \
    meshing.model_path=$CHECKPOINT_PATH \
    meshing.extract_all_meshes=false \
    meshing.export_gaussians=false \
    
    output_dir=$OUTPUT_DIR