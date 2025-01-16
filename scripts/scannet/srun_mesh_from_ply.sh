#!/bin/bash

# Source the parse_args.sh script to access the function
. ./scripts/parse_args.sh

# Call parse_args and pass variable names to set them indirectly
parse_args "$@"

. ./scripts/scannet/set_env_vars.sh -n $N_CTXT_VIEWS -m $MODEL_DIR -i $ITER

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
echo "----> STARTING MESHING FROM PLY"
#################################################################
#################################################################

echo "N_CTXT_VIEWS    = $N_CTXT_VIEWS"
echo "CHECKPOINT_PATH = $CHECKPOINT_PATH"
echo "ITER            = $ITER"
echo "INDEX_PATH      = $INDEX_PATH"
echo "OUTPUT_DIR      = $OUTPUT_DIR"

CUDA_VISIBLE_DEVICES=0 python -m src.extract_mesh +experiment=re10k \
    wandb.mode=disabled \
    mode=test \
    dataset.name=camera_scannet \
    dataset.scene_ids=[] \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=$INDEX_PATH \
    model.encoder.upsample_factor=8 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.gaussian_regressor_channels=16 \
    model.encoder.feature_upsampler_channels=64 \
    meshing.ply_path=output/finetune_base/iter_0/bac90b67024759ee/ply/gaussians_30000.ply
    # output_dir=output/init_from_model
    # train.viewer=true
    # checkpointing.resume=true \
