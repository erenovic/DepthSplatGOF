#!/bin/bash

# Source the parse_args.sh script to access the function
. ./scripts/parse_args.sh

# Call parse_args and pass variable names to set them indirectly
parse_args "$@"

. ./scripts/re10k/set_env_vars.sh -n $N_CTXT_VIEWS -m $MODEL_DIR -i $ITER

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
echo "----> STARTING TESTING"
#################################################################
#################################################################

echo "N_CTXT_VIEWS          = $N_CTXT_VIEWS"
echo "INDEX_PATH            = $EVAL_INDEX_PATH"
echo "CHECKPOINT_PATH       = $CHECKPOINT_PATH"
echo "ITER                  = $ITER"
echo "TEST_SCENE_PARENT_DIR = $TEST_SCENE_PARENT_DIR"

# evaluate on re10k
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=re10k \
    wandb.mode=disabled \
    mode=test \
    dataset.test_chunk_interval=1 \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=$EVAL_INDEX_PATH \
    model.encoder.upsample_factor=8 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.gaussian_regressor_channels=16 \
    model.encoder.feature_upsampler_channels=64 \
    checkpointing.pretrained_model=$CHECKPOINT_PATH \
    test.compute_scores=true \
    test.save_image=true \
    test.save_depth=true \
    test.save_gt_image=false \
    output_dir=$TEST_SCENE_PARENT_DIR
