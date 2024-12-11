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
echo "----> STARTING VIEWER"
#################################################################
#################################################################

echo "N_CTXT_VIEWS          = $N_CTXT_VIEWS"
echo "CHECKPOINT_PATH       = $CHECKPOINT_PATH"
echo "ITER                  = $ITER"
echo "MESH_SCENE_PARENT_DIR = $MESH_SCENE_PARENT_DIR"
echo "SCENE                 = $SCENE"

CUDA_VISIBLE_DEVICES=0 python -m src.viewer \
    dataset=dtu \
    dataset.name=camera_dtu \
    dataset.scene_ids=[] \
    dataset.test_chunk_interval=1 \
    dataset.image_shape=[256,256] \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=$MESH_INDEX_PATH \
    scene_dir=$MESH_SCENE_PARENT_DIR/$SET_ID/$SCENE 
    
# python -m vis_frustums.dtu_check dataset=dtu dataset.name=camera_dtu dataset.scene_ids=[] dataset.test_chunk_interval=1 dataset.image_shape=[256,256] dataset/view_sampler=evaluation dataset.view_sampler.num_context_views=3 dataset.view_sampler.index_path=assets/dtu_indices/mesh/nctxt3.json ply_dir=outputs/2024-11-12/14-46-23/dtu_results/mesh/nctxt3/iter_190000/scan24_train/00