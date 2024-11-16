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

python --version

echo ""
echo "----> STARTING EVALUATION"
#################################################################
#################################################################

echo "N_CTXT_VIEWS    = $N_CTXT_VIEWS"
echo "CHECKPOINT_PATH = $CHECKPOINT_PATH"
echo "ITER            = $ITER"
echo "INDEX_PATH      = $INDEX_PATH"
echo "OUTPUT_DIR      = $OUTPUT_DIR"
echo "SCENE_PARENT_DIR= $SCENE_PARENT_DIR"

python -m src.evaluate_mesh2 +experiment=dtu \
    meshing.mesh_evaluation_cfg.scene_parent_dir=$SCENE_PARENT_DIR \
    dataset.name=camera_dtu \
    dataset.roots=[datasets/mvs_training/dtu_chunks/test] \
    dataset.scene_ids=[] \
    dataset.image_shape=[256,256] \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=$INDEX_PATH \
    meshing.model_path=$CHECKPOINT_PATH
    # --dataset scannet \
    # --dataset_dir $DATASET_DIR \
    # --index_path $INDEX_PATH \
    # --thresh 0.01