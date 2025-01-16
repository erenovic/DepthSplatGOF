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

echo "SCENE_PARENT_DIR= $MESH_SCENE_PARENT_DIR"
echo "MESH_INDEX_PATH = $MESH_INDEX_PATH"
echo "N_CTXT_VIEWS    = $N_CTXT_VIEWS"
echo "CHECKPOINT_PATH = $CHECKPOINT_PATH"
echo "ITER            = $ITER"

# If eval index is empty string, then give error
if [ -z "$MESH_INDEX_PATH" ]; then
    echo "----> MESH_INDEX_PATH is empty. Please provide a valid path."
    exit 1
fi

python -m src.evaluate_mesh +experiment=dtu \
    dataset.name=camera_dtu \
    dataset.roots=[datasets/mvs_training/dtu_chunks] \
    dataset.scene_ids=[] \
    meshing.mesh_evaluation_cfg.scene_parent_dir=$MESH_SCENE_PARENT_DIR \
    +set_id=$SET_ID
