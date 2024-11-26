#!/bin/bash

# Run set_env_vars.sh to set variables
source ./scripts/scannetpp/set_env_vars.sh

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

python -m src.evaluate_mesh \
    --scene_parent_dir $SCENE_PARENT_DIR \
    --dataset scannetpp \
    --dataset_dir $DATASET_DIR \
    --index_path $INDEX_PATH \
    --thresh 0.01