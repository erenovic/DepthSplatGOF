#!/bin/bash

###################################################################################
# Change: Default values
MODEL_DIR="./outputs/2024-11-12/14-46-23"
ITER=190000

# Usage function
usage() {
  echo "Usage: $0 [-n N_CTXT_VIEWS] [-m MODEL_DIR] [-i ITER]"
  echo
  echo "Options:"
  echo "  -n N_CTXT_VIEWS   Number of context views (default: $N_CTXT_VIEWS)"
  echo "  -m MODEL_DIR      Path to the model directory (default: $MODEL_DIR)"
  echo "  -i ITER           Iteration number (default: $ITER)"
  echo "  -h                Display this help message"
  exit 1
}

# Parse command-line options
while getopts 'n:m:i:h' flag; do
  case "${flag}" in
    n) N_CTXT_VIEWS="${OPTARG}" ;;
    m) MODEL_DIR="${OPTARG}" ;;
    i) ITER="${OPTARG}" ;;
    h) usage ;;  # Display help message
    *) usage ;;  # If invalid option, display usage and exit
  esac
done
###################################################################################

# Initialize conda
eval "$(conda shell.bash hook)"

# Activate your conda environment
module load eth_proxy
conda activate gensplat

export HYDRA_FULL_ERROR=1
export TORCH_USE_CUDA_DSA=1
export CUDA_LAUNCH_BLOCKING=1
export TYPE_CHECKING=1

# KEEP FIXED! Index for evaluation
EVAL_INDEX_PATHS["2"]="assets/dtu_indices/eval/nctxt2.json"
EVAL_INDEX_PATHS["3"]="assets/dtu_indices/eval/nctxt3.json"
EVAL_INDEX_PATHS["4"]="assets/dtu_indices/eval/nctxt4.json"
EVAL_INDEX_PATHS["6"]="assets/dtu_indices/eval/nctxt6.json"

MESH_INDEX_PATHS["2"]="assets/dtu_indices/mesh/nctxt2.json"
MESH_INDEX_PATHS["3"]="assets/dtu_indices/mesh/nctxt3.json"
MESH_INDEX_PATHS["4"]="assets/dtu_indices/mesh/nctxt4.json"
MESH_INDEX_PATHS["6"]="assets/dtu_indices/mesh/nctxt6.json"

# Dataset directory for evaluation
export DATASET_DIR=datasets/mvs_training/dtu_chunks

echo $MODEL_DIR

# KEEP FIXED: Checkpoint dir for evaluation and the iteration for loading
export CHECKPOINT_DIR=$MODEL_DIR/checkpoints

# Find the CHECKPOINT_PATH based on the iteration from the checkpoints folder
export CHECKPOINT_PATH=$(find "$CHECKPOINT_DIR" -name "*step_$ITER.ckpt" -print -quit)

# KEEP FIXED! Output directory for evaluation
BASE_DIR=$MODEL_DIR/dtu_results
export MESH_DIR=$BASE_DIR/mesh/nctxt$N_CTXT_VIEWS
export MESH_SCENE_PARENT_DIR=$MESH_DIR/iter_$ITER/

export TEST_DIR=$BASE_DIR/test/nctxt$N_CTXT_VIEWS
export TEST_SCENE_PARENT_DIR=$TEST_DIR/iter_$ITER/

# KEEP FIXED! Index path for evaluation
export EVAL_INDEX_PATH=${EVAL_INDEX_PATHS[$N_CTXT_VIEWS]}
export MESH_INDEX_PATH=${MESH_INDEX_PATHS[$N_CTXT_VIEWS]}