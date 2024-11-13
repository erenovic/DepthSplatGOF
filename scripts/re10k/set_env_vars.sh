#!/bin/bash

###################################################################################
# CHANGE: Default values
N_CTXT_VIEWS=2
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

# Display the parsed options
echo "Using parameters:"
echo "N_CTXT_VIEWS = $N_CTXT_VIEWS"
echo "MODEL_DIR    = $MODEL_DIR"
echo "ITER         = $ITER"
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
INDEX_PATHS["2"]="assets/evaluation_index_re10k_nctxt2.json"
INDEX_PATHS["4"]="assets/evaluation_index_re10k_nctxt4.json"
INDEX_PATHS["6"]="assets/evaluation_index_re10k_nctxt6.json"

# Dataset directory for evaluation (not available for Re10k, no GT mesh)
DATASET_DIR=Not_available

# KEEP FIXED: Checkpoint dir for evaluation and the iteration for loading
CHECKPOINT_DIR=$MODEL_DIR/checkpoints

# Find the CHECKPOINT_PATH based on the iteration from the checkpoints folder
CHECKPOINT_PATH=$(find "$CHECKPOINT_DIR" -name "*step_$ITER.ckpt" -print -quit)

# KEEP FIXED! Output directory for evaluation
OUTPUT_DIR=$MODEL_DIR/re10k_mesh/nctxt$N_CTXT_VIEWS
# OUTPUT_DIR=output/multiview_model/
SCENE_PARENT_DIR=$OUTPUT_DIR/iter_$ITER/

TEST_DIR=$MODEL_DIR/re10k_test/nctxt$N_CTXT_VIEWS

# KEEP FIXED! Index path for evaluation
INDEX_PATH=${INDEX_PATHS[$N_CTXT_VIEWS]}