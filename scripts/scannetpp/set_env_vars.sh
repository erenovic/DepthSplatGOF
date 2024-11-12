#!/bin/bash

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
INDEX_PATHS["2"]="assets/evaluation_index_scannetpp_nctxt2.json"
INDEX_PATHS["4"]="assets/evaluation_index_scannetpp_nctxt4.json"
INDEX_PATHS["6"]="assets/evaluation_index_scannetpp_nctxt6.json"

# Dataset directory for evaluation
DATASET_DIR=datasets/scannetpp/undistorted

# CHANGE: Model path for evaluation
MODEL_DIR=outputs/2024-11-11/11-28-41

# CHANGE: Checkpoint path for evaluation and the iteration for loading
CHECKPOINT_PATH=$MODEL_DIR/checkpoints/epoch_2-step_45000.ckpt
ITER=$(echo $CHECKPOINT_PATH | grep -o -E '[0-9]+' | tail -1)

# CHANGE: Number of context views
N_CTXT_VIEWS=2

# KEEP FIXED! Output directory for evaluation
OUTPUT_DIR=$MODEL_DIR/scannetpp_mesh/nctxt$N_CTXT_VIEWS
SCENE_PARENT_DIR=$OUTPUT_DIR/iter_$ITER/

# KEEP FIXED! Index path for evaluation
INDEX_PATH=${INDEX_PATHS[$N_CTXT_VIEWS]}