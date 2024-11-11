#!/bin/bash

### e.g. request 4 nodes with 1 gpu each, totally 4 gpus (WORLD_SIZE==4)
### Note: --gres=gpu:x should equal to ntasks-per-node
#SBATCH --job-name=re10k_mesh
#SBATCH --nodes=1               # should match with trainer.num_nodes
########SBATCH --ntasks=2              # total number of tasks (CPU cores)
#SBATCH --ntasks-per-node=2
##SBATCH --gpus-per-node=2
#SBATCH --gpus=rtx_4090:2
########SBATCH --cpus-per-task=3
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=10g
#SBATCH --gres=gpumem:24g        # gpu per node
##SBATCH --constraint=rtx_4090
#SBATCH --time=24:00:00

#SBATCH --output=./slurm_files/%x-%j.out
#SBATCH --error=./slurm_files/%x-%j.err

#SBATCH --mail-type=all
#SBATCH --mail-user=ecetin@student.ethz.ch

# Initialize conda
eval "$(conda shell.bash hook)"

# Activate your conda environment
module load eth_proxy
conda activate gensplat

export HYDRA_FULL_ERROR=1
export TORCH_USE_CUDA_DSA=1
export CUDA_LAUNCH_BLOCKING=1
export TYPE_CHECKING=1

#################################################################
echo "STARTING THE TRAINING"
echo "Running on $(hostname)"
echo "Submitting the job from directory: $SLURM_SUBMIT_DIR"
echo "Home directory: $HOME"
echo "Using conda environment: $CONDA_PREFIX"
echo "Current working directory: $PWD"
echo "Current node: $SLURM_NODELIST"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
#################################################################
#################################################################
python --version
nvcc --version

# Declare an associative array
declare -A INDEX_PATHS

# Add key-value pairs
INDEX_PATHS["2"]="assets/evaluation_index_re10k_nctxt2.json"
INDEX_PATHS["4"]="assets/evaluation_index_re10k_nctxt4.json"
INDEX_PATHS["6"]="assets/evaluation_index_re10k_nctxt6.json"

MODEL_DIR=outputs/2024-11-09/13-58-40
CHECKPOINT_PATH=$MODEL_DIR/checkpoints/epoch_1-step_30000.ckpt
N_CTXT_VIEWS=4

OUTPUT_DIR=$MODEL_DIR/re10k_mesh/nctxt$N_CTXT_VIEWS
INDEX_PATH=${INDEX_PATHS[$N_CTXT_VIEWS]}

# Create a dictionary here which has the keys as N_CTXT_VIEWS and values as INDEX_PATHs
# Then pick one INDEX_PATH based on the N_CTXT_VIEWS

# evaluate on re10k
CUDA_VISIBLE_DEVICES=0 python -m src.extract_mesh +experiment=re10k \
    wandb.mode=disabled \
    mode=test \
    dataset.name=camera_re10k \
    dataset.scene_ids=[] \
    dataset.image_shape=[360,640] \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=$INDEX_PATH \
    model.encoder.upsample_factor=8 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.gaussian_regressor_channels=16 \
    model.encoder.feature_upsampler_channels=64 \
    meshing.model_path=$CHECKPOINT_PATH \
    output_dir=$OUTPUT_DIR
    # train.viewer=true
    # checkpointing.resume=true \
