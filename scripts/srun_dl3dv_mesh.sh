#!/bin/bash

### e.g. request 4 nodes with 1 gpu each, totally 4 gpus (WORLD_SIZE==4)
### Note: --gres=gpu:x should equal to ntasks-per-node
#SBATCH --job-name=trainjob_scratch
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

MODEL_DIR=outputs/2024-10-29/10-38-45
ITERATION=5000
N_CTXT_VIEWS=4
# INDEX_PATH=assets/dl3dv_start_0_distance_10_ctx_2v_tgt_4v.json
# INDEX_PATH=assets/dl3dv_start_0_distance_50_ctx_2v_tgt_4v_video_0-50.json
INDEX_PATH=assets/dl3dv_start_0_distance_50_ctx_4v_tgt_4v_video_0-50.json
OUTPUT_DIR=$MODEL_DIR/mesh

# evaluate on re10k
CUDA_VISIBLE_DEVICES=0 python -m src.extract_mesh +experiment=dl3dv \
    wandb.mode=disabled \
    mode=test \
    dataset.name=camera_dl3dv \
    dataset.near=1. \
    dataset.far=200. \
    dataset.scene_ids=[] \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=$INDEX_PATH \
    dataset.scene_ids=['06da796666297fe4c683c231edf56ec00148a6a52ab5bb159fe1be31f53a58df','0853979305f7ecb80bd8fc2c8df916410d471ef04ed5f1a64e9651baa41d7695','0a1b7c20a92c43c6b8954b1ac909fb2f0fa8b2997b80604bc8bbec80a1cb2da3','07d9f9724ca854fae07cb4c57d7ea22bf667d5decd4058f547728922f909956b','093ef327b4e4f9d4ee52c02a354a53558a8652157fb0d58f3b4a708734afb334','2cbfe28643b6636f9c70813cae7625aa858a352109493ac70fb429ce94dd55b3','341b4ff3dfd3d377d7167bd81f443bedafbff003bf04881b99760fc0aeb69510','374ffd0c5ff8e544f588f1da3ce0d5b69dc39ff3af95d7ccec480fe5e533c45e'] \
    model.encoder.upsample_factor=8 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.gaussian_regressor_channels=16 \
    model.encoder.feature_upsampler_channels=64 \
    output_dir=$OUTPUT_DIR \
    +model_dir=$MODEL_DIR \
    +iteration=$ITERATION \
    +filter_mesh=true +texture_mesh=true \
    +n_binary_steps=8

    # dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_10_ctx_2v_tgt_4v.json \
    # dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_50_ctx_4v_tgt_4v_video_0-50.json \
    # model.encoder.grid_sample_disable_cudnn=true \


# python -m src.main +experiment=dl3dv \
#     wandb.mode=disabled \
#     wandb.name=gof_depthsplat \
#     dataset.test_chunk_interval=1 \
#     checkpointing.pretrained_model=$MODEL_DIR/checkpoints/epoch_0-step_20000.ckpt \
#     mode=test \
#     dataset/view_sampler=evaluation \
#     test.compute_scores=true \
#     wandb.mode=disabled \
    
#     # train.viewer=true
#     # checkpointing.resume=true \
