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

MODEL_DIR=outputs/2024-10-23/no_mask_depth_distortion
ITERATION=20000
N_CTXT_VIEWS=4
OUTPUT_DIR=$MODEL_DIR/test/dl3dv/iter_$ITERATION/nctxt${N_CTXT_VIEWS}

# evaluate on re10k
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=dl3dv \
    wandb.mode=disabled \
    mode=test \
    dataset.near=1. \
    dataset.far=200. \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_50_ctx_4v_tgt_4v_video_0-50.json \
    model.encoder.upsample_factor=4 \
    model.encoder.lowest_feature_resolution=4 \
    model.encoder.gaussian_regressor_channels=16 \
    model.encoder.feature_upsampler_channels=64 \
    checkpointing.pretrained_model=$MODEL_DIR/checkpoints/epoch_0-step_20000.ckpt \
    test.compute_scores=true \
    test.save_image=true \
    test.save_depth=true \
    test.save_gt_image=false \
    output_dir=$OUTPUT_DIR

    # dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_10_ctx_2v_tgt_4v.json \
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
