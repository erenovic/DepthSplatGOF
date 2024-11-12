#!/bin/bash

### e.g. request 4 nodes with 1 gpu each, totally 4 gpus (WORLD_SIZE==4)
### Note: --gres=gpu:x should equal to ntasks-per-node
#SBATCH --job-name=trainjob_scratch
#SBATCH --nodes=1               # should match with trainer.num_nodes
#SBATCH --ntasks-per-node=4
#SBATCH --gpus=rtx_4090:4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=3
#SBATCH --mem-per-cpu=10g
#SBATCH --gres=gpumem:24g        # gpu per node
##SBATCH --constraint=rtx_4090
#SBATCH --time=96:00:00

#SBATCH --output=./slurm_files/%x-%j.out
#SBATCH --error=./slurm_files/%x-%j.err

#SBATCH --mail-type=all
#SBATCH --mail-user=ecetin@student.ethz.ch

# Initialize conda
eval "$(conda shell.bash hook)"

# Activate your conda environment
module load eth_proxy
conda activate gensplat

# optional, for debugging
# master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
# export MASTER_ADDR=$master_addr
# export MASTER_PORT=13579
# export NCCL_P2P_DISABLE=1
# export NCCL_SOCKET_IFNAME=lo
# export NCCL_DEBUG=INFO
export HYDRA_FULL_ERROR=1
export TORCH_USE_CUDA_DSA=1
export CUDA_LAUNCH_BLOCKING=1
export TYPE_CHECKING=1
# optional, set network interface, obtained from ifconfig
# export NCCL_SOCKET_IFNAME=access
# optional, set IB GID index
# export NCCL_IB_GID_INDEX=3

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

srun --gpus=4 --gres=gpumem:24g --cpus-per-task=3 --mem-per-cpu=10g --ntasks=4 \
    python -m src.main +experiment=re10k \
        data_loader.train.batch_size=3 \
        dataset.test_chunk_interval=10 \
        trainer.max_steps=300000 \
        train.no_log_projections=true \
        model.encoder.upsample_factor=8 \
        model.encoder.lowest_feature_resolution=8 \
        model.encoder.gaussian_regressor_channels=16 \
        model.encoder.feature_upsampler_channels=64 \
        model.encoder.return_depth=true \
        optimizer.disable_depth_predictor_optimization=false \
        checkpointing.load=outputs/2024-11-11/11-28-41/checkpoints/epoch_4-step_100000.ckpt \
        wandb.project=depthsplat \
        wandb.name=smoothness_w_depth_normal

        # checkpointing.load=outputs/2024-11-11/11-28-41/checkpoints/epoch_4-step_100000.ckpt \
        # checkpointing.pretrained_depth=pretrained/depthsplat-depth-small-3d79dd5e.pth \
        # output_dir=outputs/2024-10-31/03-28-54
        # checkpointing.pretrained_model=outputs/2024-10-31/03-28-54/checkpoints/epoch_1-step_30000.ckpt \
        # checkpointing.resume=true \
        # checkpointing.pretrained_model=pretrained/depthsplat-gs-small-re10k-256x256-49b2d15c.pth \
        # checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vits.pth \
        # checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
        