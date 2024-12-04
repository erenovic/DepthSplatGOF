#!/bin/bash

### e.g. request 4 nodes with 1 gpu each, totally 4 gpus (WORLD_SIZE==4)
### Note: --gres=gpu:x should equal to ntasks-per-node
#SBATCH --job-name=trainjob_scratch
#SBATCH --nodes=1               # should match with trainer.num_nodes
#SBATCH --ntasks-per-node=4
#SBATCH --gpus=rtx_4090:4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=5g
#SBATCH --gres=gpumem:24g        # gpu per node
##SBATCH --constraint=rtx_4090
#SBATCH --time=48:00:00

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

srun --gpus=4 --gres=gpumem:24g --cpus-per-task=4 --mem-per-cpu=5g --ntasks=4 \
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
        checkpointing.load=outputs/2024-11-28/00-10-11/checkpoints/epoch_2-step_50000.ckpt \
        loss=[mse,lpips,smoothness,depth_normal_consistency,opacity_reg] \
        wandb.project=depthsplat \
        wandb.name=multiplier_1 \
        output_dir=outputs/2024-11-28/00-10-11

        # output_dir=outputs/2024-10-31/03-28-54
        # checkpointing.pretrained_model=outputs/2024-10-31/03-28-54/checkpoints/epoch_1-step_30000.ckpt \
        # checkpointing.resume=true \
        # checkpointing.pretrained_model=pretrained/depthsplat-gs-small-re10k-256x256-49b2d15c.pth \
        # checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vits.pth \
        # checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
        