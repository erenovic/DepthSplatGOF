#!/bin/bash

### e.g. request 4 nodes with 1 gpu each, totally 4 gpus (WORLD_SIZE==4)
### Note: --gres=gpu:x should equal to ntasks-per-node
#SBATCH --job-name=trainjob_scratch
#SBATCH --nodes=1               # should match with trainer.num_nodes
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=5g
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

srun --gpus=1 --gres=gpumem:24g --cpus-per-task=4 --mem-per-cpu=5g --ntasks=1 \
    python -m src.main +experiment=dtu \
        data_loader.train.batch_size=1 \
        dataset.name=dtu \
        dataset.test_chunk_interval=80 \
        dataset.view_sampler.num_context_views=3 \
        dataset.view_sampler.num_target_views=1 \
        dataset.image_shape=[352,352] \
        trainer.max_steps=300000 \
        trainer.val_check_interval=1000 \
        train.eval_model_every_n_val=2 \
        train.no_log_projections=true \
        model.encoder.upsample_factor=8 \
        model.encoder.lowest_feature_resolution=8 \
        model.encoder.gaussian_regressor_channels=16 \
        model.encoder.feature_upsampler_channels=64 \
        model.encoder.return_depth=true \
        model.encoder.supervise_intermediate_depth=false \
        checkpointing.pretrained_depth=pretrained/depthsplat-depth-small-3d79dd5e.pth \
        optimizer.disable_depth_predictor_optimization=false \
        loss=[depth_loss,mse,lpips,sdf_regularization,depth_normal_consistency,depth_distortion] \
        loss.depth_normal_consistency.apply_after_step=20000 \
        loss.depth_distortion.apply_after_step=10000 \
        loss.sdf_regularization.apply_after_step=15000 \
        model.encoder.costvolume_nearest_n_views=2 \
        model.encoder.multiview_trans_nearest_n_views=2 \
        wandb.project=depthsplat_dtu_scan4 \
        wandb.name=front_4_eik_0.001
        # model.encoder.multiview_trans_attn_split=8 \
        # loss.depth_normal_consistency.apply_after_step=0 \
        