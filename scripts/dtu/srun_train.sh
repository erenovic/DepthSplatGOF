#!/bin/bash

### e.g. request 4 nodes with 1 gpu each, totally 4 gpus (WORLD_SIZE==4)
### Note: --gres=gpu:x should equal to ntasks-per-node
#SBATCH --job-name=srun_train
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

python -m src.main +experiment=dtu \
    data_loader.train.batch_size=1 \
    dataset.name=dtu \
    dataset.test_chunk_interval=80 \
    dataset.view_sampler.num_context_views=3 \
    dataset.view_sampler.num_target_views=1 \
    dataset.image_shape=[352,352] \
    trainer.max_steps=300000 \
    trainer.val_check_interval=5000 \
    train.eval_model_every_n_val=1 \
    train.no_log_projections=true \
    model.encoder.upsample_factor=8 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.gaussian_regressor_channels=16 \
    model.encoder.feature_upsampler_channels=64 \
    model.encoder.return_depth=true \
    model.encoder.supervise_intermediate_depth=false \
    checkpointing.load=outputs/2025-01-11/12-15-10/checkpoints/epoch_0-step_20000.ckpt \
    optimizer.disable_depth_predictor_optimization=false \
    loss=[mse,lpips,depth_loss,sdf_regularization,depth_normal_consistency] \
    loss.depth_normal_consistency.apply_after_step=50000 \
    wandb.project=depthsplat_dtu_scan4 \
    wandb.name=volume_depthsplat_noeik_4batch_continue \
    model.encoder.feature_volume.sdf_activation=softplus \
    output_dir=outputs/2025-01-11/12-15-10
    # wandb.mode=disabled \
    # output_dir=outputs/2025-01-10/15-52-46 \
    # wandb.mode=disabled \
    # loss.depth_distortion.apply_after_step=30000 \
    # output_dir=outputs/2025-01-02/10-37-25 \
    # model.encoder.feature_volume.sdf_activation=softplus \
    # dataset.overfit_to_scene=scan4 \
    # model.encoder.feature_volume.vol_dims=[128,128,128] \
    # model.encoder.feature_volume.voxel_size=0.01574803149 \
    
    # checkpointing.no_strict_load=true \
    # checkpointing.pretrained_model=pretrained/depthsplat-gs-small-re10k-256x256-49b2d15c.pth \
    # checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vits.pth \
    # checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
    
# OUTPUT_DIR=outputs/2024-12-24/13-11-24

# python -m src.main +experiment=dtu \
#     mode=mesh_gof \
#     data_loader.train.batch_size=1 \
#     data_loader.train.num_workers=0 \
#     data_loader.val.num_workers=0 \
#     data_loader.test.num_workers=0 \
#     dataset.name=dtu \
#     dataset.test_chunk_interval=1 \
#     dataset/view_sampler=evaluation \
#     dataset.view_sampler.index_path=assets/evaluation_index_dtu.json \
#     dataset.image_shape=[256,256] \
#     trainer.max_steps=300000 \
#     trainer.val_check_interval=100 \
#     train.eval_model_every_n_val=1 \
#     train.no_log_projections=true \
#     model.encoder.upsample_factor=8 \
#     model.encoder.lowest_feature_resolution=8 \
#     model.encoder.gaussian_regressor_channels=16 \
#     model.encoder.feature_upsampler_channels=64 \
#     model.encoder.return_depth=true \
#     model.encoder.supervise_intermediate_depth=false \
#     checkpointing.load=$OUTPUT_DIR/checkpoints/epoch_12-step_300000.ckpt \
#     optimizer.disable_depth_predictor_optimization=false \
#     loss=[depth_loss,mse,lpips,sdf_regularization] \
#     wandb.project=depthsplat_dtu_scan4 \
#     wandb.name=deneme wandb.mode=disabled \
#     output_dir=$OUTPUT_DIR