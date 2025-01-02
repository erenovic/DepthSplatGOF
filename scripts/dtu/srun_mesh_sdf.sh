#!/bin/bash

# Source the parse_args.sh script to access the function
. ./scripts/parse_args.sh

# Call parse_args and pass variable names to set them indirectly
parse_args "$@"

. ./scripts/dtu/set_env_vars.sh -n $N_CTXT_VIEWS -m $MODEL_DIR -i $ITER

#################################################################
echo "Running on $(hostname)"
echo "Submitting the job from directory: $SLURM_SUBMIT_DIR"
echo "Home directory: $HOME"
echo "Using conda environment: $CONDA_PREFIX"
echo "Current working directory: $PWD"
echo "Current node: $SLURM_NODELIST"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

python --version
nvcc --version

echo ""
echo "----> STARTING GAUSSIAN AND DEPTH EXTRACTION"
#################################################################
#################################################################

echo "N_CTXT_VIEWS    = $N_CTXT_VIEWS"
echo "CHECKPOINT_PATH = $CHECKPOINT_PATH"
echo "ITER            = $ITER"
echo "INDEX_PATH      = $MESH_INDEX_PATH"
echo "OUTPUT_DIR      = $MESH_DIR"

# evaluate on dtu
CUDA_VISIBLE_DEVICES=0 python -m src.extract_mesh_sdf +experiment=dtu \
    dataset.scene_ids=[] \
    dataset.name=camera_dtu \
    dataset.test_chunk_interval=1 \
    dataset.image_shape=[608,800] \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$N_CTXT_VIEWS \
    dataset.view_sampler.index_path=$MESH_INDEX_PATH \
    model.encoder.upsample_factor=8 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.gaussian_regressor_channels=16 \
    model.encoder.feature_upsampler_channels=64 \
    model.encoder.feature_volume.sdf_activation=softplus \
    model.encoder.feature_volume.vol_dims=[128,128,128] \
    model.encoder.feature_volume.voxel_size=0.01574803149 \
    model.encoder.costvolume_nearest_n_views=2 \
    model.encoder.multiview_trans_nearest_n_views=2 \
    meshing.model_path=$CHECKPOINT_PATH \
    meshing.export_gaussians=true \
    meshing.extract_all_meshes=true \
    output_dir=$MESH_DIR \
    +set_id=$SET_ID