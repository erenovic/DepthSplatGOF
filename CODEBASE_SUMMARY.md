# DepthSplatGOF Codebase Overview

## Purpose and High-Level Idea
DepthSplat unifies feed-forward depth estimation and 3D Gaussian splatting. The system consumes multi-view image context and predicts Gaussian primitives in a single forward pass, allowing the same network to output depth maps and render novel views through differentiable splatting. It targets datasets like RealEstate10K and DL3DV, enabling cross-task synergy: depth prediction benefits from radiance modeling, while Gaussians inherit geometry cues from depth reasoning.

## Repository Layout
- `src/main.py`: Hydra-driven entrypoint configuring training/testing, logging (W&B or local), checkpointing, distributed strategy, and data modules.
- `src/model/encoder/encoder_depthsplat.py`: Core feed-forward encoder producing depth maps, feature volumes, and Gaussian parameters from context images.
- `src/model/decoder/decoder_splatting_cuda.py`: CUDA-based renderer converting predicted Gaussians into RGB, depth, normals, distortion, and alpha accumulation.
- `src/model/model_wrapper.py`: PyTorch Lightning module orchestrating end-to-end optimization, loss aggregation, and validation/testing utilities.
- `src/dataset`, `src/loss`, `src/visualization`, and `scripts/`: Dataset loaders, loss definitions, visualization helpers, and runnable scripts for training/inference.

## Data Flow and Training Pipeline
1. **Configuration & Launch** (`src/main.py`)
   - Hydra loads `config/main.yaml`; optional eval config duplicated for periodic validation.
   - Output directory, logging (W&B/local), checkpointing, and resume logic are initialized.
   - A `Trainer` is created with GPU acceleration, gradient clipping, distributed strategy, and customizable validation intervals.

2. **Batch Preparation** (`src/model/model_wrapper.py`)
   - Incoming batches are adapted via `get_data_shim`, ensuring camera intrinsics/extrinsics, near/far planes, and images are formatted consistently.
   - Images are shaped as `(B, V, C, H, W)`; target views carry supervision images/depth if available.

3. **Encoder: Feed-forward Gaussian & Depth Estimation** (`src/model/encoder/encoder_depthsplat.py`)
   - **Feature extraction**: A MultiView UniMatch backbone extracts multi-scale features without plane sweeping, configured by scale count, upsampling, ViT type, and UNet channels.
   - **Depth prediction**: `MultiViewUniMatch` infers per-view dense depth distributions across candidate planes, optionally supervising intermediate scales.
   - **Feature upsampling & aggregation**: A resize-conv upsampler lifts features back to full resolution; attention-aware UNet blocks fuse image RGB, predicted depth, and match probabilities.
   - **Feature volume construction**: 2D features and cost volumes are lifted into a 3D feature volume with visibility masks using camera intrinsics/extrinsics.
   - **Gaussian regression**: A head predicts per-pixel Gaussian parameters (opacity, xy offsets, scales/rotations via adapter, SH color, optional mask). Offsets refine ray sampling; sigmoid activations constrain opacity/offsets.
   - **Output packaging**: Predicted depths can be returned standalone (depth-only mode) or converted—with offsets and depths—into Gaussian means, covariances, rotations/scales, spherical harmonics, opacities, and masks.

4. **Decoder: Differentiable Rendering** (`src/model/decoder/decoder_splatting_cuda.py`)
   - Gaussians are tiled per target view and splatted via CUDA kernels (`gof_render.render`), respecting per-scene background color and optional scale invariance.
   - Outputs include RGB color, normalized surface normals, depth maps, accumulated alpha, and distortion maps for supervision or logging.
   - Separate depth-only rendering mode is available for metrics or visualization.

5. **Losses & Optimization** (`src/model/model_wrapper.py`)
   - Loss modules (e.g., photometric, depth consistency, normal consistency, teacher depth) are configured and stored in a `ModuleDict`.
   - Training step runs encoder -> decoder; losses are summed with optional intermediate-depth supervision and mask pruning.
   - Optimizers support separate learning rates for submodules (monodepth, feature volume, transformations, SDF networks) with warm-up and weight decay.
   - Gradient clipping and optional depth-predictor freezing are applied via Lightning Trainer setup.

6. **Validation, Visualization, and Testing** (`src/model/model_wrapper.py`)
   - Validation hooks render images/depth, compute PSNR/SSIM/LPIPS and depth metrics (AbsRel, RMSE, L1), and log to W&B/local storage.
   - Visualization utilities add labels, color maps, camera paths (including wobble/stabilization), projections, and videos; optional saving of GT/input frames and depth arrays is supported.
   - Benchmarks record encoder/decoder timing; configurable time-skip steps allow amortizing expensive evaluations.

7. **Mesh/Surface Extraction**
   - Utilities in `src/surfacing` (e.g., `extract_mesh_sdf.py`, `extract_mesh_tsdf.py`) convert predicted fields or splats into meshes using marching cubes/tetrahedra with binary search and rescaling.

## Model Characteristics
- **Feed-forward Gaussian primitive estimation**: Directly regresses Gaussian parameters from images without iterative optimization, enabling real-time rendering and training scalability.
- **Depth-guided radiance**: Depth predictor informs Gaussian placement and opacity; SH color and covariance are learned jointly with depth, encouraging geometric consistency.
- **Multi-view awareness**: Attention across views and nearest-view subsampling improve correspondence quality; feature volumes encode visibility and geometry.
- **Flexible supervision**: Supports pure depth training, joint color+depth, intermediate-depth losses, teacher depth, and distortion/alpha regularization.

## Gaussian Opacity Fields (GOF) versus vanilla Gaussian splatting
- **GOF renderer replaces vanilla splatting**: The decoder calls `gof_render.render`, which wraps the Gaussian Opacity Fields rasterizer to emit color, normals, depth, alpha accumulation, and distortion in one pass while supporting scale-invariant normalization and per-Gaussian opacity masks.【F:src/model/decoder/decoder_splatting_cuda.py†L15-L97】 This supersedes the older `render_cuda` path (kept only as commented code) used in vanilla Gaussian splatting.
- **GOF-aware meshing pipeline**: Mesh extraction runs a dedicated `mesh_gof` mode that feeds encoder-predicted Gaussians to GOF marching-tetrahedra integration, then rescales the mesh back to world space; parallel modes exist for SDF/TSDF but GOF is the default surface path for predicted splats.【F:src/model/model_wrapper.py†L1199-L1344】
- **Bindings and utilities**: The `src/gof_binding` utilities provide GOF scene, training, and integration helpers reused by renderers and surfacing scripts, reflecting the codebase’s shift from pure depth-splatting toward GOF-native rendering and optimization hooks.【F:src/model/decoder/gof_render.py†L1-L119】【F:src/gof_binding/training.py†L25-L28】

## Typical Training/Inference Steps
1. Prepare datasets (RealEstate10K or DL3DV) and download pre-trained depth backbones; configure W&B credentials and checkpoints.
2. Launch a script from `scripts/` (e.g., `scripts/re10k_256x256_depthsplat_base.sh`) which calls `python src/main.py` with dataset/model settings.
3. During training: encoder predicts Gaussians + depths → decoder renders target views → losses computed → optimizer updates.
4. For inference: run depth-only scripts or rendering pipelines to generate scale-consistent depth maps or novel views; optional mesh extraction using surfacing tools.

## Outputs
- Rendered RGB/normal/depth images and videos.
- Depth maps (optionally concatenated/NumPy dumps) for evaluation or downstream tasks.
- Meshes extracted from Gaussian fields or SDF/TSDF volumes.
- Logged metrics and visualizations via W&B or local filesystem.
