# #!/bin/bash

EXP_DIR=outputs/2024-12-07/02-01-12
ITER=45000

# bash ./scripts/dtu/srun_extract_gaussians_and_depths.sh -n 3 -i $ITER -m $EXP_DIR -t set0
# bash ./scripts/dtu/srun_mesh.sh -n 3 -i $ITER -m $EXP_DIR -t set0
bash ./scripts/dtu/srun_mesh_eval.sh -n 3 -i $ITER -m $EXP_DIR -t set0

# echo "Running on $(hostname)"
# bash ./scripts/dtu/srun_mesh.sh -n 3 -m outputs/2024-11-26/21-22-32 -i 50000

# echo "Running on $(hostname)"
# bash ./scripts/dtu/srun_mesh_eval.sh -n 3 -m outputs/2024-11-26/21-22-32 -i 50000

# Extract scenes on scannet and then merge them

# bash ./scripts/scannet/srun_mesh.sh -n 2 -m outputs/2024-11-25/01-17-58 -i 150000

# bash ./scripts/scannet/srun_merge_reconstructions.sh -n 2 -m outputs/2024-11-26/21-22-32 -i 55000