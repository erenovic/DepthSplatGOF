#!/bin/bash

### e.g. request 4 nodes with 1 gpu each, totally 4 gpus (WORLD_SIZE==4)
### Note: --gres=gpu:x should equal to ntasks-per-node
#SBATCH --job-name=re10k_all_tests
#SBATCH --nodes=1               # should match with trainer.num_nodes
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem-per-cpu=3g
#SBATCH --gres=gpumem:24g        # gpu per node
##SBATCH --constraint=rtx_4090
#SBATCH --time=4:00:00

#SBATCH --output=./slurm_files/%x-%j.out
#SBATCH --error=./slurm_files/%x-%j.err

#SBATCH --mail-type=all
#SBATCH --mail-user=ecetin@student.ethz.ch

# Extract mesh
source ./scripts/re10k/srun_mesh.sh -n 2 -m outputs/2024-11-12/14-46-23 -i 190000
source ./scripts/re10k/srun_mesh.sh -n 4 -m outputs/2024-11-12/14-46-23 -i 190000
source ./scripts/re10k/srun_mesh.sh -n 6 -m outputs/2024-11-12/14-46-23 -i 190000

# Run test
bash ./scripts/re10k/set_env_vars.sh -n 2 -m outputs/2024-11-12/14-46-23 -i 190000
bash ./scripts/re10k/srun_test.sh