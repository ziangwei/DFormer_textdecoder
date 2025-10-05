#!/bin/bash
#
#SBATCH --job-name=nyu_S_efficient_jinaclipv2     # A name for the job
#
#SBATCH --output=slurm_logs/%j_%x.log    # File to write standard output, %j is the job ID
#SBATCH --error=slurm_logs/%j_%x.log     # File to write standard error, %x is the job name
#
#SBATCH --partition=mcml-hgx-h100-94x4  # The partition from your srun command
#SBATCH --qos=mcml                      # The quality of service from your srun command
#SBATCH --gres=gpu:1                    # Number of GPUs
#SBATCH --cpus-per-task=32              # Number of CPUs
#SBATCH --time=30:00:00                 # Max job time (30 hours)
#

## 1. Print Job Information
echo "------------------------------------------------"
echo "Starting job: $SLURM_JOB_NAME"
echo "SLURM JOB ID: $SLURM_JOB_ID"
echo "Running on node: $SLURMD_NODENAME"
echo "Running on partition: $SLURM_JOB_PARTITION"
echo "------------------------------------------------"
echo ""

## 2. Setup Conda Environment
echo "Setting up Conda environment..."

# Define the path to Conda installation
CONDA_BASE_PATH="/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3"

# Initialize Conda for shell interaction
# source "${CONDA_BASE_PATH}/etc/profile.d/conda.sh"
source "${CONDA_BASE_PATH}/bin/activate"

# Activate Conda environment
conda activate test_emk

echo "Conda environment 'test_emk' activated."
echo "Python is sourced from: $(which python)"
echo ""

## 3. Run the Training Script
echo "Executing the training script..."

# Navigate to the script's directory
cd /dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/emk/dformerv2_text/ || exit

# Execute the train.sh script
# The 'bash' command is used in case the script isn't executable
bash ./train_backup.sh

echo "Training script finished."
echo ""

## 4. Final Cleanup
conda deactivate
echo "Finished job: $SLURM_JOB_NAME (ID: $SLURM_JOB_ID)"
echo "Job finished at $(date)"
