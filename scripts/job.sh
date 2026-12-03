#!/bin/bash
#SBATCH --job-name=eth_mugs_train   # Name of the job
#SBATCH --time=01:00:00             # Maximum runtime in HH:MM:SS
#SBATCH --ntasks=1                  # Number of tasks
#SBATCH --mem-per-cpu=1G            # Memory per CPU
#SBATCH --output=output_%j.out      # Standard output log
#SBATCH --error=error_%j.err        # Standard error log

python -m src.train -d ./datasets --ckpt_dir ./checkpoints
