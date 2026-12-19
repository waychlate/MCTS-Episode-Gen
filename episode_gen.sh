#!/bin/bash
#SBATCH --job-name=mcts_episode_gen
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=khek.do@ufl.edu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2gb
#SBATCH --array=1-80
#SBATCH --time=20:00:00
#SBATCH --output=logs/mcts_%A_%a.log
echo "Job Start"
date;hostname;pwd
echo "---"

module purge
module load python/3.11

cd /home/khek.do/MCTS-Episode-Gen/

# venv is set up once by hand before submitting (python -m venv .venv && pip install -r requirements.txt);
# 80 array tasks installing into one shared venv at once can corrupt it.
source .venv/bin/activate

python -u episode_gen.py     # each array task claims episode numbers via placeholder files until 2000 exist

echo "Job End"
date
echo "---"
