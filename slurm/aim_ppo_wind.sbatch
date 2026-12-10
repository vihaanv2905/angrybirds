#!/bin/bash
# Part 3: Train Wind-Adaptive π_aim with 360-deg Wind Domain Randomization,
# OpenAI ADR curriculum, Bounded-Mean PPO, and `rliable` + Anthropic evaluation.
#
# Recommended 3-seed Great Lakes submission (16 CPUs avoids engin1 36-core queue cap):
#   for s in 0 1 2; do
#     sbatch slurm/aim_ppo_wind.sbatch w1_wind_adr_s${s} --seed ${s}
#   done
#
# Afterwards, run multi-seed rliable + pass^5 evaluation across all 3 seeds:
#   python scripts/eval_wind_dr.py runs/w1_wind_adr_s0 runs/w1_wind_adr_s1 runs/w1_wind_adr_s2 \
#       --out runs/w1_wind_adr_benchmark.json
#SBATCH --job-name=aim-wind
#SBATCH --account=engin1
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
RUN_NAME=${1:?usage: sbatch slurm/aim_ppo_wind.sbatch <run_name> [extra train/aim_ppo.py options]}
shift
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
source .venv/bin/activate
echo "job $SLURM_JOB_ID on $(hostname), $SLURM_CPUS_PER_TASK cpus, wind-DR run $RUN_NAME"
python train/aim_ppo.py \
    --run-name "$RUN_NAME" \
    --n-envs $((SLURM_CPUS_PER_TASK - 2)) \
    --ckpt-dir "$AB_CKPT_DIR" \
    --wind-dr \
    --wind-adr \
    --level-mix 0.8 \
    --total-steps 5000000 \
    --lr 1.5e-4 \
    --lr-schedule linear \
    --ent-coef 0.005 \
    --batch-size 448 \
    "$@"

python scripts/eval_wind_dr.py "runs/$RUN_NAME" --out "runs/$RUN_NAME/wind_benchmark.json"
