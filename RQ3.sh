#!/usr/bin/env bash
# Exp4: p_mode='p' on CoauthorshipDBLP, sweep over 7 models x 9 pn=pe probabilities.
#
# Usage:
#   bash run_exp4_p_mode_p.sh
#
# Fixed settings (from run_exp1_p_mode_p.sh):
#   - dataset=CoauthorshipDBLP
#   - p_mode='p'
#   - n_smoothing_train=1000, n_smoothing=10000
#   - max_b1=70, max_b2=70
#
# This script trains models only (--train_only) and skips certification,
# so it is suitable for comparing clean accuracy across smoothing strengths.
# pn and pe are set equal and swept from 0.1 to 0.9.
# Total: 7 models x 9 probabilities = 63 runs.
#
# A final MLP baseline (no smoothing) is trained with the same hyper-parameters
# for direct comparison.
# nohup ./run_exp4_p_mode_p.sh > exp4.log 2>&1 &

set -uo pipefail

SEED=2026
DATASET="CoauthorshipDBLP"

'''DATASETS=(
    "CoauthorshipCora"
    "Yelp3k"
    "IMDB4k"
    "News20"
    "CoauthorshipDBLP"
)  # 数据集由小到大'''

MODELS=(
    "DHP"
    "UniSAGE"
    "UniGAT"
    "UniGIN"
    "HGNN"
    "HGNNP"
    "AllSet"
)

PROBS=(
    0.1
    0.2
    0.3
    0.4
    0.5
    0.6
    0.7
    0.8
    0.9
)

for model in "${MODELS[@]}"; do
    for prob in "${PROBS[@]}"; do
        printf '\n==== dataset=%s model=%s pn=pe=%.1f seed=%d ====\n' "$DATASET" "$model" "$prob" "$SEED"
        python main.py \
            -dataset "$DATASET" \
            -model "$model" \
            -hidden 64 \
            -drop 0.0 \
            -lr 0.001 \
            -wd 0.0 \
            -criterion "nll" \
            -epochs 200 \
            -patience 50 \
            -min_epochs_before_early_stop 100 \
            -early_stop_min_delta 0.002 \
            -base_eval_samples 7 \
            -seed $SEED \
            -n_per_class 50 \
            -p_mode "p" \
            -pn "$prob" \
            -pe "$prob" \
            -n_smoothing_train 1000 \
            -n_smoothing 10000 \
            -max_b1 70 \
            -max_b2 70 \
            --train_only \
            -model_dir "./models_rq3/" \
            -output_dir "./results_rq3/" \
            || echo "FAILED: dataset=$DATASET model=$model pn=pe=$prob"
    done
done

# Baseline: train an MLP with the same hyper-parameters but without smoothing.
printf '\n==== dataset=%s model=MLP (no smoothing) seed=%d ====\n' "$DATASET" "$SEED"
python main.py \
    -dataset "$DATASET" \
    -model "MLP" \
    -hidden 64 \
    -drop 0.0 \
    -lr 0.001 \
    -wd 0.0 \
    -criterion "nll" \
    -epochs 200 \
    -patience 50 \
    -min_epochs_before_early_stop 100 \
    -early_stop_min_delta 0.002 \
    -base_eval_samples 7 \
    -seed $SEED \
    -n_per_class 50 \
    -model_dir "./models_rq3/" \
    -output_dir "./results_rq3/" \
    || echo "FAILED: dataset=$DATASET model=MLP"
