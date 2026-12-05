#!/usr/bin/env bash
# Exp2: p_mode='p' sensitivity analysis.
#
# Usage:
#   bash run_exp2_p_mode_p.sh
#
# Sweep 5 datasets x 7 models x pn x pe.
# pn and pe over {0.8, 0.9, 0.95, 0.975, 0.99} -> 25 combinations per (dataset, model).
# All other hyper-parameters are kept identical to run_exp1_p_mode_p.sh.

set -uo pipefail

SEED=2026

DATASETS=(
    "CoauthorshipCora"
    "Yelp3k"
    "IMDB4k"
    "News20"
    "CoauthorshipDBLP"
)  # 数据集由小到大

MODELS=(
    "DHP"
    "UniSAGE"
    "UniGAT"
    "UniGIN"
    "HGNN"
    "HGNNP"
    "AllSet"
)

PN_VALUES=(0.8 0.9 0.95 0.975 0.99)
PE_VALUES=(0.8 0.9 0.95 0.975 0.99)

for DATASET in "${DATASETS[@]}"; do
    for MODEL in "${MODELS[@]}"; do
        for pn in "${PN_VALUES[@]}"; do
            for pe in "${PE_VALUES[@]}"; do
                printf '\n==== dataset=%s model=%s pn=%s pe=%s seed=%d ====\n' "$DATASET" "$MODEL" "$pn" "$pe" "$SEED"
                python main.py \
                    -dataset "$DATASET" \
                    -model "$MODEL" \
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
                    -pn $pn \
                    -pe $pe \
                    -n_smoothing_train 1000 \
                    -n_smoothing 10000 \
                    -max_b1 70 \
                    -max_b2 70 \
                    -model_dir "./models_rq4_1/" \
                    -output_dir "./results_rq4_1/" \
                    -force_training \
                    || echo "FAILED: dataset=$DATASET model=$MODEL pn=$pn pe=$pe"
            done
        done
    done
done
