#!/usr/bin/env bash
# The two main models with the revised protocol, each with every seed in SEEDS: the final
# model (SAR only) and the auxiliary-input variant with the LIA + slope encoder. The final
# model's maps feed the analyses and the figures (scripts/analyses.sh).
source "$(dirname "$0")/_lib.sh"

final_model() { train "$@" && evaluate "$1" --save-prob --save-tif; }
each_seed "$BASE" final_model
experiment "${BASE}_aux" --use-aux
finish
