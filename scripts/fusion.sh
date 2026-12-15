#!/usr/bin/env bash
# Fusion variants with the terrain encoder: adaptive gated (agm) and cross-attention (cross).
source "$(dirname "$0")/_lib.sh"

for f in agm cross; do
  experiment "${BASE}_aux_${f}" --use-aux --fusion-type "$f"
done
finish
