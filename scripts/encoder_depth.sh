#!/usr/bin/env bash
# Encoder depth: the final model with the four stages of Swin V2 instead of the first two.
source "$(dirname "$0")/_lib.sh"

experiment "${BASE}_stages4" --encoder-stages 4
finish
