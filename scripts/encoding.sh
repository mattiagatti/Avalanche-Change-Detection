#!/usr/bin/env bash
# Invalid-pixel encoding for the final model (SAR only): invalid -> 0 plus one mask channel
# per band ("mask"), and plain clipping to [-40, 20] dB ("clip"). The main models use the two
# sentinel values.
source "$(dirname "$0")/_lib.sh"

for e in mask clip; do
  experiment "${BASE}_${e}" --input-encoding "$e"
done
finish
