#!/usr/bin/env bash
# The terrain encoder fed with one layer: local incidence angle only, and slope only.
# train_main.sh trains it with both.
source "$(dirname "$0")/_lib.sh"

for a in lia slope; do
  experiment "${BASE}_aux-${a}" --use-aux --aux "$a"
done
finish
