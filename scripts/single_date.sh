#!/usr/bin/env bash
# Single-date control for the final model: the post-event image only (the pre-event
# branch sees zeros), same encoder and decoder.
source "$(dirname "$0")/_lib.sh"

experiment "${BASE}_postonly" --single-date
finish
