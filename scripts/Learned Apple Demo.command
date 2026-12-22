#!/bin/sh
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir/.."
exec .venv/bin/python scripts/manual_apple_aim.py \
  --execute --continuous-seconds 2 --repeat-session \
  --session-seconds 1200 --max-illuminations 1000 \
  --config config/camera/physical_demo.toml \
  --wait-fire-model config/models/handheld_wait_fire.json \
  --servo-port /dev/cu.usbmodem5B901515461 \
  --pico-port /dev/cu.usbmodem1101
