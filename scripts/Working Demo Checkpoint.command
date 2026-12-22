#!/bin/sh
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir/.."
checkpoint_script=$(mktemp -t apple-demo-checkpoint)
trap 'rm -f "$checkpoint_script"' EXIT HUP INT TERM
git show working-static-demo-20261222:scripts/manual_apple_aim.py > "$checkpoint_script"
.venv/bin/python "$checkpoint_script" --execute --continuous-seconds 2 --repeat-session \
  --servo-port /dev/cu.usbmodem5B901515461 --pico-port /dev/cu.usbmodem1101
