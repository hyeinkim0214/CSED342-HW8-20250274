#!/bin/sh
set -eu
HW8_HEADS=4 HW8_DROP=0.1 HW8_PRE=0 python train.py --module model_refined --out runs/refinement --device auto
python evaluate.py --module model_refined --checkpoint runs/refinement/best.pt --split val
