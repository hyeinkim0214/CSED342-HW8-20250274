#!/bin/sh
set -eu
HW8_HEADS=8 HW8_DROP=0.05 HW8_PRE=1 python train.py --module model_refined --out runs/long_pre_drop_lr --device auto --lr 0.0006 --steps 12000 --seed 2026
python evaluate.py --module model_refined --checkpoint runs/long_pre_drop_lr/best.pt --split val
