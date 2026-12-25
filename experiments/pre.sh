#!/bin/sh
set -eu
HW8_HEADS=8 HW8_DROP=0.1 HW8_PRE=1 python train.py --module model_refined --out runs/pre --device auto --lr 0.0003 --steps 5000 --seed 2026
python evaluate.py --module model_refined --checkpoint runs/pre/best.pt --split val
