#!/bin/sh
set -eu
HW8_HEADS=8 HW8_DROP=0.05 HW8_PRE=1 python train.py --module model_refined --out runs/pre_drop_lr_2027 --device auto --lr 0.0006 --steps 5000 --seed 2027
python evaluate.py --module model_refined --checkpoint runs/pre_drop_lr_2027/best.pt --split val
