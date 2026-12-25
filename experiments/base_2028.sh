#!/bin/sh
set -eu
python train.py --module model --out runs/base_2028 --device auto --lr 0.0003 --steps 5000 --seed 2028
python evaluate.py --module model --checkpoint runs/base_2028/best.pt --split val
