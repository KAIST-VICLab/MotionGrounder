#!/bin/bash
# All 52 benchmark videos x 3 prompt types (Caption, Subject, Scene) with the paper's settings.
python inference.py \
  --config configs/motiongrounder.yaml \
  --dataset_dir MotionGrounder-Dataset \
  --output_dir outputs/motiongrounder
