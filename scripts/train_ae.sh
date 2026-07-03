#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/nfs196/wjx/projects/PMP/codes
exp_name="NL"  # LT, ablation
sub_exp_name="cifar10_resnet18_train_ae_l" # visualize
# sub_exp_name="test"
# sub_exp_name="visualize"
config_path="/nfs196/wjx/projects/PMP/codes/experiments/${exp_name}/ae/${sub_exp_name}.yaml"
python ../core/train_ae.py --config_path ${config_path}