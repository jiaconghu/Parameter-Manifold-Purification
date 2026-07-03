#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/nfs196/wjx/projects/PMP/codes
exp_name="NL"
sub_exp_name="cifar100_resnet18_train_diffusion"
# sub_exp_name="test"
# sub_exp_name="visualize"
config_path="/nfs196/wjx/projects/PMP/codes/experiments/${exp_name}/diffusion/${sub_exp_name}.yaml"
python ../core/train_diffusion.py --config_path ${config_path}