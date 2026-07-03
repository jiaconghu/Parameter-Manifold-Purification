#!/bin/bash
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/nfs196/wjx/projects/PMP/codes
exp_name="LT" #LT BA NL
sub_exp_name="resnet32_cifar100_train_model_base_tgt_sm0"
# sub_exp_name="test"
# sub_exp_name="visualize"
config_path="/nfs196/wjx/projects/PMP/codes/experiments/${exp_name}/base/${sub_exp_name}.yaml"
python ../core/train_model_base.py --config_path ${config_path}