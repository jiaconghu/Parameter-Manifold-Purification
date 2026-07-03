#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/nfs196/wjx/projects/PMP/codes
exp_name="ablation" 
sub_exp_name="resnet56_cifar10_prepare_cluster_tgt"
# sub_exp_name="test"
# sub_exp_name="visualize"
config_path="/nfs196/wjx/projects/PMP/codes/experiments/${exp_name}/prepare_param/${sub_exp_name}.yaml"
python ../core/prepare_param_data.py --config_path ${config_path}