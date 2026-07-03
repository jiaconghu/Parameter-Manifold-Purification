#!/bin/bash
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=/nfs196/wjx/projects/PMP/codes
exp_name="BA" 
sub_exp_name="preactresnet18_tiny_train_model_cont_tgt"
# sub_exp_name="test"
# sub_exp_name="visualize"
config_path="/nfs196/wjx/projects/PMP/codes/experiments/${exp_name}/cont/${sub_exp_name}.yaml"
python ../core/train_model_cont.py --config_path ${config_path}