#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/nfs196/wjx/projects/PMP/codes
exp_name="BA"
sub_exp_name="preact_resnet18_cifar10_badnets_a2o_train_model_cont_src"
# sub_exp_name="test"
# sub_exp_name="visualize"
config_path="/nfs196/wjx/projects/PMP/codes/experiments/${exp_name}/cont/${sub_exp_name}.yaml"
python ../core/train_model_cont_ba.py --config_path ${config_path}