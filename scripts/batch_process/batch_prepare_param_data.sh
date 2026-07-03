#!/bin/bash
# 设置环境变量
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/nfs196/wjx/projects/PMP/codes

# 设置实验名
exp_name="LT"  # 可替换为其他模型名称

# 配置文件路径
config_dir="/nfs196/wjx/projects/PMP/codes/experiments/${exp_name}/prepare_param"

# 遍历指定目录下的所有 YAML 配置文件
for config_file in "${config_dir}"/*.yaml; do
    if [ -f "$config_file" ]; then
        # 获取文件名（去掉目录和扩展名）
        sub_exp_name=$(basename "$config_file" .yaml)

        # 打印当前正在处理的配置文件
        echo "Running configuration: $config_file with sub_exp_name: $sub_exp_name"

        # 运行 Python 脚本
        python ../../core/prepare_param_data.py --config_path "$config_file"
    else
        echo "No YAML files found in ${config_dir}"
    fi
done
