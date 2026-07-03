# Parameter Manifold Purification (PMP)

This repository contains the code for **Parameter Manifold Purification (PMP)**. PMP treats degraded model parameters as contaminated parameters and purifies them through parameter-cluster manifold learning and conditional diffusion denoising.

![PMP framework](framework.png)

## Method Overview

PMP contains three main stages:

1. **Parameter-cluster partitioning**
   - Split model parameters into functional parameter clusters.
   - Each cluster corresponds to the parameters of a small functional unit, such as weights/biases from aggregation layers and affine parameters from normalization layers.

2. **Implicit manifold learning**
   - Use an implicit manifold auto-encoder to map high-dimensional parameter clusters into compact latent manifolds.
   - Positional embeddings are used to preserve the global location information of each parameter cluster.
   - Parameter reconstruction is optimized with the parameter-cluster discrepancy loss.

3. **Implicit manifold denoising**
   - Train a conditional diffusion model on latent parameter-cluster manifolds.
   - At inference time, contaminated parameters are encoded, denoised in the latent space, and decoded back to purified model parameters.

## Code Structure

```text
core/
  train_model_base.py      # train clean/reference models
  prepare_param_data.py    # extract and organize parameter clusters
  train_ae.py              # train implicit manifold auto-encoder
  train_diffusion.py       # train conditional diffusion model
  test_diffusion.py        # purify parameters and evaluate purified models

models/
  base/                    # ResNet / PreAct-ResNet / ViT backbones
  ae/                      # implicit manifold auto-encoder
  diffusion/               # DDPM and denoising networks
  position/                # positional embeddings for parameter clusters

loaders/                   # image and parameter data loaders
loss/                      # task loss and reconstruction / PCD-style losses
metrics/                   # evaluation metrics
optimization/              # optimizers and schedulers
scripts/                   # shell entry points for main stages
utils/                     # logging and training utilities
```

## Main Pipeline

### 1. Train reference and contaminated models

```bash
bash scripts/train_model_base.sh
bash scripts/train_model_cont.sh
```

For backdoor experiments:

```bash
bash scripts/train_model_cont_ba.sh
```

### 2. Prepare parameter-cluster data

```bash
bash scripts/prepare_param_data.sh
```

This step extracts model parameters and organizes them into parameter clusters for manifold learning.

### 3. Train the implicit manifold auto-encoder

```bash
bash scripts/train_ae.sh
```

The auto-encoder learns compact latent manifolds for parameter clusters and reconstructs full parameter clusters with positional information.

### 4. Train the conditional diffusion model

```bash
bash scripts/train_diffusion.sh
```

The diffusion model learns to denoise latent parameter-cluster manifolds conditioned on contaminated parameter representations.

### 5. Purify and evaluate

```bash
bash scripts/test_diffusion.sh
```

This step encodes contaminated model parameters, denoises them, decodes purified parameters, and evaluates the purified model.

## Notes

- Configure dataset paths, checkpoint paths, model type, and experiment settings in the corresponding YAML config files used by the scripts.
- The scripts are organized around the three experimental scenarios in the paper: long-tailed / imbalanced data, noisy labels, and backdoor attacks.
- Before running, set `PYTHONPATH` to the repository root and update `CUDA_VISIBLE_DEVICES` as needed.

