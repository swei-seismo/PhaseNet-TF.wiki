# Overview
PhaseNet-TF is development for the purpose of seismic phase picking, epsecially for the weak and noisy signals, for example, from the ocean-bottom seismometers, where the signal is usually more noisy than land stations. And weak phases, such as the slab interface refracted ps and sp waves, though there might be a high chance of wrong picking.

## What this package is for and not for
This package is solely for the phase picking purpose, and is not designed for phase association and relocation, though the inference output format is designed for the following steps processing. Readers may refer to GaMMA(-1D) and (Tele)TomoDD for the following steps.

This package is also not designed to replace PhaseNet. It should be noticed that, from the discussion in [Xi et al. 2024](https://doi.org/10.1093/gji/ggae200), for land stations with a large amount of training dataset, there is no appearant performance gain switching from PhaseNet to PhaseNet-TF. However, for weak signals, especially for the S wave, PhaseNet-TF is proven to have a better performance.

## How to get start
Readers are adviced to look through [Xi et al. 2024](https://doi.org/10.1093/gji/ggae200) to have an overview of the motivation and general structure for developing this package. This tutorial consists of following Google Colab notebooks, and this file is the first one:
1. Introduction
2. Package Installation
3. How to train the model
4. How to do the model inference

# Package structure overview

PhaseNet-TF package is hosted on [GitHub](https://github.com/swei-seismo/PhaseNet-TF), moving from its [origional location](https://github.com/ziyixi/PhaseNet-TF). The strucre of the package is:

```sh
(base) ➜  PhaseNet-TF git:(main) tree .
.
├── Dockerfile # the dockerfile to build a self-alone inference app written in go.
├── LICENSE
├── README.md
├── app # the go inference app
│   └── ...
├── colab_examples # the tutorial doc
│   ├── PhaseNet-TF_Introduction.ipynb
│   ├── PhaseNet-TF_Installation.ipynb
│   ├── PhaseNet-TF_Train.ipynb
│   ├── PhaseNet-TF_Inference.ipynb
│   └── PhaseNet-TF_Go-APP.ipynb
├── configs # the main configuration entry point
│   └── ...
├── dataset # we should put dataset over here
│   └── ...
├── logs
│   └── ...
├── models # Put model here for inference
│   ├── ...
├── notebook # MISC notebooks
│   ├── ...
├── poetry.lock
├── pyproject.toml
├── scripts # some useful scripts
│   └── ...
├── src # the model source files
│   └── ...
```

It's highly adviced to be familiar with the following packages before procedding:

+ [PyTorch](https://pytorch.org/)
+ [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)
+ [Hydra](https://github.com/facebookresearch/hydra)
+ [Poetry](https://python-poetry.org/)

The reason that I have used these frameworks is that they are standard model development framework in Meta. I started to refractor this package in 2022, when I have just finished the MLE internship there, and try to use the framework that I am most familiar with. Though they might be difficult to learn and understand at the first place, there are some advantages:

+ model and configuration is seprated
+ easy to do parallelization
+ the code is elegant (just my opinion)

## Source files (`src`)

```sh
(base) ➜  PhaseNet-TF git:(main) tree -I "__pycache__" src
src
├── __init__.py
├── app.py # start a model inference server with existing checkpoint
├── data # define how to prepare the data for model training and inference
│   ├── __init__.py
│   ├── ai4eps_datamodule.py # Pytorch Lightning data module defination for model training
│   ├── components # Pytorch dataset defination
│   │   ├── __init__.py
│   │   ├── ai4eps.py # training dataset
│   │   ├── tsindex.py # inference dataset
│   │   └── utils.py
│   ├── transforms # data augmentation for model training
│   │   ├── __init__.py
│   │   ├── random_replace_noise.py
│   │   └── random_shift.py
│   └── tsindex_datamodule.py # Pytorch Lightning data module defination for model inference
├── eval.py # calculate model evaluation metrics from the test dataset given a checkpoint
├── export_onnx.py # convert model checkpoint to ONNX format, useful for building go inference app
├── inference # model inference server helper functions
│   ├── __init__.py
│   ├── base_inference.py
│   └── single_inference.py
├── models # define PhaseNet-TF models
│   ├── __init__.py
│   ├── callbacks # PyTorch lightning callback functions
│   │   ├── __init__.py
│   │   ├── batch_inference_step.py
│   │   ├── batch_inference_writer.py
│   │   └── visualize.py
│   ├── components # PyTorch model definations
│   │   ├── __init__.py
│   │   ├── deeplabv3p.py # PhaseNet-TF architecture
│   │   └── unet.py # PhaseNet architecture
│   ├── core_module.py # PyTorch lightning model defination modules
│   ├── loss # loss functions
│   │   ├── __init__.py
│   │   └── focal_loss.py
│   ├── metrics.py # metrics definations
│   ├── spectrogram.py # spectrogram conversion helper functions
│   └── utils
│       ├── __init__.py
│       └── peaks.py # extract the peak of a a phase detection, useful for calculating metrics and outputing inference results
├── predict.py # model inference entry point
├── train.py # model training entry point
└── utils # other helper functions
    ├── __init__.py
    ├── instantiators.py
    ├── logging_utils.py
    ├── pylogger.py
    ├── rich_utils.py
    └── utils.py
```

It's difficult to introduce each piece of the `src` directory. But it would be a good idea to read from `train.py`, and have a general idea on how the configurations and models are loaded on-demand. There is no strict module import at this file, instead, the modules are loaded with Hydra configuration files.


## Configuration files (`configs`)

```sh
(base) ➜  PhaseNet-TF git:(main) tree -L 1 configs
configs
├── __init__.py
├── app
├── app.yaml # used for app.py in src
├── callbacks # PyTorch lightning callbacks
├── data # src/data related configurations
├── experiment # most of the time we only modify here
├── export_onnx.yaml # used for export_onnx.py in src
├── extras
├── hydra # computing resources related, for example, Slurm configs
├── logger # logging configs
├── model # define the models
├── paths
├── predict.yaml # used for predict.py in src
├── train.yaml # used for train.py in src
└── trainer # define PyTorch lightning trainer modules
```

It's highly adviced to read [Hydra](https://github.com/facebookresearch/hydra) document first to have a better understanding of this part. Here I am going to take `train.yaml` as an example.
```yaml
# @package _global_

# specify here default configuration
# order of defaults determines the order in which configs override each other
defaults:
  - _self_
  - data: ai4eps.yaml
  - model: deeplabv3p.yaml
  - callbacks: default.yaml
  - logger: null # set logger here or use command line (e.g. `python train.py logger=tensorboard`)
  - trainer: default.yaml
  - paths: default.yaml
  - extras: default.yaml
  - hydra: default.yaml

  # experiment configs allow for version control of specific hyperparameters
  # e.g. best hyperparameters for given model and datamodule
  - experiment: null

  # config for hyperparameter optimization
  - hparams_search: null

  # optional local config for machine/user specific settings
  # it's optional since it doesn't need to exist and is excluded from version control
  - optional local: default.yaml

  # debugging config (enable through command line, e.g. `python train.py debug=default)
  - debug: null

# task name, determines output directory path
task_name: "train"

# tags to help you identify your experiments
# you can overwrite this in experiment configs
# overwrite from command line with `python train.py tags="[first_tag, second_tag]"`
tags: ["dev"]

# set False to skip model training
train: True

# evaluate on test set, using best model weights achieved during training
# lightning chooses best weights based on the metric specified in checkpoint callback
test: True

# compile model for faster training with pytorch 2.0
compile: False

# simply provide checkpoint path to resume training
ckpt_path: null

# seed for random number generators in pytorch, numpy and python.random
seed: 3407

# set to True when using A100 GPUs, https://pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
float32_matmul_precision_medium: True
```

In the first part, the `default` section loads configuration files in the sub-directory. For example, by default, we load `data/ai4eps.yaml` as the data section of this configuration file, i.e., in `train.py`, it can be loaded as `conf.data`. In the second part, there are some job specific configurations, detailed usage should be refered from `train.py`. The reason that `train.py` can load `train.yaml` is that we specify this yaml file in `train.py`.

Per Hydra's documentation, we can run `python -m src.train experiment=production_default` to override the experiment config from null to the configuration file located at `experiment/production_default.yaml`. Let's have a look at `experiment/production_default.yaml`:

```yaml
# @package _global_

# to execute this experiment run:
# python train.py experiment=example

defaults:
  - override /trainer: multiple_gpu.yaml
  - override /logger: wandb.yaml
  - override /hydra: slurm_2n8g_v100.yaml

# all parameters below will be merged with parameters from default configurations set above
# this allows you to overwrite only specified parameters

tags: ["production", "mul_nodes", "wandb"]

seed: 3407

callbacks:
  visualize:
    if_log_train: true
    if_log_val: true
    if_log_test: true
    log_every_n_epoch: 20

logger:
  wandb:
    project: "PhaseNet-TF"

model:
  output_classes_weight: [0.20, 0.20, 0.60, 0.0]

trainer:
  max_epochs: 200
```

This file have overrided several configurations in other config files. Of course we can directly run something as `python -m src.train seed=xxx logger.wandb.project=PhaseNet-TF ...`. But it will be very tedious to write so without any readability. Instead, it's adviced to write all the customized configurations in the `experiment` directory and directly override with its name in the command line.

Here I have provided several useful experiment customization files to use, included in the `experiment` directory:

+ `configs/experiment/production_default.yaml`: Train model on MSU ICER
+ `configs/experiment/production_inference.yaml`: Run model inference on MSU ICER
+ `configs/experiment/icer_dev.yaml`: Local development on MSU ICER

# Development guide

As this package is built on top of PyTorch lightning framework. `src/models/core_module.py`, where this framework is called, is the core module of this package (as its name). Entry point files like `src/train.py` just provides the ability to load configurations and call this core module using PyTorch lighting's trainer. Other files in `src` are called by the core module afterwards.

So when do the package development, it's important to understand how PyTorch lightning works. Readers are adviced to refer to [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) documentation for implementation details.