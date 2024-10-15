# Dataset

As is widely accepted, deep learning is an integration of data, model, and computing. To train PhaseNet-TF, we need to prepare the dataset first. PhaseNet uses format exactly the same as [Standard Format for Seismic Event Data](https://ai4eps.github.io/homepage/ml4earth/seismic_event_format1/) in AI4EPS project, makes it consistent with PhaseNet. Readers can also refer to the [example dataset](https://www.dropbox.com/scl/fo/ufj5155z83sst6g0vc0cz/AGwKh0GMtJ6NAPVdUNy1xEQ?rlkey=3lbs4pkc2pp96vape7uqwy2ml&st=yte7v96m&dl=0) that I have used to train PhaseNet-TF using Tonga dataset, and `src/data/components/ai4eps.py` about how they are read and processed in PhaseNet-TF.

It's better to have a script that can directly convert mseed files and some input catalog text files to AI4EPS HDF5 format. However, they should locate somewhere in my research directory and I couldn't find them now. I will update them ASAP or write a new one if it's not found.

# How to train PhaseNet-TF

Firstly, generally speaking, there are two environment to train PhaseNet-TF. One is the development environment, usually we use the dev node with GPU, and run the command interactively for debugging and verifying purpose. Another one is the HPC environment, usually we run it through Slurm for most HPCs.

For the development environment, we can simply run
```sh
python -m src.train experiment=icer_dev
```

It should be noticed that we should use `configs/hydra/default.yaml` for Hydra, and there is no need (possibly will raise an error, though I have not tested) to set other Hydra configs. This is the default behavior and there is no need to explicitly set it in the experiment configs.

When we want to train the model with Slurm after verifying it can run locally. We can run it on HPC, take MSU ICER as an example:
```
python -m src.train --multirun hydra/launcher=submitit_slurm experiment=production_default
```

Compared to the development environment, we have to set `--multirun hydra/launcher=submitit_slurm` to enable the Slurm mode. This flag is needed to use Hydra launchers like `configs/hydra/slurm_2n8g_v100.yaml`:

```yaml
defaults:
  - default.yaml

launcher:
  timeout_min: 2880
  nodes: 2
  tasks_per_node: 4
  cpus_per_task: 5
  mem_gb: 320
  gres: gpu:v100:4
  account: cmse
```

Readers may refer to [Hydra Submitit Launcher plugin doc](https://hydra.cc/docs/plugins/submitit_launcher/) for the meaning of each flag. These flags usually have the same name as [Slurm flags](https://slurm.schedmd.com/sbatch.html). For this configuration file, it will instruct Slurm to submit a job running for 2 days, with 2 nodes, 4*5=20 CPUs per node (don't really be meaningful, though some HPC systems may restrict the CPU usage if we don't specify it), 320 GB memory per node, using `gpu:v100:4` gres flag (used to select GPUs per MSU ICER doc), and MSU ICER account `cmse`. In total it has used 8 V100 GPUs for model training.

It's adviced to run a job with smaller number of GPUs and timeout to test how much time is needed to finish model training. Additionally, running the above `python -m src.train` command will submit a job and wait for the job completion. Although killing it will not cancel the Slurm job, it's adviced to open a `screen` terminal and run the command there.

# Monitor PhaseNet-TF trainning

PhaseNet-TF supports two logging menthod, as specified in `configs/logger`. One is the simple csv logging, which will log all the training information (like loss per step/epoch, metrics, checkpoint) directly in the logging directory. This one is adviced only for debugging purpose.

Another one is wandb (Weights & Biases) as being configured in `configs/logger/wandb.yaml`. There is no need to override flags defined here as they are already defined. However, before logging in wandb, you have to log-in in terminal, with reference to the [document](https://docs.wandb.ai/ref/cli/wandb-login/). After succesfully logging, there is no need to log-in again.

Why do I choose wandb? It's free with a large amount of storage. It can not only show the loss/metrics curve, but can also show figures, which is important to check if PhaseNet-TF detects phases correctly or not. It can also save checkpoint after succesfully trainning, and can associate the checkpoints with a specific run of model training.