# Model checkpoint

After training, the model checkpoint will appear at the wandb artifact. Download this file and save to the model directory with name `model.ckpt`. This model name can be specificed in `ckpt_path` as in `configs/experiment/production_inference.yaml`.

# Prepare data

## Prepare TSINDEX database

PhaseNet-TF expects the waveform data indexed by [TSINDEX](https://docs.obspy.org/packages/autogen/obspy.clients.filesystem.tsindex.html). TSINDEX is a lightweight database used to index mseed files. Consider different people might have different ways to store seismic data, if we rely on those sac/mseed files with customized headers or other external configuration files, it's easy to make mistakes and difficult to reproduce results. TSINDEX can help build a seismic database given a directory full of mseed files, no matter how they are obtained, processed, or cutted. You can store them as 1-day, 10-day, or any timeframe you like. Data also doesn't need to evenly cutted.

To prepare the model inference data (for example, a year long of Tonga seismic dataset), after downloading and do preprocessing, you can prepare the TSINDEX database using [Obspy's wrapper](https://docs.obspy.org/packages/autogen/obspy.clients.filesystem.tsindex.html). You may also check the sample notebook in `notebook/development/generate_continuous_test_tsindex_file.ipynb` for details.

## Prepare inference configuration file

After we have established the TSINDEX database, we need to consider which stations and at what time range to perform the model inference. As the TSINDEX database might be large, and we may not prefer to run inference for the entire dataset, we need a configuration file to do selection.

A sample configuration file is in CSV format, and looks like:
```csv
network,station,start_time,end_time
II,MSVF,2009-11-01T00:00:00.000000Z,2011-01-01T00:00:00.000000Z
YL,A01,2009-11-01T00:00:00.000000Z,2011-01-01T00:00:00.000000Z
YL,A02W,2009-11-01T00:00:00.000000Z,2011-01-01T00:00:00.000000Z
YL,A03,2009-11-01T00:00:00.000000Z,2011-01-01T00:00:00.000000Z
```

## Update Hydra configuration file

As shown in `configs/experiment/production_inference.yaml`:

```yaml
# @package _global_

# dev config for inference, all files are stored in local directory
defaults:
  - override /trainer: single_gpu.yaml
  - override /logger: csv.yaml
  - override /hydra: inference_1n4g_v100.yaml

data:
  inference_requirement_path: /mnt/home/xiziyi/Packages_Research/PhaseNet-TF/batch_inference/all_months.csv
  inference_output_dir: /mnt/scratch/xiziyi/inference/all_months_semis_v1
  tsindex_database_path: /mnt/home/xiziyi/Packages_Research/PhaseNet-TF/batch_inference/dataset_continious/tongaml_continious_response_removed.sqlite

callbacks:
  batch_inference_writer:
    output_dir: /mnt/scratch/xiziyi/inference/all_months_semis_v1
    save_prediction_stream: False
    save_waveform_stream: False
    save_phase_arrivals: True
  batch_inference_step:
    extract_phase_sensitivity: [0.5, 0.5]

trainer:
  devices: [0, 1, 2, 3]
  max_epochs: 1

ckpt_path: /mnt/home/xiziyi/Packages_Research/PhaseNet-TF/models/model.ckpt
```

+ `inference_requirement_path` need to be set as the inference configuration file (csv file)
+ `tsindex_database_path` needs to be set as the sqlite file in the obtained TSINDEX database directory
+ `inference_output_dir` and `batch_inference_writer.output_dir` is the inference result output directory
+ `save_prediction_stream` sets if we want to store the phase detection probability curve into sac files.
+ `save_waveform_stream` sets if we want to store input waveform data as sac files.
+ `save_phase_arrivals` should always be set to true, otherwise the inference result will not be saved in csv files.

`save_prediction_stream` and `save_waveform_stream` should only be set as true when you want to debug or save data for plotting purpose. These files can be large when dealing with years long of seismic data.

## Optional settings

Set these in the experiment config only if you need to change the defaults:

```yaml
data:
  stream_preprocess: true  # preprocess raw waveforms; default false expects preprocessed 40 Hz data
  num_workers: 4           # data loading processes

checkpoint_path: /path/to/dir  # resume by skipping recorded windows; default null
```

When resuming, keep the same output directory. An interrupted run may duplicate some picks.

# Perform model inference

Similar to the model training, you can simply run command like:

```sh
python -m src.predict experiment=inference_dev
```
to debug. And:

```sh
python -m src.predict --multirun hydra/launcher=submitit_slurm experiment=production_inference
```
to do inference using Slurm.