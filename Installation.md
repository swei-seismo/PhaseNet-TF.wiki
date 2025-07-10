# Overview

PhaseNet-TF is a Python package managed by Poetry. It's highly adviced to learn and install [Poetry](https://python-poetry.org/) on local computers or HPCs before procedding this section. There are some advantages in using Poetry:

+ Python's package installation has always been a problem without specifying dependencies. Using simple `requirements.txt` couldn't handle diamond inheritance problem, and couldn't "write once, install anywhere". Poetry is a tool that can overcome this issue.

+ Why not conda? Conda is more like an environment managing tool, and not easy to migrate to other systems (even though it claims so) and pretty heavy. Even though it's possible to manage this package through conda, I'd prefer not to do so.

Additionally, to support GPU training and inference, it's adviced to have Nvidia GPU runtime driver installed locally or on HPC. There is no need to install CUDA, as it's already a dependency of the package.

# Installation Steps

## Install Poetry

Follow the [installation instruction](https://python-poetry.org/docs/#installation).

> If you install `Poetry` using `conda`, it's advised to install it in the base directory with
```
conda install poetry
```
Otherwise, create a new virtual environment before the installation of `PhaseNet-TF`.

It should be noticed that Poetry doesn't install Python, and will use the Python from the system environment. As "By default, Poetry will try to use the Python version used during Poetry’s installation to create the virtual environment for the current project."

PhaseNet-TF requires at least Python 3.12. Readers can set up a Conda virtual environment with Python 3.12 if needed, run:

```sh
conda create -n name_of_env python=3.12
```

## Clone PhaseNet-TF

```sh
git clone https://github.com/swei-seismo/PhaseNet-TF
cd PhaseNet-TF
```

## Install PhaseNet-TF

It's adviced to delete `poetry.lock` for the first time installation, and then run:

```sh
poetry install
```

The reason is that `poetry.lock` is infered from my local Python environment on MSU ICER, and sometimes can be outdated. So when resolving environment in your case using my system environment, it will always be pretty slow to install packages.

If you need to create an environment based on conda virtual environment and would like to install the PhaseNet-TF in the conda environment (recommended), you can set `virtualenvs.create` as false before installing, for example:
```sh
conda activate name_of_env
poetry config virtualenvs.create false
poetry install
```
The commands set the `virtualenvs.create` for the project as false permanently.

## Check if it works

Firstly, [download]() example dataset to the data directory. They are too large to be placed on GitHub. (Warning: as the files are more than 20GB, it may take a while to download the dataset).

Then run the following command:
```sh
python scripts/ai4eps_h5_to_chunks.py data/waveform.h5 data/waveform
```

After running the command, in `data/waveform`, lots of small HDF5 files with event name as filename will be created. This is useful for fast loading training dataset. Check `src/data/components/ai4eps.py` for details.

After succesfully setting up the data directory, we can run:
```sh
python -m src.train experiment=icer_dev
```

Note `icer_dev` might not work for your specific environment. You may also want to adjust `trainer.device` to select the GPUs in case some doesn't have enough GPU memory or is used by others.

If it works, congratulations! If not, refer to the error message to seek advices.