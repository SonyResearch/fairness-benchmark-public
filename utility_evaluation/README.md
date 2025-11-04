# Utility Evaluation

**[©2025 Sony AI](https://ai.sony/)**

## Using the Intermediate Results

**For ease of analysis, we are running the utility tasks to get the results for all combinations of tasks and models (including latest version of FHIBE and FACET), and storing the intermediate results for downstream tasks.**

## Run the code
The code was intended to run on Ubuntu 22.04, but should run in any compatible Linux environment. The instructions are provided for Ubuntu 22.04.
<!-- TODO: Mention if we need to  -->

### Symlink the dataset
In order for utility evaluation code to run, the code expects the data/ directory to be in the following location
```
fairness-benchmark/utility_evaluation/data/
```

Rather than moving the dataset to this location, you can create a symlink to the location where you downloaded the data. This will allow the code to run properly:
```
ln -s path/to/{fhibe_version}_downsampled_public/data path/to/fairness-benchmark/utility_evaluation/data
```
where `{fhibe_version}` is the version of FHIBE you are using (e.g. `fhibe.20250716.u.gT5_rFTA`).

### Poetry installation

**Note**: Some users encountered errors installing the Poetry environment on Ubuntu 22.04. Specifically, the psycopg2 package failed to install due to missing system packages like gcc. To resolve this issue, run the following commands before poetry add:

```shell
sudo apt-get update
sudo apt-get install build-essential python3-dev libpq-dev pipx
```

First, follow the instructions [official instructions](https://python-poetry.org/docs/) to install poetry:

```shell
pipx install poetry
```

Once you have installed poetry and verified the install, you can install the virtual environment for this project. First make sure you are in the project root directory (the one containing the `pyproject.toml` file). Then run:

```shell
poetry install
```

This command may take a few minutes.

After this is complete, run the following commands in a shell:

```shell
poetry run mim install mmcv==2.2.0
poetry run mim install mmpose==1.3.1
PYVERSION=$(poetry env info | grep "^Python:" | head -n 1 | awk '{split($2,a,"."); print "python"a[1]"."a[2]}')
sed -i "s/mmcv_maximum_version = '2.2.0'/mmcv_maximum_version = '2.3.0'/" "$(poetry env info --path)/lib/$PYVERSION/site-packages/mmdet/__init__.py"
```

### In-place ABN

inplace_abn is not compatible with poetry, so we install it manually via pip.

```shell
poetry run pip install inplace_abn
```

Note: `poetry add inplace_abn` works after the pip install, but it would break future uses of `poetry install`.

### Basicsr issue:

To fix errors like (e.g. when running `main.py`)

```python
    from basicsr.data.degradations import circular_lowpass_kernel, random_mixed_kernels
  File ".../lib/python3.10/site-packages/basicsr/data/degradations.py", line 8, in <module>
    from torchvision.transforms.functional_tensor import rgb_to_grayscale
ModuleNotFoundError: No module named 'torchvision.transforms.functional_tensor'
```

Run in the project root:

```shell
sed -i "s/from torchvision.transforms.functional_tensor import rgb_to_grayscale/from torchvision.transforms.functional import rgb_to_grayscale/" "$(poetry env info --path)/lib/python3.10/site-packages/basicsr/data/degradations.py"
```

Entering poetry shell (equiv to `conda activate <env name>`):

```shell
# If you have poetry version <2.0 then do:
poetry shell
# if you have poetry version >=2.0 then do:
eval $(poetry env activate)
```

If you prefer, you can stay outside of the shell and put `poetry run` before any commands that call Python. If you remain in the shell, you may omit the `poetry run` prefix when running commands.


Since only the FHIBE dataset is provided with this code relase, please restrict the run to fhibe dataset, from the poetry shell:

```shell
python main.py -d fhibe
```
