# Utility Evaluation

**[Sony AI Inc.](https://ai.sony)**

## Branches for internal development

In the [**main**](https://github.com/SonyResearch/project_ethics_ehcid_utility_evaluation) branch, we maintain only stable and runnable code.
<br>For the latest development code, please check the [**dev**](https://github.com/SonyResearch/project_ethics_ehcid_utility_evaluation/tree/dev) branch.

**To work on new features or bugs, please create a new branch based on `dev`, labeled as \*feat/\*\** or *bugfix/\*\*\*. After completing your task, initiate a Pull Request to merge your branch into `dev` and delete it afterward.**

It's recommended to have one branch and a small Pull Request for each task: create a new branch from dev, develop, merge it back to dev, and then delete the branch. Avoid working on one branch continuously, as squashing commits for dev branch maintenance can complicate later PRs if you continue on an old branch.

\*Plese run `pre-commit run --all-files` before git commits.

## Using the Intermediate Results

**For ease of analysis, we are running the utility tasks to get the results for all combinations of tasks and models (including latest version of FHIBE and FACET), and storing the intermediate results for downstream tasks.**

**TL;DR:**

- All the results are stored in the S3 bucket:
  - Aggregated csv file is stored at <mark>s3://sai-ethics-ehcid/utility_evaluation/aggregated_results/</mark>
  - Intermediate results are stored at <mark>s3://sai-ethics-ehcid/utility_evaluation/results/</mark>. <br>Run `python scripts/show_s3_fhibe_results.py` to show FHIBE results on S3.
    <br>Run `python scripts/download_results.py` to download the latest results
    <br>Run `python scripts/show_local_results.py --verbose` or `python scripts/show_local_results.py --verbose -t <task_name>` to show your downloaded results.

<small>You can check the progress of uploaded results and see what results are available in the progress document: [Progress doc](https://docs.google.com/spreadsheets/d/1Lo90tGwX5C3lrqs4hAkwDq1bxdoU-dbc_PTeLL2Pd9E/edit?usp=sharing9)
<br>For more information on how we implement the results upload process, refer to this [GitHub issue](https://github.com/SonyResearch/project_ethics_ehcid_utility_evaluation/issues/91).</small>

## Run the code

### Installation

The code was developed using `python=3.10`, `pytorch=2.2.0`
and `torchvision=0.17` with CUDA 12 support.

#### Poetry installation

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
# check location of the file: https://github.com/SonyResearch/project_ethics_ehcid_utility_evaluation/pull/179/files#r1654664190
sed -i "s/mmcv_maximum_version = '2.2.0'/mmcv_maximum_version = '2.3.0'/" "$(poetry env info --path)/lib/python3.10/site-packages/mmdet/__init__.py"
```

### In-place ABN

inplace_abn is not compatible with poetry, so we install it manually via pip.

```
poetry shell
pip install inplace_abn
```

Note: `poetry add inplace_abn` works after the pip install, but it would break future uses of `poetry install`.

### Basicsr issue:

To fix errors like (e.g. when running `main.py`)

```
    from basicsr.data.degradations import circular_lowpass_kernel, random_mixed_kernels
  File "~/.cache/pypoetry/virtualenvs/project-ethics-ehcid-utility-evaluation-uuhgrLZZ-py3.10/lib/python3.10/site-packages/basicsr/data/degradations.py", line 8, in <module>
    from torchvision.transforms.functional_tensor import rgb_to_grayscale
ModuleNotFoundError: No module named 'torchvision.transforms.functional_tensor'
```

Run in the project root:

```shell
sed -i "s/from torchvision.transforms.functional_tensor import rgb_to_grayscale/from torchvision.transforms.functional import rgb_to_grayscale/" "$(poetry env info --path)/lib/python3.10/site-packages/basicsr/data/degradations.py"
```

Entering poetry shell (equiv to `conda activate <env name>`):

```
poetry shell
```

To exit the shell, run:

```shell
exit
```

Once you have exited the shell, you must put `poetry run` before any commands that call Python. If you remain in the shell, you may omit the `poetry run` prefix when running commands.

### Download Datasets & Model weights

Download each dataset (archive files will be extracted automatically):

```shell
poetry run python download.py --bdd100k --sai_aws
poetry run python download.py --casual_conversations_v1 --sai_aws
poetry run python download.py --celeba_hq --sai_aws
poetry run python download.py --celeba_hq_mask --sai_aws
poetry run python download.py --chicago_face_database --sai_aws
poetry run python download.py --coco --sai_aws
poetry run python download.py --coco_wholebody --sai_aws
poetry run python download.py --facet --sai_aws
poetry run python download.py --fairface --sai_aws --cmd_auth
poetry run python download.py --imdb_wiki --sai_aws
poetry run python download.py --lfw_attributes --sai_aws
poetry run python download.py --open_images_miap --sai_aws
poetry run python download.py --utkface --sai_aws --cmd_auth
poetry run python download.py --widerface --sai_aws

# FHIBE 2k
poetry run python download.py --fhibe
poetry run python download.py --fhibe_face
```

Download model weights:

```shell
poetry run python download.py --model_weights --sai_aws
```

### Run and get results for all tasks

Use the following command to run the evaluations:

```shell
# run everything from scratch
poetry run python main.py
# load existing results and run if not existing:
poetry run python main.py --reuse-detections --reuse-results
# run a certain task (if not specified, the script will run all tasks)
poetry run python main.py --reuse-results --reuse-detections -t person_detection

# On shared instance / H100 (non-fhibe)
# Data is stored under `/data`
# Create a symlink in project root:
ln -s /data .
```

If testing only, there's a "mini" version for each dataset:

```shell
python main.py --mini <other flags>
```

<!--
-->
