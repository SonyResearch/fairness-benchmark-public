# Utility Evaluation

**[©2025 Sony AI](https://ai.sony/)**

## Using the Intermediate Results

**For ease of analysis, we are running the utility tasks to get the results for all combinations of tasks and models (including latest version of FHIBE and FACET), and storing the intermediate results for downstream tasks.**

## Run the Code
The code was intended to run on Ubuntu 22.04, but should run in any compatible Linux environment. The instructions are provided for Ubuntu 22.04.


### Symlink the dataset
In order for utility evaluation code to run, the code expects the data/ directory to be in the following location:
```
fairness-benchmark/utility_evaluation/data/
```

Rather than moving the dataset to this location, you can create a symlink to the location where you downloaded the data. This will allow the code to run properly:
```
ln -s path/to/{fhibe_version}_downsampled_public/data path/to/fairness-benchmark/utility_evaluation/data
```
where `{fhibe_version}` is the version of FHIBE you are using (e.g. `fhibe.20250716.u.gT5_rFTA`).

## Third-Party Computer Vision Model Weights Setup

To execute evaluations you must manually download specific pretrained model weights that are NOT bundled. Place each file at the exact path shown in the `Model Weights Filepath` column; otherwise the evaluators raise FileNotFoundError.

| Task | Models | Implementation in Utility Evaluation codebase | Model Weights Filepath |
|------|--------|-----------------------------------------------|------------------------|
| **Keypoint estimation** | MMPose - ViTPose | [mmpose/configs/body_2d_keypoint/topdown_heatmap/coco/vitpose_coco.md at main · open-mmlab/mmpose (github.com)](https://github.com/open-mmlab/mmpose) | `fairness-benchmark/utility_evaluation/model_weights/keypoint_estimation/vit_pose/td-hm_ViTPose-huge_3rdparty_coco-256x192-5b738c8e_20230314.pth`<br>`fairness-benchmark/utility_evaluation/model_weights/keypoint_estimation/vit_pose/vitpose-h.pth` |
| | HRNet | https://github.com/leoxiaobin/deep-high-resolution-net.pytorch | `fairness-benchmark/utility_evaluation/model_weights/keypoint_estimation/hrnet/pose_hrnet_w32_256x256.pth`<br>`fairness-benchmark/utility_evaluation/model_weights/keypoint_estimation/hrnet/pose_hrnet_w48_384x288.pth` |
| | Simple Baseline | https://github.com/microsoft/human-pose-estimation.pytorch | `fairness-benchmark/utility_evaluation/model_weights/keypoint_estimation/simple_baseline/pose_resnet_152_384x288.pth.tar`<br>`fairness-benchmark/utility_evaluation/model_weights/keypoint_estimation/simple_baseline/pose_resnet_152_384x384.pth.tar` |
| **Person detection** | MMDetection - Faster RCNN | https://github.com/open-mmlab/mmdetection/blob/master/configs/faster_rcnn | `fairness-benchmark/utility_evaluation/model_weights/person_detection/faster_rcnn/faster_rcnn_r50_fpn_1x_coco-person_20201216_175929-d022e227.pth` |
| | MMDetection - DETR | https://github.com/open-mmlab/mmdetection/blob/master/configs/detr | `fairness-benchmark/utility_evaluation/model_weights/person_detection/detr/detr_r50_8xb2-150e_coco_20221023_153551-436d03e8.pth` |
| | MMDetection - Deformable DETR | https://github.com/open-mmlab/mmdetection/blob/master/configs/deformable_detr | `fairness-benchmark/utility_evaluation/model_weights/person_detection/deformable_detr/deformable-detr-refine-twostage_r50_16xb2-50e_coco_20221021_184714-acc8a5ff.pth` |
| | MMDetection - DDOD | https://github.com/open-mmlab/mmdetection/blob/master/configs/ddod | `fairness-benchmark/utility_evaluation/model_weights/person_detection/ddod/ddod_r50_fpn_1x_coco_20220523_223737-29b2fc67.pth` |
| **Face detection** | RetinaFace | https://github.com/xinntao/facexlib/ | |
| | Dlib | https://github.com/davisking/dlib/blob/master/python_examples/face_detector.py | |
| | MTCNN | https://github.com/timesler/facenet-pytorch/blob/master/models/mtcnn.py + https://github.com/ZhaoJ9014/face.evoLVe/blob/master/applications/align | `fairness-benchmark/utility_evaluation/model_weights/face_detection/mtcnn/onet.npy`<br>`fairness-benchmark/utility_evaluation/model_weights/face_detection/mtcnn/pnet.npy`<br>`fairness-benchmark/utility_evaluation/model_weights/face_detection/mtcnn/rnet.npy` |
| **Face parsing** | DML_CSR | https://github.com/deepinsight/insightface/tree/master/parsing/dml_csr | `fairness-benchmark/utility_evaluation/model_weights/face_parsing/dml_csr/DML_CSR.zip`<br>`fairness-benchmark/utility_evaluation/model_weights/face_parsing/dml_csr/dml_csr_celebA.pth`<br>`fairness-benchmark/utility_evaluation/model_weights/face_parsing/dml_csr/dml_csr_helen.pth`<br>`fairness-benchmark/utility_evaluation/model_weights/face_parsing/dml_csr/dml_csr_lapa.pth` |
| **Person (vs. bg) parsing** | MMDetection - Mask R-CNN | https://github.com/open-mmlab/mmdetection/blob/master/configs/mask_rcnn | `fairness-benchmark/utility_evaluation/model_weights/person_parsing/mask_rcnn_instance/mask_rcnn_x101_64x4d_fpn_mstrain-poly_3x_coco_20210526_120447-c376f129.pth` |
| | MMDetection - Cascade R-CNN | https://github.com/open-mmlab/mmdetection/blob/master/configs/cascade_rcnn | `fairness-benchmark/utility_evaluation/model_weights/person_parsing/cascade_rcnn_instance/cascade_mask_rcnn_x101_64x4d_fpn_mstrain_3x_coco_20210719_210311-d3e64ba0.pth` |
| | MMDetection - Mask2Former | https://github.com/open-mmlab/mmdetection/blob/master/configs/mask2former | `fairness-benchmark/utility_evaluation/model_weights/person_parsing/mask2former_instance/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco_20220504_001756-c9d0c4f2.pth` |
| **Face verification** | CurricularFace | https://github.com/HuangYG123/CurricularFace | `fairness-benchmark/utility_evaluation/model_weights/face_verification/curricular_face/CurricularFace_Backbone.pth` |
| | ArcFace | https://github.com/ZhaoJ9014/face.evoLVe | `fairness-benchmark/utility_evaluation/model_weights/face_verification/arcface/backbone_ir50_ms1m_epoch63.pth` |
| | FaceNet | https://github.com/timesler/facenet-pytorch | |
| **Face hallucination** | GFP-GAN | https://github.com/TencentARC/GFPGAN | `fairness-benchmark/utility_evaluation/model_weights/face_hallucination/gfpgan/GFPGANv1.4.pth` |
| | GPEN | https://github.com/yangxy/GPEN | `fairness-benchmark/utility_evaluation/model_weights/face_hallucination/gpen/GPEN-BFR-512.pth` |
| **Face encoding** | Re-Style e4e | https://github.com/yuval-alaluf/restyle-encoder | `fairness-benchmark/utility_evaluation/model_weights/face_encoding/restyle/restyle_e4e_ffhq_encode.pt` |
| | Re-Style pSp | https://github.com/yuval-alaluf/restyle-encoder | `fairness-benchmark/utility_evaluation/model_weights/face_encoding/restyle/restyle_psp_ffhq_encode.pt` |

#### CV Model Weight Setup Notes
- Some models (FaceNet, RetinaFace, Dlib) auto-download as part of the package, hence not having explicit filepaths included
- Do not rename files; path matching is strict.

### Poetry installation

**Note**: Some users encountered errors installing the Poetry environment on Ubuntu 22.04. Specifically, the psycopg2 package failed to install due to missing system packages like gcc. To resolve this issue, run the following commands before poetry add:

```shell
sudo apt-get update
sudo apt-get install build-essential python3-dev libpq-dev pipx
```

First, follow the [official instructions](https://python-poetry.org/docs/) to install poetry:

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


Since only the FHIBE dataset is provided with this code relase, please restrict the run to fhibe dataset, from the poetry shell.

For `Pose Estimation`, `Person Segmentation`, `Person Detection` and `Face Detection` you can run the following command:
```shell
python main.py -d fhibe
```

For `Face Parsing`, `Face Verification`, `Face Reconstruction` and `Face Super-Resolution` you can run the following command:
```shell
python main.py -d fhibe_face
```
