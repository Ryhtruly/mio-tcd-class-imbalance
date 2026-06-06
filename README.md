# Handling Class Imbalance in Traffic Image Classification

Computer vision project studying class imbalance handling on a four-class subset of the MIO-TCD traffic image dataset.

## Scope

The project focuses on image classification, not object detection or segmentation. The evaluated subset contains:

- Bus
- Pedestrian
- Truck
- Work van

## Methods

- Preprocessed images to 224x224.
- Split data into train, validation, and test sets.
- Balanced the training set to 8,000 samples per class using undersampling and image augmentation.
- Compared four model backbones under the same training pipeline:
  - ResNet-18
  - DenseNet-121
  - MobileNetV3
  - Vision Transformer

## Evaluation

Metrics used in the notebooks include accuracy, precision, recall, F1, AUC, MCC, G-Mean, confusion matrix, and SHAP visual explanations.

Best recorded test F1 in the provided experiments: 0.9933.

## Repository Structure

```text
data/
  .gitkeep
notebooks/
  ResNet18.ipynb
  DenseNet121.ipynb
  MobileNetV3.ipynb
  ViT.ipynb
src/
  dataset.py
  model.py
  train.py
  inference.py
reports/
  report.pdf
weights/
  .gitkeep
.gitignore
requirements.txt
README.md
```

## Dataset

The dataset is not included in this repository. Download MIO-TCD from the official source and place the prepared four-class split under:

```text
data/mio_tcd_split/
  train/
  val/
  test/
```

Each split should contain:

```text
bus/
pedestrian/
truck/
work_van/
```

## Checkpoints

Model checkpoints are ignored by Git. Put trained checkpoints under:

```text
weights/
```

If a checkpoint is needed for reproduction, publish it through GitHub Releases, Git LFS, or a cloud storage link.

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Train a backbone:

```bash
python src/train.py --data-dir data/mio_tcd_split --backbone resnet18 --output-dir weights
```

Run inference on one image:

```bash
python src/inference.py --checkpoint weights/best_resnet18.pt --backbone resnet18 --image path/to/image.jpg
```
