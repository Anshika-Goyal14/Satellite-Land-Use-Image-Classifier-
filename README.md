# Satellite Land Use Classifier

A convolutional neural network built **from scratch in PyTorch** that classifies
21 types of land use from satellite imagery. No pretrained weights were used and every
Conv2d layer written by hand. Trained on the
[UC Merced Land Use Dataset](http://weegee.vision.ucmerced.edu/datasets/landuse.html).

---

## Results

| Metric | Value |
|---|---|
| Test Accuracy | 85.71% |
| Val Accuracy (best) | 88.25% |
| Classes | 21 |
| Training images | 1,470 |
| No pretrained weights | ✓ |

---

## Architecture

Built with 4 convolutional blocks followed by a classifier head.
Every layer written manually — no ResNet, no transfer learning.

---

## Dataset

**UC Merced Land Use Dataset** — 2,100 aerial images across 21 land use
categories, 100 images per class, 256×256 pixels each.

| Split | Images |
|---|---|
| Train | 1,470 (70%) |
| Val | 315 (15%) |
| Test | 315 (15%) |

Splits are stratified — every class has equal representation in each split.

**Classes:** agricultural, airplane, baseballdiamond, beach, buildings,
chaparral, denseresidential, forest, freeway, golfcourse, harbor,
intersection, mediumresidential, mobilehomepark, overpass, parkinglot,
river, runway, sparseresidential, storagetanks, tenniscourt

---

## Training Setup

| Setting | Value |
|---|---|
| Optimizer | Adam (lr=1e-4) |
| Scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Loss | CrossEntropyLoss |
| Epochs | 80 |
| Batch size | 32 |
| Image size | 128×128 |

**Train augmentation:** RandomHorizontalFlip, RandomVerticalFlip,
Normalize(0.5, 0.5)

**Val/Test:** Resize + Normalize only (no augmentation)

---

## Loss Curves

![Loss Curves](outputs/loss_curve.png)

Both curves drop sharply in the first 10 epochs. From epoch 25 onwards,
train loss continues falling toward zero while val loss plateaus around 0.38.
This gap is expected — the dataset has only 100 images per class, which limits
generalisation. The model is memorising training examples in later epochs
rather than learning new patterns.

---

## Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

**Test accuracy: 85.71%** across 21 classes.

Largest off-diagonal counts in the test confusion matrix (each class has 15 test images):

| True | Predicted | Count |
|---|---|---|
| storagetanks | buildings | 3 |
| storagetanks | denseresidential | 3 |
| mediumresidential | denseresidential | 3 |

---

## Grad-CAM Visualisations

Grad-CAM shows which spatial regions of the input drove each prediction.
Implemented from scratch using PyTorch forward and backward hooks.

**Airplane** — the heatmap is strongest on the aircraft bodies rather than
the surrounding ground.

![Grad-CAM airplane](outputs/gradcam/airplane.png)

**Intersection** — activation concentrates on the road crossing.

![Grad-CAM intersection](outputs/gradcam/intersection.png)

**Parkinglot** — activation runs along the rows of parked cars.

![Grad-CAM parkinglot](outputs/gradcam/parkinglot.png)

**Forest** — the heatmap shows a single small hotspot and is otherwise blank.
For agricultural, beach, river and sparseresidential, the heatmap is entirely
blank (all zeros after the ReLU). I haven't established why, so I make no
claim about what the model has learned for these classes.

![Grad-CAM forest](outputs/gradcam/forest.png)

---

## Project Structure

```
├── dataset.py        # UCMercedDataset class, stratified splits
├── model.py          # CNN architecture (4 conv blocks)
├── train.py          # Training loop, validation, checkpointing
├── evaluate.py       # Test set evaluation, confusion matrix
├── gradcam.py        # Grad-CAM with PyTorch hooks
├── utils.py          # Loss saving and plotting
├── checkpoints/      # Saved model weights
├── outputs/
│   ├── loss_curve.png
│   ├── confusion_matrix.png
│   └── gradcam/      # 21 Grad-CAM images (one per class)
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/Anshika-Goyal14/Satellite-Land-Use-Image-Classifier-
cd Satellite-Land-Use-Image-Classifier-
pip install -r requirements.txt

# Download UC Merced dataset and place at UCMerced_LandUse/Images/

python3 train.py       
python3 evaluate.py    
python3 gradcam.py     
```

---
