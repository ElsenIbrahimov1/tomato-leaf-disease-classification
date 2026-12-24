# Tomato Leaf Disease Classification Using ResNet18 and VGG16

**Elshan Ibrahimov, Yusif Hasanov, Banu Alili**
Artificial Intelligence Course Project

## Abstract

This project studies the classification of tomato leaf diseases from images using deep convolutional neural networks. Two architectures, ResNet18 and VGG16, are each trained from ImageNet weights and from random initialization, with either Adam or SGD as the optimizer, which gives eight experiments. All layers are trained in every experiment. Models are compared on a held-out test set by overall and per-class accuracy. Pretrained models reach 98% accuracy or higher, while models trained from scratch range from 92.7% to 98.1%. Among the models trained from scratch, SGD with momentum is clearly better than Adam for both architectures.

## Contents

1. [Introduction](#1-introduction)
2. [Dataset](#2-dataset)
3. [Preprocessing and augmentation](#3-preprocessing-and-augmentation)
4. [Model architectures](#4-model-architectures)
5. [Training method](#5-training-method)
6. [Evaluation method](#6-evaluation-method)
7. [Results](#7-results)
8. [Discussion](#8-discussion)
9. [Limitations](#9-limitations)
10. [Conclusion](#10-conclusion)
11. [Reproducing the experiments](#11-reproducing-the-experiments)
12. [References](#12-references)

## 1. Introduction

Tomato leaf diseases reduce crop yield in many regions. Diagnosing them early helps growers treat the right problem in time, but visual inspection is slow and needs expertise. Convolutional neural networks (CNNs) learn visual patterns such as spots, mold and discoloration directly from images, which makes them a natural fit for this task.

The project asks three questions:

1. **Transfer learning:** how much does starting from ImageNet weights help compared with training from scratch?
2. **Optimizer:** how do Adam and SGD with momentum compare under the same training schedule?
3. **Architecture:** how does the lightweight ResNet18 compare with the much larger VGG16?

```mermaid
flowchart LR
    A[Leaf images] --> B[70/15/15 split]
    B --> C[Resize and augment]
    C --> D[Train ResNet18 or VGG16]
    D --> E[Keep best validation F1]
    E --> F[Evaluate on test set]
```

## 2. Dataset

The Tomato Leaf Disease dataset has ten classes, nine diseases and one healthy class:

| | |
|---|---|
| Bacterial Spot | Mosaic Virus |
| Early Blight | Septoria Leaf Spot |
| Healthy | Spider Mites |
| Late Blight | Target Spot |
| Leaf Mold | Yellow Leaf Curl Virus |

The images are divided separately within each class, so every class appears in all three sets:

| Set | Share | Purpose |
|---|---|---|
| Training | 70% | Updating the model weights |
| Validation | 15% | Monitoring training and choosing the best epoch |
| Test | 15% | Final evaluation only |

The images are not stored in this repository. See [section 11](#11-reproducing-the-experiments) for the expected folder layout.

## 3. Preprocessing and augmentation

Every image is resized to 224x224 pixels and converted to a tensor, which scales pixel values to the range [0, 1]. ImageNet mean and standard deviation normalization is not applied.

Augmentation is used on the training set only, to reduce overfitting:

| Transformation | Setting | Reason |
|---|---|---|
| Horizontal flip | probability 0.5 | Leaves have no fixed left or right |
| Vertical flip | probability 0.5 | Leaves can be photographed from any side |
| Rotation | up to 20 degrees | Camera angle varies |
| Color jitter | brightness 0.2, contrast 0.2 | Lighting varies |

Validation and test images receive only the resize and tensor conversion, so their results are repeatable.

## 4. Model architectures

| | ResNet18 | VGG16 |
|---|---|---|
| Weighted layers | 18 | 16 (13 convolutional, 3 fully connected) |
| Main idea | Residual (skip) connections | Stacked 3x3 convolutions with max pooling |
| Parameters with 10 classes | about 11.2 million | about 134.3 million |
| Features before the classifier | 512 | 4096 |

**ResNet18** adds the input of each block to its output. These skip connections let gradients flow more easily through the network and make it easier to optimize.

**VGG16** has a simple, uniform design. Most of its parameters are in the fully connected layers, which makes it far larger and slower to train than ResNet18.

In both networks the original 1000-class ImageNet output layer is replaced by a new linear layer with one output per tomato class. Each architecture is trained in two ways:

- **Pretrained:** starts from ImageNet weights.
- **Scratch:** starts from random weights.

No layers are frozen in either case, so the pretrained models are fully fine-tuned.

## 5. Training method

The models are trained with cross-entropy loss. For an image with true class $y$ and model outputs $z$ over $C$ classes:

$$L = -\log \frac{e^{z_y}}{\sum_{j=1}^{C} e^{z_j}}$$

| Setting | Value |
|---|---|
| Epochs | 15 |
| Batch size | 16 |
| Adam | learning rate 0.0001 |
| SGD | learning rate 0.001, momentum 0.9 |
| Learning rate schedule | none |
| Device | CUDA GPU if available, otherwise CPU |

The eight experiments cover every combination of architecture, initialization and optimizer:

| Code | Architecture | Initialization | Optimizer |
|---|---|---|---|
| R18-P-A | ResNet18 | Pretrained | Adam |
| R18-P-S | ResNet18 | Pretrained | SGD |
| R18-S-A | ResNet18 | Scratch | Adam |
| R18-S-S | ResNet18 | Scratch | SGD |
| V16-P-A | VGG16 | Pretrained | Adam |
| V16-P-S | VGG16 | Pretrained | SGD |
| V16-S-A | VGG16 | Scratch | Adam |
| V16-S-S | VGG16 | Scratch | SGD |

After each epoch, training loss, validation loss and validation F1 are written to TensorBoard. These curves show when a model has converged and whether it is overfitting, which appears as falling training loss with rising validation loss. The training script saves the weights from the epoch with the best validation F1.

On an NVIDIA GPU, the four ResNet18 experiments took about 30 minutes in total and the four VGG16 experiments about 2 hours. On a CPU, a single experiment took many hours.

## 6. Evaluation method

`test.py` reports the following on the test set:

- **Overall accuracy:** the share of all test images classified correctly.
- **Per-class accuracy:** the share of images of one class classified correctly. This is the same as recall for that class.
- **Weighted F1:** the F1-score of each class, averaged with weights $n_c / N$, where $n_c$ is the number of test images in class $c$ and $N$ is the total:

$$F1_{weighted} = \sum_{c=1}^{C} \frac{n_c}{N} \cdot \frac{2 P_c R_c}{P_c + R_c}$$

- **Confusion matrix:** which classes are mistaken for each other.

## 7. Results

The results below come from the original project runs.

### 7.1 Overall accuracy

| Experiment | Reported accuracy | Recalculated from per-class results |
|---|---|---|
| ResNet18 Pretrained + Adam | 0.9888 | 0.9888 |
| ResNet18 Pretrained + SGD | 0.9892 | 0.9916 |
| ResNet18 Scratch + Adam | 0.9345 | 0.9345 |
| ResNet18 Scratch + SGD | 0.9807 | 0.9807 |
| VGG16 Pretrained + Adam | 0.9948 | 0.9831 |
| VGG16 Pretrained + SGD | 0.9953 | 0.9914 |
| VGG16 Scratch + Adam | 0.9270 | 0.9270 |
| VGG16 Scratch + SGD | 0.9667 | 0.9667 |

The last column is the average of the per-class accuracies in section 7.2, weighted by class size. Class sizes were inferred from the rounded per-class values, which point to a test set of about 6,270 images. Five experiments agree exactly. Three pretrained experiments do not, and they need to be evaluated again to settle the correct value. The discussion below relies only on findings that hold for both columns.

### 7.2 Per-class accuracy: ResNet18

| Class | R18-P-A | R18-P-S | R18-S-A | R18-S-S |
|---|---|---|---|---|
| Bacterial Spot | 0.9862 | 0.9832 | 0.9740 | 0.9832 |
| Early Blight | 0.9675 | 0.9771 | 0.7285 | 0.9618 |
| Healthy | 0.9967 | 0.9967 | 0.9787 | 0.9934 |
| Late Blight | 0.9954 | 0.9861 | 0.9014 | 0.9646 |
| Leaf Mold | 0.9784 | 0.9902 | 0.8644 | 0.9745 |
| Mosaic Virus | 0.9900 | 0.9925 | 0.8722 | 0.9850 |
| Septoria Leaf Spot | 0.9789 | 0.9854 | 0.9854 | 0.9756 |
| Spider Mites | 0.9965 | 1.0000 | 0.9568 | 0.9983 |
| Target Spot | 0.9928 | 1.0000 | 0.9874 | 0.9639 |
| Yellow Leaf Curl Virus | 0.9958 | 0.9983 | 0.9882 | 0.9932 |

### 7.3 Per-class accuracy: VGG16

| Class | V16-P-A | V16-P-S | V16-S-A | V16-S-S |
|---|---|---|---|---|
| Bacterial Spot | 0.9847 | 0.9908 | 0.9052 | 0.9801 |
| Early Blight | 0.9771 | 0.9828 | 0.9273 | 0.9541 |
| Healthy | 0.9951 | 0.9984 | 0.9885 | 0.9934 |
| Late Blight | 0.9476 | 0.9861 | 0.8475 | 0.9368 |
| Leaf Mold | 0.9843 | 0.9882 | 0.9489 | 0.9666 |
| Mosaic Virus | 0.9774 | 0.9925 | 0.9850 | 0.9724 |
| Septoria Leaf Spot | 0.9805 | 0.9772 | 0.9545 | 0.9382 |
| Spider Mites | 0.9896 | 0.9965 | 0.9810 | 0.9706 |
| Target Spot | 0.9838 | 1.0000 | 0.6769 | 0.9242 |
| Yellow Leaf Curl Virus | 0.9975 | 0.9966 | 0.9983 | 0.9983 |

### 7.4 Best experiment for each class

| Class | Best experiment | Accuracy |
|---|---|---|
| Bacterial Spot | V16-P-S | 0.9908 |
| Early Blight | V16-P-S | 0.9828 |
| Healthy | V16-P-S | 0.9984 |
| Late Blight | R18-P-A | 0.9954 |
| Leaf Mold | R18-P-S | 0.9902 |
| Mosaic Virus | R18-P-S, V16-P-S | 0.9925 |
| Septoria Leaf Spot | R18-P-S, R18-S-A | 0.9854 |
| Spider Mites | R18-P-S | 1.0000 |
| Target Spot | R18-P-S, V16-P-S | 1.0000 |
| Yellow Leaf Curl Virus | R18-P-S, V16-S-A, V16-S-S | 0.9983 |

## 8. Discussion

### 8.1 Effect of transfer learning

Every pretrained model beats the scratch model with the same architecture and optimizer. The gap is largest with Adam, at more than 5 percentage points for both architectures. With SGD it is smaller, at roughly 1 point for ResNet18 and 2 to 3 points for VGG16. ImageNet features such as edges, textures and color patterns appear to carry over well to leaf images.

### 8.2 Effect of the optimizer

For models trained from scratch, SGD with momentum is clearly better:

| Architecture | Adam | SGD | Difference |
|---|---|---|---|
| ResNet18 Scratch | 0.9345 | 0.9807 | +4.62 points |
| VGG16 Scratch | 0.9270 | 0.9667 | +3.97 points |

For pretrained models, SGD is also ahead of Adam, but by less than 1 point. Only one learning rate was tested for each optimizer, so this shows which setup worked better here, not that SGD is better in general.

### 8.3 ResNet18 compared with VGG16

From scratch, ResNet18 is more accurate than VGG16 with both optimizers. For pretrained models the order depends on which overall figures are used, so no winner is declared. ResNet18 has about twelve times fewer parameters and trained in about a quarter of the time, which makes it the more practical choice.

### 8.4 Difficult classes

The weakest results all come from models trained from scratch with Adam:

- **Target Spot** with VGG16: 0.6769
- **Early Blight** with ResNet18: 0.7285
- **Late Blight** with VGG16: 0.8475

Overall accuracy hides these failures. VGG16 Scratch + Adam reaches 92.7% overall but misses almost a third of the Target Spot images. With pretrained weights, the lowest accuracy for any class is 0.9476. Early Blight is the hardest class overall, as its best result, 0.9828, is the lowest best result of any class.

## 9. Limitations

- **Single runs:** each experiment was run once, so small differences, especially between pretrained models, may be due to chance.
- **Open discrepancy:** three overall accuracies do not match their per-class results, as described in section 7.1.
- **Few settings tested:** learning rates, batch size and number of epochs were not tuned.
- **No input normalization:** the ImageNet weights were trained on normalized images, so adding normalization may help the pretrained models.
- **One data source:** training and test images come from the same dataset. Accuracy on photos taken in real fields may be lower.

## 10. Conclusion

Both ResNet18 and VGG16 can classify tomato leaf diseases with high accuracy. Transfer learning improved every configuration and removed the severe failures on individual classes that appeared when training from scratch. SGD with momentum outperformed Adam at the learning rates tested, most clearly without pretrained weights. ResNet18 offers accuracy in the same range as VGG16 at a much lower training cost.

Useful next steps are repeating each experiment with several random seeds, adding ImageNet normalization, and testing on images taken in the field.

## 11. Reproducing the experiments

### Repository structure

```
├── datasets/
│   └── dataset_retrieval.py   Dataset class
├── models/
│   └── example_model.py       ResNet18 and VGG16 with a new output layer
├── split_dataset.py           70/15/15 split
├── train.py                   Training and validation
├── test.py                    Test-set evaluation
├── graph.py                   Plots from TensorBoard logs
├── utils.py                   Weighted F1 metric
└── requirements.txt
```

### Setup

```
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch from https://pytorch.org. Check that it works with:

```
python -c "import torch; print(torch.cuda.is_available())"
```

### Prepare the data

Download the dataset so that there is one folder of images per class, then run:

```
python split_dataset.py path/to/images
```

This creates:

```
datasets/tomato/train/<class>/
datasets/tomato/val/<class>/
datasets/tomato/test/<class>/
```

### Run the eight experiments

```
python train.py --backbone resnet18 --pretrained    --optimizer adam
python train.py --backbone resnet18 --pretrained    --optimizer sgd
python train.py --backbone resnet18 --no-pretrained --optimizer adam
python train.py --backbone resnet18 --no-pretrained --optimizer sgd
python train.py --backbone vgg16    --pretrained    --optimizer adam
python train.py --backbone vgg16    --pretrained    --optimizer sgd
python train.py --backbone vgg16    --no-pretrained --optimizer adam
python train.py --backbone vgg16    --no-pretrained --optimizer sgd
```

Use `--epochs`, `--batch-size` and `--workers` to change the defaults. Each model is saved as `checkpoints/<backbone>_<pretrained|scratch>_<optimizer>.pth`.

### Monitor, evaluate and plot

```
tensorboard --logdir runs
python test.py --checkpoint checkpoints/vgg16_pretrained_sgd.pth --backbone vgg16
python graph.py runs/<run name> VGG16_Pretrained_SGD
```

New runs will not match section 7 exactly, because the data split, weight initialization and augmentation involve randomness.

## 12. References

1. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR, 2016.
2. K. Simonyan, A. Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR, 2015.
3. J. Deng et al. *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR, 2009.
4. D. P. Kingma, J. Ba. *Adam: A Method for Stochastic Optimization.* ICLR, 2015.
5. PyTorch documentation: https://pytorch.org
