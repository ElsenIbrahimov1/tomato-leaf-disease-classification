# Tomato Leaf Disease Classification

Classifying tomato leaf images into 10 classes (9 diseases and healthy) with ResNet18 and VGG16 in PyTorch. Each network is trained with and without ImageNet weights, using Adam and SGD. No layers are frozen.

Artificial Intelligence course project by Elshan Ibrahimov, Yusif Hasanov and Banu Alili.

## Setup

```
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch from https://pytorch.org.

## Dataset

The images are not included. Download the Tomato Leaf Disease dataset so that there is one folder per class, then split it 70/15/15:

```
python split_dataset.py path/to/images
```

This creates `datasets/tomato/{train,val,test}/<class>/`.

## Training

```
python train.py --backbone resnet18 --pretrained --optimizer adam
python train.py --backbone vgg16 --no-pretrained --optimizer sgd
```

Combine the options to run all eight experiments. The epoch with the best validation F1 is saved as `checkpoints/<backbone>_<pretrained|scratch>_<optimizer>.pth`.

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Adam | lr 1e-4 |
| SGD | lr 0.001, momentum 0.9 |
| Epochs / batch size | 15 / 16 |
| Input | 224x224 |
| Augmentation (training only) | flips, rotation up to 20 degrees, brightness and contrast jitter |

## Monitoring and evaluation

```
tensorboard --logdir runs
python graph.py runs/<run name> ResNet18_Pretrained_Adam
python test.py --checkpoint checkpoints/resnet18_pretrained_adam.pth --backbone resnet18
```

## Results

Test-set accuracy from the project report:

| Model | Adam | SGD |
|---|---|---|
| ResNet18 pretrained | 0.9888 | 0.9892 |
| ResNet18 scratch | 0.9345 | 0.9807 |
| VGG16 pretrained | 0.9948 | 0.9953 |
| VGG16 scratch | 0.9270 | 0.9667 |
