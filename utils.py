# utils.py (fixed F1 Score)
from torchmetrics.classification import MulticlassF1Score

def get_f1(num_classes):
    return MulticlassF1Score(num_classes=num_classes, average="weighted")
