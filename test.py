import argparse
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score, confusion_matrix
import numpy as np

from models.example_model import ExModel
from datasets.dataset_retrieval import custom_dataset


# ====================================================
# HELPER: classwise accuracy
# ====================================================
def compute_classwise_accuracy(cm):
    classwise = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    return classwise


# ====================================================
# MAIN EVALUATION FUNCTION
# ====================================================
def evaluate(checkpoint_path, backbone, batch_size=16):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using:", device)

    # -----------------------------------------------
    # DATA TRANSFORMS (same as train validation)
    # -----------------------------------------------
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # -----------------------------------------------
    # LOAD TEST DATA
    # -----------------------------------------------
    test_data = custom_dataset("test", transforms=test_tf)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    num_classes = len(test_data.class_list)

    print("Detected classes:", test_data.class_list)

    # -----------------------------------------------
    # LOAD MODEL
    # -----------------------------------------------
    model = ExModel(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=False   # weights come from the checkpoint
    ).to(device)

    # Load checkpoint
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    print(f"Loaded checkpoint: {checkpoint_path}")

    # -----------------------------------------------
    # METRICS
    # -----------------------------------------------
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Overall accuracy
    accuracy = (all_preds == all_labels).mean()

    # Weighted F1
    f1 = f1_score(all_labels, all_preds, average="weighted")

    # Confusion matrix (for classwise accuracy)
    cm = confusion_matrix(all_labels, all_preds, labels=range(num_classes))
    classwise_acc = compute_classwise_accuracy(cm)


    # -----------------------------------------------
    # PRINT RESULTS
    # -----------------------------------------------
    print("\n===== TEST RESULTS =====")
    print(f"Overall Accuracy: {accuracy:.4f}")
    print(f"Weighted F1-score: {f1:.4f}\n")

    print("Classwise Accuracy:")
    for i, acc in enumerate(classwise_acc):
        cname = test_data.class_list[i]
        print(f"  {cname:20s} : {acc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    return accuracy, f1, classwise_acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on the test set")
    parser.add_argument("--checkpoint", default="checkpoints/resnet18_pretrained_adam.pth")
    parser.add_argument("--backbone", choices=["resnet18", "vgg16"], default="resnet18")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    evaluate(args.checkpoint, args.backbone, args.batch_size)
