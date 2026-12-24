import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam, SGD
from torch.utils.tensorboard import SummaryWriter
import argparse
import tqdm
import os

from torchvision import transforms
from models.example_model import ExModel
from datasets.dataset_retrieval import custom_dataset
from utils import get_f1


# ============================================================
# DEFAULT CONFIGURATION (override from the command line)
# ============================================================

# MODEL SETTINGS
BACKBONE = "resnet18"         # "resnet18" or "vgg16"
PRETRAINED = True             # ImageNet weights
OPTIMIZER_NAME = "adam"       # "adam" or "sgd"

# TRAINING SETTINGS
EPOCHS = 15
BATCH_SIZE = 16
ADAM_LR = 1e-4
SGD_LR = 0.001
SGD_MOMENTUM = 0.9
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# SAVE DIRECTORY
SAVE_DIR = "checkpoints/"
os.makedirs(SAVE_DIR, exist_ok=True)



# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate(model, loader, loss_fn, writer, epoch, device, num_classes):
    model.eval()
    f1_metric = get_f1(num_classes).to(device)
    total_loss = 0

    preds_all = []
    labels_all = []

    with torch.no_grad():
        tq = tqdm.tqdm(total=len(loader))
        tq.set_description("Validation")

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            total_loss += loss.item()

            preds_all.extend(outputs.argmax(dim=1).cpu().tolist())
            labels_all.extend(labels.cpu().tolist())

            tq.update(1)

        tq.close()

    preds_all = torch.tensor(preds_all).to(device)
    labels_all = torch.tensor(labels_all).to(device)

    f1 = f1_metric(preds_all, labels_all).item()

    avg_loss = total_loss / len(loader)

    writer.add_scalar("Validation/F1", f1, epoch)
    writer.add_scalar("Validation/Loss", avg_loss, epoch)

    print(f"Validation F1: {f1:.4f} | Loss: {avg_loss:.4f}")
    return f1


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train(model, train_loader, val_loader, optimizer, loss_fn, n_epochs, device, num_classes, run_name):
    writer = SummaryWriter(comment=f"_{run_name}")
    model.to(device)
    best_f1 = -1.0
    save_path = os.path.join(SAVE_DIR, f"{run_name}.pth")

    for epoch in range(n_epochs):
        model.train()
        running_loss = 0

        tq = tqdm.tqdm(total=len(train_loader))
        tq.set_description(f"Epoch {epoch}")

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            tq.set_postfix(loss=f"{loss.item():.6f}")
            tq.update(1)

        tq.close()

        epoch_loss = running_loss / len(train_loader)
        writer.add_scalar("Training/Loss", epoch_loss, epoch)

        print(f"Epoch [{epoch+1}/{n_epochs}] Loss: {epoch_loss:.4f}")

        # VALIDATE
        val_f1 = validate(model, val_loader, loss_fn, writer, epoch, device, num_classes)

        # SAVE BEST CHECKPOINT
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)
            print(f"New best model saved to {save_path}")

    writer.close()



# ============================================================
# MAIN FUNCTION
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Train a tomato leaf disease classifier")
    parser.add_argument("--backbone", choices=["resnet18", "vgg16"], default=BACKBONE)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=PRETRAINED)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default=OPTIMIZER_NAME)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    init_name = "pretrained" if args.pretrained else "scratch"
    run_name = f"{args.backbone}_{init_name}_{args.optimizer}"

    device = DEVICE
    print(f"Using device: {device}")

    # --------------------------------------------------------
    # DATA TRANSFORMS (AUGMENTATION FOR PROJECT REQUIREMENTS)
    # --------------------------------------------------------

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------
    train_data = custom_dataset("train", transforms=train_tf)
    val_data = custom_dataset("val", transforms=val_tf)

    num_classes = len(train_data.class_list)
    print("Detected classes:", train_data.class_list)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, num_workers=args.workers)
    
    # --------------------------------------------------------
    # MODEL SETUP
    # --------------------------------------------------------
    model = ExModel(
        num_classes=num_classes,
        backbone=args.backbone,
        pretrained=args.pretrained
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------
    if args.optimizer == "adam":
        optimizer = Adam(model.parameters(), lr=ADAM_LR)
    else:
        optimizer = SGD(model.parameters(), lr=SGD_LR, momentum=SGD_MOMENTUM)

    loss_fn = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------
    train(model, train_loader, val_loader, optimizer, loss_fn, args.epochs, device, num_classes, run_name)


if __name__ == "__main__":
    main()
