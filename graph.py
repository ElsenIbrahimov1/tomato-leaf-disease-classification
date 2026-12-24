import argparse
from tensorboard.backend.event_processing import event_accumulator
import matplotlib.pyplot as plt
import os


# ---------------- DARK THEME STYLE ----------------
plt.style.use("dark_background")

def plot_curve(steps, values, title, ylabel, filename):
    plt.figure(figsize=(10, 5))
    plt.plot(steps, values, color="#ff7f0e", linewidth=3)

    plt.title(title, fontsize=20, weight='bold')
    plt.xlabel("Epoch", fontsize=14)
    plt.ylabel(ylabel, fontsize=14)

    plt.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def extract_scalars(event_path, tag):
    ea = event_accumulator.EventAccumulator(event_path)
    ea.Reload()

    if tag not in ea.scalars.Keys():
        print(f"Tag {tag} not found in log.")
        return [], []

    events = ea.scalars.Items(tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]

    return steps, values


def generate_all_graphs(logdir, model_name):
    # Find the event file
    event_file = None
    for f in os.listdir(logdir):
        if "tfevents" in f:
            event_file = os.path.join(logdir, f)
            break

    if event_file is None:
        print("No TensorBoard event file found.")
        return

    print(f"Using event file: {event_file}")

    # ---------------- PLOT 1: TRAINING LOSS ----------------
    steps, values = extract_scalars(event_file, "Training/Loss")
    plot_curve(steps, values,
               f"Training Loss ({model_name})",
               "Loss",
               f"{model_name}_train_loss.png")

    # ---------------- PLOT 2: VALIDATION LOSS ----------------
    steps, values = extract_scalars(event_file, "Validation/Loss")
    plot_curve(steps, values,
               f"Validation Loss ({model_name})",
               "Loss",
               f"{model_name}_val_loss.png")


    # ---------------- PLOT 4: VALIDATION F1 ----------------
    steps, values = extract_scalars(event_file, "Validation/F1")
    plot_curve(steps, values,
               f"Validation F1 Score ({model_name})",
               "F1-Score",
               f"{model_name}_val_f1.png")

    print("\nAll graphs saved successfully.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot TensorBoard curves for one run")
    parser.add_argument("logdir", help="run folder, e.g. runs/<run name>")
    parser.add_argument("name", help="model name used in titles and file names")
    args = parser.parse_args()

    generate_all_graphs(args.logdir, args.name)
