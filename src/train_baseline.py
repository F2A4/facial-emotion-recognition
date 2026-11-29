from pathlib import Path
import argparse
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import BaselineCNN


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Trainiert die Baseline-CNN mit optionaler Klassen-Gewichtung."
    )
    parser.add_argument(
        "--experiment-name",
        default="02_baseline_mps",
        help="Name für Modell- und Ergebnisdateien.",
    )
    parser.add_argument(
        "--class-weighting",
        choices=["none", "inverse_frequency"],
        default="none",
        help="Gewichtung der Klassen in der Loss-Funktion.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Anzahl der Trainingsepochen.",
    )
    parser.add_argument(
        "--normalization",
        choices=["none", "train_statistics"],
        default="none",
        help="Normalisierung der Graustufenbilder.",
    )
    parser.add_argument(
        "--augmentation",
        choices=["none", "horizontal_flip"],
        default="none",
        help="Datenaugmentation, ausschließlich für den Trainingssplit.",
    )
    parser.add_argument(
        "--dropout-probability",
        type=float,
        default=0.0,
        help="Dropout-Wahrscheinlichkeit nach der ersten voll verbundenen Schicht.",
    )
    parser.add_argument(
        "--batch-normalization",
        action="store_true",
        help="Aktiviert Batch Normalization nach jeder Convolution-Schicht.",
    )
    parser.add_argument(
        "--training-seed",
        type=int,
        default=42,
        help="Zufallswert für Modellinitialisierung, Datenreihenfolge und Augmentation.",
    )
    parser.add_argument(
        "--use-all-training-data",
        action="store_true",
        help="Trainiert das finale Modell auf allen ursprünglichen Trainingsbildern ohne Validation-Split.",
    )
    return parser.parse_args()


# --------------------------------------------------
# 1. Einstellungen
# --------------------------------------------------

VALIDATION_SPLIT_SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001
VALIDATION_SIZE = 0.20
TRAIN_PIXEL_MEAN = 0.507739
TRAIN_PIXEL_STD = 0.255078

arguments = parse_arguments()
EXPERIMENT_NAME = arguments.experiment_name
CLASS_WEIGHTING = arguments.class_weighting
EPOCHS = arguments.epochs
NORMALIZATION = arguments.normalization
AUGMENTATION = arguments.augmentation
DROPOUT_PROBABILITY = arguments.dropout_probability
BATCH_NORMALIZATION = arguments.batch_normalization
TRAINING_SEED = arguments.training_seed
USE_ALL_TRAINING_DATA = arguments.use_all_training_data

if EPOCHS <= 0:
    raise ValueError("--epochs muss größer als 0 sein.")
if not 0.0 <= DROPOUT_PROBABILITY < 1.0:
    raise ValueError("--dropout-probability muss mindestens 0 und kleiner als 1 sein.")


# --------------------------------------------------
# 2. Zufallswerte reproduzierbar machen
# --------------------------------------------------

random.seed(TRAINING_SEED)
np.random.seed(TRAINING_SEED)
torch.manual_seed(TRAINING_SEED)


# --------------------------------------------------
# 3. Projektpfade
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_DIR = BASE_DIR / "data" / "raw" / "archive" / "train"
MODELS_DIR = BASE_DIR / "models" / "runs" / EXPERIMENT_NAME
RESULTS_DIR = BASE_DIR / "results" / "runs" / EXPERIMENT_NAME

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 4. Gerät auswählen
# --------------------------------------------------

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"\nVerwendetes Gerät: {device}")
print(f"Experiment: {EXPERIMENT_NAME}")


# --------------------------------------------------
# 5. Bildtransformation
# --------------------------------------------------

validation_transform_steps = [
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
]

if NORMALIZATION == "train_statistics":
    validation_transform_steps.append(
        transforms.Normalize((TRAIN_PIXEL_MEAN,), (TRAIN_PIXEL_STD,))
    )

train_transform_steps = [
    transforms.Grayscale(num_output_channels=1),
]

if AUGMENTATION == "horizontal_flip":
    train_transform_steps.append(transforms.RandomHorizontalFlip(p=0.5))

train_transform_steps.extend(validation_transform_steps[1:])

train_transform = transforms.Compose(train_transform_steps)
validation_transform = transforms.Compose(validation_transform_steps)


# --------------------------------------------------
# 6. Datensatz laden
# --------------------------------------------------

dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

indices = list(range(len(dataset)))
targets = dataset.targets

if USE_ALL_TRAINING_DATA:
    train_dataset = dataset
    validation_dataset = None
else:
    validation_source_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=validation_transform
    )
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=VALIDATION_SPLIT_SEED,
        stratify=targets
    )
    train_dataset = Subset(dataset, train_indices)
    validation_dataset = Subset(validation_source_dataset, validation_indices)


# --------------------------------------------------
# 7. DataLoader
# --------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = None
if validation_dataset is not None:
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

print(f"Training:   {len(train_dataset)}")
if validation_dataset is None:
    print("Validation: nicht verwendet (finales Training)")
else:
    print(f"Validation: {len(validation_dataset)}")
print(f"Klassen:    {dataset.classes}")
print(f"Normalisierung: {NORMALIZATION}")
print(f"Datenaugmentation: {AUGMENTATION}")
print(f"Dropout: {DROPOUT_PROBABILITY:.2f}")
print(f"Batch Normalization: {BATCH_NORMALIZATION}")
print(f"Trainings-Seed: {TRAINING_SEED}")
if not USE_ALL_TRAINING_DATA:
    print(f"Validation-Split-Seed: {VALIDATION_SPLIT_SEED}")


model = BaselineCNN(
    number_of_classes=len(dataset.classes),
    dropout_probability=DROPOUT_PROBABILITY,
    batch_normalization=BATCH_NORMALIZATION,
).to(device)


# --------------------------------------------------
# 9. Loss und Optimizer
# --------------------------------------------------

if CLASS_WEIGHTING == "inverse_frequency":
    class_counts = np.bincount(targets, minlength=len(dataset.classes))
    weights = len(dataset) / (len(dataset.classes) * class_counts)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print(f"Klassen-Gewichtung: inverse_frequency ({class_weights.tolist()})")
else:
    criterion = nn.CrossEntropyLoss()
    print("Klassen-Gewichtung: keine")

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 10. Training einer Epoche
# --------------------------------------------------

def train_one_epoch():

    model.train()

    total_loss = 0
    correct_predictions = 0
    total_samples = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += labels.size(0)

    average_loss = (
        total_loss / total_samples
    )

    accuracy = (
        correct_predictions / total_samples
    )

    return average_loss, accuracy


# --------------------------------------------------
# 11. Validation
# --------------------------------------------------

def validate():

    model.eval()

    total_loss = 0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            total_loss += (
                loss.item() * images.size(0)
            )

            predictions = outputs.argmax(dim=1)

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

    average_loss = (
        total_loss / total_samples
    )

    accuracy = (
        correct_predictions / total_samples
    )

    return average_loss, accuracy


# --------------------------------------------------
# 12. Training
# --------------------------------------------------

history = []

best_validation_accuracy = 0

start_time = time.time()


for epoch in range(1, EPOCHS + 1):

    train_loss, train_accuracy = train_one_epoch()

    if USE_ALL_TRAINING_DATA:
        print(
            f"\nEpoch {epoch}/{EPOCHS}"
            f"\nTrain Loss:       {train_loss:.4f}"
            f"\nTrain Accuracy:   {train_accuracy:.4f}"
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
        })
    else:
        validation_loss, validation_accuracy = validate()
        print(
            f"\nEpoch {epoch}/{EPOCHS}"
            f"\nTrain Loss:       {train_loss:.4f}"
            f"\nTrain Accuracy:   {train_accuracy:.4f}"
            f"\nValidation Loss:  {validation_loss:.4f}"
            f"\nValidation Acc.:  {validation_accuracy:.4f}"
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy
        })
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save(
                model.state_dict(),
                MODELS_DIR / f"{EXPERIMENT_NAME}_best.pth"
            )
            print("Bestes Modell gespeichert.")

if USE_ALL_TRAINING_DATA:
    torch.save(
        model.state_dict(),
        MODELS_DIR / f"{EXPERIMENT_NAME}_best.pth"
    )


# --------------------------------------------------
# 13. Ergebnisse speichern
# --------------------------------------------------

training_time = (
    time.time() - start_time
)

history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULTS_DIR / f"{EXPERIMENT_NAME}_training_history.csv",
    index=False
)


print("\nTraining abgeschlossen.")

if USE_ALL_TRAINING_DATA:
    print(f"Finales Modell nach Epoche {EPOCHS} gespeichert.")
else:
    print(
        f"Beste Validation Accuracy: "
        f"{best_validation_accuracy:.4f}"
    )

print(
    f"Gesamte Trainingszeit: "
    f"{training_time:.1f} Sekunden"
)

print(
    "\nModell gespeichert unter:"
)

print(
    MODELS_DIR / f"{EXPERIMENT_NAME}_best.pth"
)
