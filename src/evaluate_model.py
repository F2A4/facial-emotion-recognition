"""Wertet ein gespeichertes Modell auf dem Validierungs- oder Testsplit aus."""

from pathlib import Path
import argparse
import json

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import BaselineCNN


BATCH_SIZE = 64
SEED = 42
VALIDATION_SIZE = 0.20
TRAIN_PIXEL_MEAN = 0.507739
TRAIN_PIXEL_STD = 0.255078

BASE_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = BASE_DIR / "data" / "raw" / "archive" / "train"
TEST_DIR = BASE_DIR / "data" / "raw" / "archive" / "test"
MODELS_ROOT_DIR = BASE_DIR / "models" / "runs"
RESULTS_ROOT_DIR = BASE_DIR / "results" / "runs"


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Wertet ein gespeichertes Modell auf Validation oder Test aus."
    )
    parser.add_argument(
        "--experiment-name",
        default="02_baseline_mps",
        help="Name des gespeicherten Modells ohne '_best.pth'.",
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="test",
        help="Datensplit für die Auswertung.",
    )
    parser.add_argument(
        "--normalization",
        choices=["none", "train_statistics"],
        default="none",
        help="Muss der beim Training verwendeten Bildnormalisierung entsprechen.",
    )
    parser.add_argument(
        "--dropout-probability",
        type=float,
        default=0.0,
        help="Muss der beim Training verwendeten Dropout-Wahrscheinlichkeit entsprechen.",
    )
    parser.add_argument(
        "--batch-normalization",
        action="store_true",
        help="Muss aktiviert sein, wenn das Modell mit Batch Normalization trainiert wurde.",
    )
    return parser.parse_args()


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_evaluation_dataset(split, transform):
    if split == "test":
        dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
        return dataset, dataset.classes

    dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
    indices = list(range(len(dataset)))
    _, validation_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=dataset.targets,
    )
    return Subset(dataset, validation_indices), dataset.classes


def main():
    arguments = parse_arguments()
    experiment_name = arguments.experiment_name
    split = arguments.split
    normalization = arguments.normalization
    dropout_probability = arguments.dropout_probability
    batch_normalization = arguments.batch_normalization
    models_dir = MODELS_ROOT_DIR / experiment_name
    results_dir = RESULTS_ROOT_DIR / experiment_name
    model_path = models_dir / f"{experiment_name}_best.pth"

    if not model_path.exists():
        raise FileNotFoundError(f"Modell nicht gefunden: {model_path}")

    results_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    transform_steps = [
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ]
    if normalization == "train_statistics":
        transform_steps.append(
            transforms.Normalize((TRAIN_PIXEL_MEAN,), (TRAIN_PIXEL_STD,))
        )
    transform = transforms.Compose(transform_steps)
    evaluation_dataset, class_names = load_evaluation_dataset(split, transform)
    evaluation_loader = DataLoader(
        evaluation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = BaselineCNN(
        number_of_classes=len(class_names),
        dropout_probability=dropout_probability,
        batch_normalization=batch_normalization,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():
        for images, labels in evaluation_loader:
            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1).cpu().tolist()

            predicted_labels.extend(predictions)
            actual_labels.extend(labels.tolist())

    accuracy = accuracy_score(actual_labels, predicted_labels)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        actual_labels,
        predicted_labels,
        average="macro",
        zero_division=0,
    )

    metrics = {
        "experiment": experiment_name,
        "split": split,
        "device": str(device),
        "normalization": normalization,
        "dropout_probability": dropout_probability,
        "batch_normalization": batch_normalization,
        "samples": len(evaluation_dataset),
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
    }

    metrics_path = results_dir / f"{experiment_name}_{split}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = classification_report(
        actual_labels,
        predicted_labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_path = results_dir / f"{experiment_name}_{split}_classification_report.csv"
    pd.DataFrame(report).transpose().to_csv(report_path)

    matrix = confusion_matrix(actual_labels, predicted_labels)
    matrix_path = results_dir / f"{experiment_name}_{split}_confusion_matrix.csv"
    pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names,
    ).to_csv(matrix_path)

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Vorhergesagte Klasse",
        ylabel="Tatsächliche Klasse",
        title=f"Confusion Matrix – {experiment_name} ({split})",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")

    threshold = matrix.max() / 2
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    figure.tight_layout()
    plot_path = results_dir / f"{experiment_name}_{split}_confusion_matrix.png"
    figure.savefig(plot_path, dpi=300)
    plt.close(figure)

    print(f"Gerät: {device}")
    print(f"Split: {split}")
    print(f"Normalisierung: {normalization}")
    print(f"Dropout: {dropout_probability:.2f}")
    print(f"Batch Normalization: {batch_normalization}")
    print(f"Bilder: {len(evaluation_dataset)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Metriken: {metrics_path}")
    print(f"Klassenbericht: {report_path}")
    print(f"Confusion Matrix: {plot_path}")


if __name__ == "__main__":
    main()
