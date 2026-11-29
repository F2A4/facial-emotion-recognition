"""Berechnet Pixel-Mittelwert und -Standardabweichung des Trainingssplits."""

from pathlib import Path
import json

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


BATCH_SIZE = 64

BASE_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = BASE_DIR / "data" / "raw" / "archive" / "train"
RESULTS_DIR = BASE_DIR / "results" / "data_analysis"
OUTPUT_PATH = RESULTS_DIR / "train_pixel_statistics.json"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
        ]),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    pixel_sum = torch.tensor(0.0, dtype=torch.float64)
    squared_pixel_sum = torch.tensor(0.0, dtype=torch.float64)
    pixel_count = 0

    for images, _ in loader:
        images = images.to(dtype=torch.float64)
        pixel_sum += images.sum()
        squared_pixel_sum += (images ** 2).sum()
        pixel_count += images.numel()

    mean = pixel_sum / pixel_count
    variance = squared_pixel_sum / pixel_count - mean ** 2
    standard_deviation = torch.sqrt(variance)

    statistics = {
        "split": "train",
        "images": len(dataset),
        "pixel_count": pixel_count,
        "mean": float(mean),
        "std": float(standard_deviation),
        "transform_before_statistics": "Grayscale(1) + ToTensor()",
    }
    OUTPUT_PATH.write_text(json.dumps(statistics, indent=2), encoding="utf-8")

    print(f"Trainingsbilder: {len(dataset)}")
    print(f"Pixel-Mittelwert: {mean:.6f}")
    print(f"Pixel-Standardabweichung: {standard_deviation:.6f}")
    print(f"Gespeichert unter: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
