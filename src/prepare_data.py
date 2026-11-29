from pathlib import Path

from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder


BASE_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = BASE_DIR / "data" / "raw" / "archive" / "train"
TEST_DIR = BASE_DIR / "data" / "raw" / "archive" / "test"

RANDOM_SEED = 42
VALIDATION_SIZE = 0.20


# Dataset nur einlesen, noch ohne Bildtransformationen
train_dataset = ImageFolder(TRAIN_DIR)
test_dataset = ImageFolder(TEST_DIR)


print("Klassen:")
print(train_dataset.classes)

print("\nKlassenzuordnung:")
print(train_dataset.class_to_idx)

print("\nAnzahl Bilder:")
print(f"Original Training: {len(train_dataset)}")
print(f"Test:              {len(test_dataset)}")


# Index jedes Bildes
indices = list(range(len(train_dataset)))

# Klassenlabels der Trainingsbilder
targets = train_dataset.targets


train_indices, validation_indices = train_test_split(
    indices,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_SEED,
    stratify=targets
)


print("\nNeuer Split:")
print(f"Training:   {len(train_indices)}")
print(f"Validation: {len(validation_indices)}")
print(f"Test:       {len(test_dataset)}")
print(f"Gesamt:     {len(train_indices) + len(validation_indices) + len(test_dataset)}")
