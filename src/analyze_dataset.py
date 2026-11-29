from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw" / "archive"
RESULTS_DIR = BASE_DIR / "results" / "data_analysis"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

rows = []

for split in ["train", "test"]:
    split_dir = DATA_DIR / split

    if not split_dir.exists():
        raise FileNotFoundError(f"Ordner nicht gefunden: {split_dir}")

    class_dirs = sorted(
        folder for folder in split_dir.iterdir()
        if folder.is_dir()
    )

    for class_dir in class_dirs:
        image_count = sum(
            1
            for file in class_dir.iterdir()
            if file.suffix.lower() in IMAGE_EXTENSIONS
        )

        rows.append({
            "split": split,
            "class": class_dir.name,
            "count": image_count
        })

df = pd.DataFrame(rows)

table = (
    df.pivot(index="class", columns="split", values="count")
    .fillna(0)
    .astype(int)
)

table["total"] = table.sum(axis=1)

print("\nBilder pro Klasse:\n")
print(table)

print("\nGesamt:")
print(f"Train: {df[df['split'] == 'train']['count'].sum()}")
print(f"Test:  {df[df['split'] == 'test']['count'].sum()}")
print(f"Alle:  {df['count'].sum()}")

output_file = RESULTS_DIR / "class_distribution.csv"
table.to_csv(output_file)

print("\nErgebnis gespeichert unter:")
print(output_file)
