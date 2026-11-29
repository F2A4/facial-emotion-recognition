from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw" / "archive"
RESULTS_DIR = BASE_DIR / "results" / "data_analysis"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Klassenverteilung laden
# --------------------------------------------------

distribution_file = RESULTS_DIR / "class_distribution.csv"
df = pd.read_csv(distribution_file)

print("\nKlassenverteilung:")
print(df)

# --------------------------------------------------
# 2. Balkendiagramm erstellen
# --------------------------------------------------

plot_df = df.set_index("class")[["train", "test"]]

ax = plot_df.plot(kind="bar", figsize=(10, 6))

ax.set_title("Class distribution of FER-2013")
ax.set_xlabel("Emotion")
ax.set_ylabel("Number of images")

plt.xticks(rotation=45)
plt.tight_layout()

distribution_plot = RESULTS_DIR / "class_distribution.png"
plt.savefig(distribution_plot, dpi=300)
plt.close()

print(f"\nKlassenverteilung gespeichert unter:")
print(distribution_plot)

# --------------------------------------------------
# 3. Beispielbild jeder Klasse anzeigen
# --------------------------------------------------

classes = sorted(
    folder.name
    for folder in (DATA_DIR / "train").iterdir()
    if folder.is_dir()
)

fig, axes = plt.subplots(1, len(classes), figsize=(16, 4))

for ax, class_name in zip(axes, classes):

    class_dir = DATA_DIR / "train" / class_name

    image_files = sorted(
        file
        for file in class_dir.iterdir()
        if file.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_files:
        continue

    image = Image.open(image_files[0])

    print(
        f"{class_name}: "
        f"size={image.size}, mode={image.mode}"
    )

    ax.imshow(image, cmap="gray")
    ax.set_title(class_name)
    ax.axis("off")

plt.tight_layout()

sample_plot = RESULTS_DIR / "sample_images.png"
plt.savefig(sample_plot, dpi=300)
plt.close()

print(f"\nBeispielbilder gespeichert unter:")
print(sample_plot)
