"""Kleine Streamlit-Demo für das finale FER-2013-Emotionsmodell."""

from pathlib import Path
import sys

import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import torch
from torchvision import transforms


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from model import BaselineCNN


MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "runs"
    / "12_final_batch_normalization"
    / "12_final_batch_normalization_best.pth"
)
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
GERMAN_LABELS = {
    "angry": "wütend",
    "disgust": "Ekel",
    "fear": "Angst",
    "happy": "glücklich",
    "neutral": "neutral",
    "sad": "traurig",
    "surprise": "überrascht",
}
TRAIN_PIXEL_MEAN = 0.507739
TRAIN_PIXEL_STD = 0.255078


def get_device() -> torch.device:
    """Verwendet Apple MPS, CUDA oder als Fallback die CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@st.cache_resource
def load_model() -> tuple[BaselineCNN, torch.device]:
    """Lädt die finale, im Projekt dokumentierte Modellkonfiguration einmalig."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Finales Modell nicht gefunden: {MODEL_PATH}")

    device = get_device()
    model = BaselineCNN(
        number_of_classes=len(CLASS_NAMES),
        dropout_probability=0.0,
        batch_normalization=True,
    ).to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Überführt ein hochgeladenes Bild in die beim Modell erwartete Eingabeform."""
    transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize((TRAIN_PIXEL_MEAN,), (TRAIN_PIXEL_STD,)),
        ]
    )
    return transform(image).unsqueeze(0)


def predict(image: Image.Image) -> pd.DataFrame:
    """Berechnet Klassenwahrscheinlichkeiten für ein einzelnes Bild."""
    model, device = load_model()
    image_tensor = preprocess_image(image).to(device)

    with torch.no_grad():
        probabilities = torch.softmax(model(image_tensor), dim=1).squeeze(0).cpu()

    return pd.DataFrame(
        {
            "Emotion": [GERMAN_LABELS[class_name] for class_name in CLASS_NAMES],
            "Wahrscheinlichkeit": probabilities.numpy(),
        }
    ).sort_values("Wahrscheinlichkeit", ascending=False, ignore_index=True)


st.set_page_config(page_title="Emotionserkennung", page_icon="🙂", layout="centered")

st.title("Emotionserkennung in Gesichtern")
st.write(
    "Diese Demonstration verwendet das finale CNN des Projekts, um einen "
    "Gesichtsausdruck einer von sieben Klassen zuzuordnen."
)

with st.sidebar:
    st.header("Modellstand")
    st.write("Finales Modell: Batch Normalization (Run 12)")
    st.write("Test-Accuracy: 59,21 %")
    st.write("Test Macro-F1: 56,42 %")
    st.caption(f"Berechnung auf: {get_device().type.upper()}")

uploaded_file = st.file_uploader(
    "Gesichtsbild auswählen",
    type=["jpg", "jpeg", "png"],
    help="Am besten funktioniert ein klar sichtbares, möglichst frontal aufgenommenes Gesicht.",
)

if uploaded_file is None:
    st.info("Lade ein Bild hoch, um eine Vorhersage zu erhalten.")
else:
    try:
        original_image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        st.image(original_image, caption="Ausgewähltes Bild", width=320)

        with st.spinner("Emotion wird geschätzt ..."):
            prediction_table = predict(original_image)

        best_prediction = prediction_table.iloc[0]
        st.subheader(f"Geschätzte Emotion: {best_prediction['Emotion'].capitalize()}")
        st.metric("Höchste Modellwahrscheinlichkeit", f"{best_prediction['Wahrscheinlichkeit']:.1%}")

        st.subheader("Wahrscheinlichkeiten aller Klassen")
        st.bar_chart(prediction_table.set_index("Emotion"))
        st.dataframe(
            prediction_table.style.format({"Wahrscheinlichkeit": "{:.1%}"}),
            width="stretch",
            hide_index=True,
        )
    except Exception as error:
        st.error("Das Bild konnte nicht verarbeitet werden.")
        st.exception(error)

st.divider()
st.subheader("Hinweise zu Verantwortung und Grenzen")
st.markdown(
    "- Verwende nur Bilder, für deren Analyse du berechtigt bist. Hochgeladene Bilder "
    "werden durch diese App nicht als Projektdatei gespeichert.\n"
    "- Die Vorhersage ist eine technische Klassifikation, keine psychologische oder medizinische Diagnose.\n"
    "- Das Modell wurde mit 48 × 48 Pixel großen Graustufen-Gesichtern aus FER-2013 trainiert. "
    "Andere Bildausschnitte, Beleuchtung oder nicht sichtbare Gesichter können das Ergebnis verschlechtern."
)
