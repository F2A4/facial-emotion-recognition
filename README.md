# Klassifikation von Gesichtsausdrücken

Studienprojekt im Kurs DLBAIPCV01_D: Ein CNN ordnet Gesichtsbilder sieben Kategorien zu. Die Streamlit-Anwendung zeigt die vorhergesagte Klasse und die Modellwahrscheinlichkeiten. Sie erkennt keine Gesichter automatisch; Eingabebilder sollten auf ein Gesicht zugeschnitten sein.

## Anwendung starten

Die lokale Entwicklungsumgebung verwendet Python 3.14. Die installierten direkten Abhängigkeiten sind in `requirements.txt` festgehalten.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Unter Windows erfolgt die Aktivierung mit `.venv\Scripts\Activate.ps1`. Das finale Modell aus Run 12 liegt unter `models/runs/12_final_batch_normalization/`. Für die Anwendung wird kein Datensatz benötigt. MPS wird bevorzugt verwendet, danach CUDA und andernfalls CPU. Die Portabilität der Paketversionen wurde nicht auf allen Plattformen geprüft.

## Daten und Training

Für Training und Evaluation wird die verwendete FER-2013-Ordnerfassung benötigt. Die Bilder werden nicht mitgeliefert; Bezugsquelle und Lizenz der konkret verwendeten Fassung müssen vor einer Weitergabe geklärt werden.

```text
data/raw/archive/
  train/
    angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
  test/
    angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
```

Erwartet werden 48 × 48 Pixel große Graustufenbilder: 28.709 im ursprünglichen Trainingsordner und 7.178 im Testordner. Vergleichsläufe verwenden einen stratifizierten 80/20-Trainings-/Validierungssplit mit Split-Seed 42.

```sh
python src/analyze_dataset.py
python src/visualize_dataset.py
python src/prepare_data.py
python src/compute_data_statistics.py
```

`compute_data_statistics.py` schreibt die Pixelstatistiken als JSON. Es aktualisiert nicht automatisch die Konstanten in Training, Evaluation und App. Bei anderen Daten müssen diese konsistent angepasst werden.

Ein neuer Vergleichslauf mit der ausgewählten Architektur:

```sh
python src/train_baseline.py --experiment-name run_13_reproduction --epochs 15 --normalization train_statistics --augmentation horizontal_flip --batch-normalization
python src/evaluate_model.py --experiment-name run_13_reproduction --split validation --normalization train_statistics --batch-normalization
```

Ein bereits vorhandener Experimentname überschreibt dessen Artefakte. Für neue Versuche immer einen neuen Namen verwenden. Die historischen Befehle und Entscheidungen stehen in `docs/project_log.md`.

## Ergebnisse

| Modell | Testgenauigkeit | Test-Makro-F1 |
| --- | ---: | ---: |
| Baseline (Run 02) | 53,05 % | 45,79 % |
| Finales Modell (Run 12) | 59,21 % | 56,42 % |

Das finale Modell verwendet drei Faltungsblöcke, Batch-Normalisierung und keinen Dropout. Es wurde zwölf Epochen auf allen ursprünglichen Trainingsbildern trainiert. Die Testmetriken und Trainingshistorien stehen unter `results/runs/`.

## Grenzen und Nachvollziehbarkeit

- Der Testsplit wurde bereits bei der frühen Baseline ausgewertet. Die spätere Auswahl erfolgte anhand der Validierungsdaten.
- Die Normalisierungsstatistiken stammen aus dem ursprünglichen Trainingsordner einschließlich des späteren Validierungsanteils. Auch die Klassenhäufigkeiten für den Gewichtungsversuch wurden vor der Unterteilung aus diesem Ordner bestimmt.
- Eigene Fotos können deutlich von den Datensatzbildern abweichen. Die Vorhersage ist keine Feststellung des tatsächlichen Gefühlszustands und keine Diagnose.
- Persönliche Fotos, KI-bearbeitete Demo-Bilder, Videos und die virtuelle Umgebung bleiben lokal. Die KI-bearbeiteten Bilder sind keine unabhängigen Original-Testdaten.
- Entwicklung und Dokumentation wurden mit KI-Unterstützung erarbeitet; Messwerte stammen aus den gespeicherten Experimenten.

## Dateien

- `src/`: Datenanalyse, Architektur, Training und Evaluation
- `app/app.py`: Webanwendung
- `models/runs/12_final_batch_normalization/`: finales Modell
- `results/`: Kennzahlen, Trainingshistorien und Diagramme
- `docs/`: fortlaufendes Projektprotokoll und Berichtsgliederung
