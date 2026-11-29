# Projektlog – Facial Emotion Recognition

> **Fortlaufende Regel:** Dieser Log wird nach jeder fachlich relevanten Projektänderung und nach jedem wichtigen, für die Endabgabe relevanten Arbeitsschritt aktualisiert. Er dokumentiert nur bestätigte Fakten und dient zugleich als Grundlage für die Endabgabe. Details stehen in `AGENTS.md` im Projektstamm.

> **Probleme und Lösungen:** Relevante Probleme werden mit Symptom, Ursache, Lösung und Auswirkung dokumentiert. So können technische Grenzen und begründete Entscheidungen später transparent in der Endabgabe erläutert werden.

## Ziel

Die verbindliche Aufgabe ist die Entwicklung eines vollständigen Computer-Vision-Systems zur Emotionserkennung in Gesichtern aus Bildern für soziale Anwendungen. Das Endprodukt umfasst nicht nur ein CNN, sondern auch Datenvorverarbeitung, nachvollziehbare Optimierung, Testevaluation, eine benutzerfreundliche Webanwendung sowie die Dokumentation und Präsentation des Entwicklungsprozesses.

Das Modell soll Gesichtsausdrücke aus Bildern einer von sieben Emotionen zuordnen:
`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad` und `surprise`.

### Projektziele und Forschungsfragen

1. Wie gut kann ein CNN auf dem FER-2013-Datensatz die sieben Emotionen erkennen, gemessen mit Accuracy und Macro-F1 auf einem separaten Testsplit?
2. Welche begründeten Optimierungsschritte - insbesondere Trainingsdauer, Vorverarbeitung, Datenaugmentation und gegebenenfalls Architektur - verbessern die Generalisierung des Modells?
3. Wie lässt sich das trainierte Modell als verständliche, datenschutzbewusste Webanwendung zur Analyse nutzerseitig bereitgestellter Bilder demonstrieren?

### Verbindliche Bestandteile der Aufgabenstellung

- FER-2013 oder ein vergleichbarer Datensatz: Bilder skalieren, normalisieren und labeln
- CNN implementieren, trainieren und validieren
- Hyperparameter, Architekturansätze und Datenaugmentation experimentell untersuchen
- Emotionserkennung auf einem Testdatensatz evaluieren
- Webanwendung mit Bildaufnahme/-auswahl und Anzeige der Emotionserkennung entwickeln
- Entwicklungsprozess, Methodik, Testresultate und Optimierungsschritte im Projektbericht dokumentieren
- Präsentation und Demo-Video erstellen und über einen Cloud-Link zugänglich machen

## Projektstruktur

- `data/raw/archive/`: FER-2013-Datensatz mit getrennten `train`- und `test`-Ordnern
- `src/`: Skripte für Datenanalyse, Visualisierung und Modelltraining
- `results/data_analysis/`: Tabellen und Diagramme zur Datenanalyse
- `results/runs/<experiment>/`: Historien, Metriken, Berichte und Confusion Matrices je Experiment
- `models/runs/<experiment>/`: gespeicherte Modellgewichte je Experiment
- `docs/`: Projektdokumentation

## Datensatz

Der Datensatz enthält 7 Emotionsklassen.

| Split | Bilder |
| --- | ---: |
| Training | 28.709 |
| Test | 7.178 |
| Gesamt | 35.887 |

Die Klassen sind unausgewogen. Besonders wenige Bilder gibt es für `disgust` (436 Trainingsbilder), die meisten für `happy` (7.215 Trainingsbilder). Deshalb reichen Accuracy-Werte allein später nicht aus; zusätzlich werden Macro-F1 und eine Confusion Matrix benötigt.

### Vorverarbeitung: Pixelstatistiken für Normalisierung

Am 29.08.2026 wurden die Pixelstatistiken ausschließlich aus den 28.709 Trainingsbildern bestimmt (`src/compute_data_statistics.py`). Die Bilder wurden dafür in Graustufen umgewandelt und mit `ToTensor()` auf den Wertebereich 0 bis 1 skaliert.

| Kennzahl | Wert |
| --- | ---: |
| Pixel-Mittelwert | 0,507739 |
| Pixel-Standardabweichung | 0,255078 |

Die Werte liegen in `results/data_analysis/train_pixel_statistics.json`. Sie werden im nächsten kontrollierten Vorverarbeitungsexperiment für `Normalize(mean=0.507739, std=0.255078)` verwendet. Da nur Trainingsdaten einflossen, entsteht keine Informationsübertragung aus Validation oder Test.

## Bereits erledigt

1. Datensatzklassen und Größen geprüft (`src/prepare_data.py`).
2. Klassenverteilung exportiert (`results/data_analysis/class_distribution.csv`) und visualisiert (`results/data_analysis/class_distribution.png`).
3. Beispielbilder jeder Klasse erzeugt (`results/data_analysis/sample_images.png`).
4. Ein erster Baseline-Lauf mit einem CNN und einem stratifizierten 80/20-Trainings-/Validierungssplit durchgeführt.
5. Beste gespeicherte Validation Accuracy des vorhandenen Baseline-Laufs: **53,85 %** nach 5 Epochen.

Die vorhandenen Baseline-Ergebnisse sind in `results/runs/01_legacy_baseline/01_legacy_baseline_training_history.csv`; die Gewichte liegen in `models/runs/01_legacy_baseline/01_legacy_baseline_best.pth`.

## Methode: Baseline v1

| Aspekt | Stand |
| --- | --- |
| Eingabe | Graustufenbilder, Umwandlung in Tensoren |
| Datensplit | Stratifizierter 80/20-Trainings-/Validierungssplit aus dem Trainingsordner, Seed 42 |
| Modell | CNN mit drei Convolution-Blöcken (32, 64, 128 Kanäle), ReLU und Max-Pooling; anschließend zwei lineare Schichten |
| Loss | Cross-Entropy Loss |
| Optimizer | Adam, Lernrate 0,001 |
| Batchgröße | 64 |
| Epochen | 5 |
| Testdaten | Noch nicht für eine abschließende Auswertung verwendet |

Die Baseline verwendet bisher keine Normalisierung, keine Datenaugmentation und keine explizite Maßnahme gegen Klassenungleichgewicht. Das ist ein bewusst einfacher Vergleichspunkt für spätere Experimente.

## Experimentübersicht

| Experiment | Status | Zentrale Einstellung | Bestes Validation-Ergebnis | Test-Ergebnis | Artefakte |
| --- | --- | --- | ---: | --- | --- |
| 01: Legacy Baseline | Vorhanden | 5 Epochen, Batchgröße 64, Lernrate 0,001 | Accuracy: 53,85 % | Noch ausstehend | `models/runs/01_legacy_baseline/`, `results/runs/01_legacy_baseline/` |
| 02: Baseline MPS | Abgeschlossen (29.08.2026) | Identische Baseline; 5 Epochen, Batchgröße 64, Lernrate 0,001, Seed 42, Gerät MPS | Accuracy: 53,55 % | Accuracy: 53,05 %; Macro-F1: 45,79 % | `models/runs/02_baseline_mps/`, `results/runs/02_baseline_mps/` |
| 03: Weighted Loss | Verworfen nach Validation (29.08.2026) | Inverse Klassenhäufigkeit in Cross-Entropy Loss; übrige Einstellungen wie Run 02 | Accuracy: 46,33 %; Macro-F1: 40,29 % | Testsplit unberührt | `models/runs/03_weighted_loss/`, `results/runs/03_weighted_loss/` |
| 04: Baseline 15 Epochen | Vergleichsmodell | Identische Baseline ohne Klassen-Gewichtung; 15 statt 5 Epochen | Accuracy: 55,87 %; Macro-F1: 50,63 % | Testsplit unberührt | `models/runs/04_baseline_15_epochs/`, `results/runs/04_baseline_15_epochs/` |
| 05: Normalization | Vergleichsmodell | 15-Epochen-Baseline mit `Normalize(0.507739, 0.255078)` aus Trainingspixeln | Accuracy: 56,88 %; Macro-F1: 52,56 % | Testsplit unberührt | `models/runs/05_normalization/`, `results/runs/05_normalization/` |
| 06: Augmentation Horizontal Flip | Vergleichsmodell | Run 05 plus zufälliges horizontales Spiegeln mit Wahrscheinlichkeit 0,5, nur im Trainingssplit | Accuracy: 58,13 %; Macro-F1: 54,84 % | Testsplit unberührt | `models/runs/06_augmentation_horizontal_flip/`, `results/runs/06_augmentation_horizontal_flip/` |
| 07: Dropout p=0,30 | Verworfen nach Validation (29.08.2026) | Run 06 plus Dropout mit Wahrscheinlichkeit 0,30 nach der ersten voll verbundenen Schicht | Accuracy: 58,12 %; Macro-F1: 53,16 % | Testsplit unberührt | `models/runs/07_dropout_p030/`, `results/runs/07_dropout_p030/` |
| 08: Dropout p=0,10 | Verworfen nach Validation (29.08.2026) | Run 06 plus Dropout mit Wahrscheinlichkeit 0,10 nach der ersten voll verbundenen Schicht | Accuracy: 57,91 %; Macro-F1: 53,16 % | Testsplit unberührt | `models/runs/08_dropout_p010/`, `results/runs/08_dropout_p010/` |
| 09: Batch Normalization | Ausgewählte Konfiguration nach Wiederholung (30.08.2026) | Run 06 plus Batch Normalization nach jeder Convolution-Schicht | Accuracy: 59,14 %; Macro-F1: 54,67 % | Testsplit unberührt | `models/runs/09_batch_normalization/`, `results/runs/09_batch_normalization/` |
| 10: Wiederholung Run 06, Seed 43 | Replikation abgeschlossen | Run 06 mit unverändertem Validation-Split (Seed 42) und Trainings-Seed 43 | Accuracy: 57,47 %; Macro-F1: 53,46 % | Testsplit unberührt | `models/runs/10_repeat_run06_seed43/`, `results/runs/10_repeat_run06_seed43/` |
| 11: Wiederholung Run 09, Seed 43 | Replikation abgeschlossen | Run 09 mit unverändertem Validation-Split (Seed 42) und Trainings-Seed 43 | Accuracy: 59,06 %; Macro-F1: 54,17 % | Testsplit unberührt | `models/runs/11_repeat_run09_seed43/`, `results/runs/11_repeat_run09_seed43/` |
| 12: Finales Batch-Normalization-Modell | Abgeschlossen (30.08.2026) | Ausgewählte Konfiguration, 12 Epochen, alle 28.709 Trainingsbilder | Kein Validation-Ergebnis im finalen Training | Accuracy: 59,21 %; Macro-F1: 56,42 % | `models/runs/12_final_batch_normalization/`, `results/runs/12_final_batch_normalization/` |

Für künftige Experimente wird pro Lauf ergänzt: Datum, Gerät, Code-/Konfigurationsänderung, Laufzeit, Validation-Metriken, Test-Metriken und die zugehörigen Artefakte.

## Run-Register: Entstehung und Codeänderungen

Ein **Run** ist ein vollständiger, eindeutig gespeicherter Trainings- und gegebenenfalls Auswertungslauf. Die Runs werden miteinander verglichen, indem immer nur eine fachlich begründete Änderung vorgenommen wird. So lässt sich später im Bericht nachvollziehen, welche Maßnahme welchen Effekt hatte.

### Run 01 – Legacy Baseline

- **Ziel:** Erster vorhandener Referenzlauf aus dem Projektbestand.
- **Code/Konfiguration:** Ein einfaches CNN mit 5 Epochen, Batchgröße 64 und Lernrate 0,001; keine Klassen-Gewichtung und keine datenbasierte Normalisierung dokumentiert.
- **Wichtige Einschränkung:** Der Lauf entstand vor der Mac-Migration und vor der heutigen Run-Dokumentation. Die vorhandenen Artefakte belegen 53,85 % Validation Accuracy, aber das damals verwendete Gerät und der exakte Codezustand sind nicht vollständig rekonstruierbar.
- **Ergebnis:** 53,85 % Validation Accuracy.
- **Bedeutung:** Dient nur als historischer Ausgangspunkt, nicht als vollständig reproduzierbarer Hauptvergleich.
- **Artefakte:** `models/runs/01_legacy_baseline/`, `results/runs/01_legacy_baseline/`

### Run 02 – `02_baseline_mps`

- **Ziel:** Die Baseline nach dem Wechsel auf den Mac vollständig reproduzierbar ausführen.
- **Codeänderung:** Die Geräteauswahl wurde um Apple MPS ergänzt: zuerst `mps`, danach `cuda`, sonst `cpu`. Zusätzlich wurden eindeutige Experimentnamen für Modell- und Ergebnisdateien eingeführt.
- **Unverändert:** CNN-Architektur, 5 Epochen, Batchgröße 64, Lernrate 0,001, Seed 42, keine Normalisierung und keine Klassen-Gewichtung.
- **Daten:** Stratifizierter 80/20-Trainings-/Validierungssplit; danach einmalige Auswertung auf dem Testsplit.
- **Ergebnis:** Validation Accuracy 53,55 %, Validation Macro-F1 45,11 %; Test Accuracy 53,05 %, Test Macro-F1 45,79 %.
- **Bedeutung:** Erster vollständig nachvollziehbarer Mac-Referenzlauf und Basis für alle folgenden Vergleiche.
- **Artefakte:** `models/runs/02_baseline_mps/`, `results/runs/02_baseline_mps/`

### Run 03 – `03_weighted_loss`

- **Ziel:** Das starke Klassenungleichgewicht, besonders bei `disgust`, über die Loss-Funktion adressieren.
- **Codeänderung:** Neue Option `--class-weighting inverse_frequency`. Das Skript berechnet inverse Klassenhäufigkeiten aus den Trainingslabels und übergibt sie an `CrossEntropyLoss(weight=...)`.
- **Unverändert:** CNN-Architektur, 5 Epochen, Batchgröße 64, Lernrate 0,001, Seed 42 und keine Normalisierung.
- **Daten:** Nur Training und Validation; Testsplit bewusst nicht verwendet.
- **Ergebnis:** Validation Accuracy 46,33 %, Validation Macro-F1 40,29 %. Zwar stieg der Recall von `disgust`, die Gesamtleistung und andere Klassen verschlechterten sich jedoch.
- **Entscheidung:** Verworfen; die inverse Gewichtung war zu aggressiv.
- **Artefakte:** `models/runs/03_weighted_loss/`, `results/runs/03_weighted_loss/`

### Run 04 – `04_baseline_15_epochs`

- **Ziel:** Prüfen, ob die Baseline nach 5 Epochen noch untertrainiert ist.
- **Codeänderung:** Neue Option `--epochs`; die maximale Epochenzahl wurde von 5 auf 15 erhöht. Die Modellklasse wurde nach `src/model.py` ausgelagert, damit Training und Evaluation dieselbe Architektur verwenden. Die Architektur selbst blieb unverändert.
- **Unverändert:** Keine Klassen-Gewichtung, keine Normalisierung, Batchgröße 64, Lernrate 0,001, Seed 42 und MPS.
- **Daten:** Nur Training und Validation; Testsplit nicht verwendet.
- **Ergebnis:** Bester Checkpoint in Epoche 9 mit 55,87 % Validation Accuracy und 50,63 % Validation Macro-F1.
- **Entscheidung:** Verbesserung gegenüber Run 02, aber Overfitting nach Epoche 9 erkannt. Deshalb wurde der beste Checkpoint statt des letzten Modellzustands gespeichert.
- **Artefakte:** `models/runs/04_baseline_15_epochs/`, `results/runs/04_baseline_15_epochs/`

### Run 05 – `05_normalization`

- **Ziel:** Die geforderte Bildnormalisierung datenbasiert einführen und isoliert bewerten.
- **Codeänderung:** Neue Option `--normalization train_statistics`. Nach `Grayscale()` und `ToTensor()` wird `Normalize(mean=0.507739, std=0.255078)` angewendet. Die Werte wurden zuvor ausschließlich aus Trainingsbildern bestimmt. Die Auswertung erhielt dieselbe Option, damit Training und Evaluation identische Vorverarbeitung verwenden.
- **Unverändert:** CNN-Architektur, 15 Epochen, keine Klassen-Gewichtung, Batchgröße 64, Lernrate 0,001, Seed 42 und MPS.
- **Daten:** Nur Training und Validation; Testsplit nicht verwendet.
- **Ergebnis:** Bester Checkpoint in Epoche 7 mit 56,88 % Validation Accuracy und 52,56 % Validation Macro-F1.
- **Entscheidung:** Die Normalisierung wird als Grundlage für den nächsten Run beibehalten.
- **Artefakte:** `models/runs/05_normalization/`, `results/runs/05_normalization/`

### Run 06 – `06_augmentation_horizontal_flip`

- **Ziel:** Die geforderte Datenaugmentation kontrolliert untersuchen und die Generalisierung gegenüber Run 05 verbessern.
- **Codeänderung:** Neue Option `--augmentation horizontal_flip`. Für jeden Trainingsdurchlauf wird ein Bild mit Wahrscheinlichkeit 0,5 horizontal gespiegelt (`RandomHorizontalFlip(p=0.5)`). Der Trainingssplit und der Validierungssplit verwenden getrennte Transformationsketten, sodass die Spiegelung ausschließlich im Training erfolgt.
- **Unverändert:** CNN-Architektur, datenbasierte Normalisierung mit Mittelwert 0,507739 und Standardabweichung 0,255078, 15 maximale Epochen, keine Klassen-Gewichtung, Batchgröße 64, Lernrate 0,001, Seed 42 und MPS.
- **Daten:** Stratifizierter 80/20-Trainings-/Validierungssplit; der Testsplit blieb unberührt.
- **Ergebnis:** Bester Checkpoint in Epoche 12 mit 58,13 % Validation Accuracy, 56,63 % Macro Precision, 53,96 % Macro Recall und 54,84 % Macro-F1.
- **Vergleich zu Run 05:** +1,25 Prozentpunkte Validation Accuracy und +2,28 Prozentpunkte Macro-F1.
- **Entscheidung:** Die Augmentation wird als wirksame, fachlich plausible Maßnahme beibehalten; der Testsplit wird weiterhin nicht zur Modellwahl verwendet. Die spätere Wiederholung dient als Referenz für den Architekturvergleich.
- **Artefakte:** `models/runs/06_augmentation_horizontal_flip/`, `results/runs/06_augmentation_horizontal_flip/`

### Run 07 – `07_dropout_p030`

- **Ziel:** Das in früheren Runs beobachtete Overfitting mit einer leichten Architekturänderung reduzieren.
- **Codeänderung:** Neue Option `--dropout-probability`. In der Klassifikationsschicht folgt nach der ersten linearen Schicht und ReLU nun `Dropout(p=0.30)`. Im Training deaktiviert Dropout zufällig 30 % dieser Aktivierungen; bei der Auswertung ist es automatisch inaktiv.
- **Unverändert:** CNN-Grundarchitektur, datenbasierte Normalisierung, horizontales Spiegeln im Trainingssplit, 15 maximale Epochen, keine Klassen-Gewichtung, Batchgröße 64, Lernrate 0,001, Seed 42 und MPS.
- **Daten:** Gleicher stratifizierter 80/20-Trainings-/Validierungssplit; der Testsplit blieb unberührt.
- **Ergebnis:** Bester Checkpoint in Epoche 12 mit 58,12 % Validation Accuracy, 57,43 % Macro Precision, 51,98 % Macro Recall und 53,16 % Macro-F1.
- **Vergleich zu Run 06:** Accuracy praktisch unverändert (−0,02 Prozentpunkte), Macro-F1 jedoch −1,68 Prozentpunkte. Der Rückgang des Macro Recall zeigt, dass die Klassen insgesamt weniger gleichmäßig erkannt wurden.
- **Entscheidung:** Verworfen. Dropout mit Wahrscheinlichkeit 0,30 wird nicht in das aktuelle Favoritenmodell übernommen.
- **Artefakte:** `models/runs/07_dropout_p030/`, `results/runs/07_dropout_p030/`

### Run 08 – `08_dropout_p010`

- **Ziel:** Prüfen, ob geringeres Dropout die in Run 07 beobachtete Verschlechterung vermeidet.
- **Codeänderung:** Gegenüber Run 06 wird ausschließlich `Dropout(p=0.10)` nach der ersten voll verbundenen Schicht aktiviert.
- **Unverändert:** CNN-Grundarchitektur, datenbasierte Normalisierung, horizontales Spiegeln im Trainingssplit, 15 maximale Epochen, keine Klassen-Gewichtung, Batchgröße 64, Lernrate 0,001, Seed 42 und MPS.
- **Daten:** Gleicher stratifizierter 80/20-Trainings-/Validierungssplit; der Testsplit blieb unberührt.
- **Ergebnis:** Bester Checkpoint in Epoche 9 mit 57,91 % Validation Accuracy, 56,05 % Macro Precision, 52,21 % Macro Recall und 53,16 % Macro-F1.
- **Vergleich zu Run 06:** −0,23 Prozentpunkte Validation Accuracy und −1,68 Prozentpunkte Macro-F1.
- **Entscheidung:** Verworfen. Sowohl leichtes (p=0,10) als auch stärkeres Dropout (p=0,30) verschlechtern den Macro-F1 gegenüber Run 06.
- **Artefakte:** `models/runs/08_dropout_p010/`, `results/runs/08_dropout_p010/`

### Run 09 – `09_batch_normalization`

- **Ziel:** Eine echte Architekturvariante untersuchen und die Stabilität des Lernens durch Batch Normalization verbessern.
- **Codeänderung:** Neue Option `--batch-normalization`. Nach jeder der drei Convolution-Schichten wird `BatchNorm2d` mit 32, 64 beziehungsweise 128 Kanälen eingesetzt, jeweils vor ReLU und Max-Pooling. Training und Auswertung erhalten dieselbe Option, damit das gespeicherte Modell mit seiner Architektur korrekt geladen wird.
- **Unverändert:** CNN-Grundstruktur, kein Dropout, datenbasierte Normalisierung, horizontales Spiegeln im Trainingssplit, 15 maximale Epochen, keine Klassen-Gewichtung, Batchgröße 64, Lernrate 0,001, Seed 42 und MPS.
- **Daten:** Gleicher stratifizierter 80/20-Trainings-/Validierungssplit; der Testsplit blieb unberührt.
- **Ergebnis:** Bester Checkpoint in Epoche 12 mit 59,14 % Validation Accuracy, 57,02 % Macro Precision, 53,40 % Macro Recall und 54,67 % Macro-F1.
- **Vergleich zu Run 06:** +1,01 Prozentpunkte Validation Accuracy, aber −0,17 Prozentpunkte Macro-F1.
- **Entscheidung zum Einzelrun:** Zunächst kein klarer Favoritenwechsel, da Macro-F1 gegenüber Run 06 minimal sank. Die Architektur wurde deshalb mit einem zweiten Trainings-Seed wiederholt.
- **Artefakte:** `models/runs/09_batch_normalization/`, `results/runs/09_batch_normalization/`

### Run 10 – `10_repeat_run06_seed43`

- **Ziel:** Die Stabilität der Konfiguration aus Run 06 mit einer anderen Modellinitialisierung und Trainingsreihenfolge prüfen.
- **Codeänderung:** Neue Option `--training-seed`, die Modellinitialisierung, Datenreihenfolge und zufällige Augmentation steuert. Der Validation-Split verwendet weiterhin fest Seed 42; für diesen Run ist der Trainings-Seed 43.
- **Unverändert:** Architektur ohne Batch Normalization und ohne Dropout, datenbasierte Normalisierung, horizontales Spiegeln im Trainingssplit, 15 maximale Epochen, keine Klassen-Gewichtung, Batchgröße 64, Lernrate 0,001 und MPS.
- **Ergebnis:** Bester Checkpoint in Epoche 12 mit 57,47 % Validation Accuracy und 53,46 % Macro-F1.
- **Bedeutung:** Gegenüber Run 06 sank der Macro-F1 um 1,38 Prozentpunkte. Die Ergebnisse einzelner Trainingsläufe schwanken also merklich.
- **Artefakte:** `models/runs/10_repeat_run06_seed43/`, `results/runs/10_repeat_run06_seed43/`

### Run 11 – `11_repeat_run09_seed43`

- **Ziel:** Die Batch-Normalization-Konfiguration unter exakt denselben Seed-43-Bedingungen wie Run 10 vergleichen.
- **Codeänderung:** Gegenüber Run 10 ausschließlich Batch Normalization nach jeder Convolution-Schicht.
- **Unverändert:** Trainings-Seed 43, Validation-Split-Seed 42, kein Dropout, datenbasierte Normalisierung, horizontales Spiegeln im Trainingssplit, 15 maximale Epochen, keine Klassen-Gewichtung, Batchgröße 64, Lernrate 0,001 und MPS.
- **Ergebnis:** Bester Checkpoint in Epoche 12 mit 59,06 % Validation Accuracy und 54,17 % Macro-F1.
- **Vergleich zu Run 10:** +1,58 Prozentpunkte Accuracy und +0,71 Prozentpunkte Macro-F1.
- **Entscheidung:** Zusammen mit den Seed-42-Runs liegt die Batch-Normalization-Konfiguration im Mittel bei 59,10 % Accuracy und 54,42 % Macro-F1; ohne Batch Normalization bei 57,80 % beziehungsweise 54,15 %. Batch Normalization wird damit als Konfiguration für das finale Modell ausgewählt.
- **Artefakte:** `models/runs/11_repeat_run09_seed43/`, `results/runs/11_repeat_run09_seed43/`

### Run 12 – `12_final_batch_normalization`

- **Ziel:** Das finale Modell mit der aus den Wiederholungen ausgewählten Konfiguration trainieren und abschließend testen.
- **Codeänderung:** Neue Option `--use-all-training-data`. Sie verwendet nach der Konfigurationsauswahl alle 28.709 ursprünglichen Trainingsbilder und überspringt den Validation-Split. Dadurch wird keine weitere Modellwahl getroffen; das Modell wird nach der vorab begründeten 12. Epoche gespeichert.
- **Konfiguration:** Batch Normalization nach jeder Convolution-Schicht, kein Dropout, Normalisierung aus Trainingspixeln, horizontales Spiegeln mit Wahrscheinlichkeit 0,5 nur während des Trainings, 12 Epochen, Batchgröße 64, Lernrate 0,001, Trainings-Seed 42 und MPS.
- **Training:** 28.709 Bilder, finale Training Accuracy 69,47 %, Laufzeit 217,1 Sekunden.
- **Finale Testevaluation:** 7.178 Testbilder, Accuracy 59,21 %, Macro Precision 59,70 %, Macro Recall 55,07 % und Macro-F1 56,42 %.
- **Vergleich zur ersten reproduzierbaren Baseline-Testauswertung (Run 02):** +6,16 Prozentpunkte Accuracy und +10,63 Prozentpunkte Macro-F1.
- **Entscheidung:** Finales Modell für die Demonstrationsanwendung und den Projektbericht.
- **Artefakte:** `models/runs/12_final_batch_normalization/`, `results/runs/12_final_batch_normalization/`

### Baseline MPS v1 – Durchführungsprotokoll

- **Datum:** 29.08.2026
- **Ziel:** Die bestehende Baseline nach dem Wechsel auf den Mac reproduzierbar auf der Apple-GPU trainieren, ohne frühere Artefakte zu überschreiben.
- **Gerät:** Apple-GPU über MPS
- **Einstellungen:** Seed 42, 5 Epochen, Batchgröße 64, Lernrate 0,001, stratifizierter 80/20-Trainings-/Validierungssplit
- **Ergebnis nach Epoche 5:** Train Accuracy 56,35 %, Validation Accuracy 53,55 %, Validation Loss 1,2340
- **Beste Validation Accuracy:** 53,55 % (Epoche 5)
- **Laufzeit:** 58,3 Sekunden
- **Artefakte:** `models/runs/02_baseline_mps/` und `results/runs/02_baseline_mps/`
- **Einordnung:** Gegenüber der vorhandenen Baseline v1 (53,85 % Validation Accuracy) beträgt die Abweichung −0,30 Prozentpunkte. Ohne Testauswertung ist das kein belastbarer Leistungsunterschied; der neue Lauf bestätigt vor allem die funktionsfähige und schnelle MPS-Trainingsumgebung.
- **Konsequenz:** Als Nächstes wird das gespeicherte MPS-Modell auf dem bislang unberührten Testsplit ausgewertet. Neben Accuracy werden Macro-F1, Precision, Recall und eine Confusion Matrix ermittelt.

### Testauswertung Baseline MPS v1 – Durchführungsprotokoll

- **Datum:** 29.08.2026
- **Ziel:** Das nach Validation ausgewählte Modell einmalig auf dem bislang unberührten Testsplit bewerten.
- **Durchführung:** `src/evaluate_model.py` lädt ausschließlich `models/runs/02_baseline_mps/02_baseline_mps_best.pth`; die 7.178 Testbilder werden nicht für Training oder Modellwahl verwendet.
- **Gerät:** Apple-GPU über MPS, Batchgröße 64
- **Gesamtmetriken:** Accuracy 53,05 %, Macro Precision 53,30 %, Macro Recall 45,98 %, Macro-F1 45,79 %
- **Stärkste Klassen:** `happy` (F1 74,45 %) und `surprise` (F1 66,99 %)
- **Schwächste Klassen:** `disgust` (Recall 9,01 %, F1 16,00 %) und `fear` (F1 29,31 %)
- **Einordnung:** Die Test-Accuracy liegt nahe der Validation Accuracy (53,55 %). Der deutlich niedrigere Macro-F1 zeigt jedoch, dass das Modell die Klassen ungleich gut erkennt; die Gesamt-Accuracy allein wäre daher irreführend.
- **Artefakte:** `results/runs/02_baseline_mps/`
- **Konsequenz:** Das Klassenungleichgewicht und insbesondere die schwache Erkennung von `disgust` und `fear` werden im nächsten Experiment gezielt adressiert.

### Technische Nachvollziehbarkeit

Die Modellarchitektur wurde nach `src/model.py` ausgelagert. Training (`src/train_baseline.py`) und Testauswertung (`src/evaluate_model.py`) verwenden dadurch dieselbe Definition von `BaselineCNN`; ein unbeabsichtigtes Abweichen der Architektur zwischen Training und Evaluation wird vermieden.

Eine projektweite `.gitignore` schließt lokale Agentenanweisungen (`AGENTS.md`), die virtuelle Umgebung, Betriebssystemdateien, den Rohdatensatz sowie reproduzierbar erzeugte Modelle und Ergebnisdateien aus. Dadurch enthält ein späteres Repository nur Code und Dokumentation, nicht lokale oder große Artefakte.

### Artefaktorganisation

Am 29.08.2026 wurden vorhandene Artefakte ohne Löschung nach Experimenten getrennt organisiert. Datenanalyse-Dateien liegen unter `results/data_analysis/`; jedes Training und jede Auswertung hat einen eigenen Ordner unter `results/runs/<experiment>/`. Die zugehörigen Modellgewichte liegen spiegelbildlich unter `models/runs/<experiment>/`. Die Runs sind chronologisch mit einem zweistelligen Präfix benannt, etwa `01_legacy_baseline` bis `11_repeat_run09_seed43`; diese Nummerierung sorgt für eine natürliche, nachvollziehbare Sortierung. Die Analyse-, Trainings- und Auswertungsskripte erzeugen künftige Artefakte automatisch in dieser Struktur. Das trennt Experimente nachvollziehbar voneinander und erleichtert die Auswahl von Abbildungen und Tabellen für die Endabgabe.

### Weighted Loss MPS v1 – Durchführungsprotokoll

- **Datum:** 29.08.2026
- **Ziel:** Die Klassenungleichheit gezielt adressieren, ohne Architektur oder sonstige Trainingseinstellungen zu ändern.
- **Änderung:** Inverse Trainingsklassenhäufigkeiten wurden als Gewichtung in der Cross-Entropy Loss verwendet. Die seltenste Klasse `disgust` erhielt dabei das höchste Gewicht (9,41).
- **Gerät und Einstellungen:** MPS, Seed 42, 5 Epochen, Batchgröße 64, Lernrate 0,001
- **Validation-Ergebnis:** Accuracy 46,33 %, Macro-F1 40,29 %; gegenüber Baseline MPS v1 sind das −7,23 bzw. −4,82 Prozentpunkte.
- **Klassenwirkung:** Der Recall für `disgust` stieg von 5,75 % auf 47,13 %, seine Precision fiel jedoch auf 11,45 %. Gleichzeitig brach etwa der Recall für `fear` von 23,78 % auf 8,54 % ein.
- **Entscheidung:** Die einfache inverse Gewichtung wird nicht weiterverfolgt. Sie verschiebt die Fehler zu stark und verschlechtert die Gesamt- sowie Macro-Leistung.
- **Testdaten:** Nicht verwendet.
- **Artefakte:** `models/runs/03_weighted_loss/` und `results/runs/03_weighted_loss/`

### Baseline MPS 15 Epochen v1 – Durchführungsprotokoll

- **Datum:** 29.08.2026
- **Ziel:** Prüfen, ob die Baseline von einer längeren Trainingsdauer profitiert, da die Validation Accuracy nach 5 Epochen noch anstieg.
- **Änderung:** Ausschließlich die maximale Epochenzahl wurde von 5 auf 15 erhöht; Architektur, Seed, Batchgröße, Lernrate und Loss blieben unverändert.
- **Gerät und Einstellungen:** MPS, Seed 42, 15 Epochen, Batchgröße 64, Lernrate 0,001, keine Klassen-Gewichtung
- **Bester Checkpoint:** Epoche 9 mit Validation Accuracy 55,87 % und Validation Macro-F1 50,63 %
- **Vergleich zur 5-Epochen-Baseline:** +2,32 Prozentpunkte Validation Accuracy und +5,52 Prozentpunkte Validation Macro-F1
- **Laufzeit:** 215,1 Sekunden
- **Beobachtung / Problem:** Nach Epoche 9 stieg die Trainingsgenauigkeit weiter bis 85,65 % (Epoche 15), während die Validation Loss von 1,2457 (Epoche 9) auf 1,7923 (Epoche 15) anstieg. Das ist ein Overfitting-Signal.
- **Lösung / Konsequenz:** Nicht der letzte Zustand, sondern der beste Checkpoint aus Epoche 9 wird verwendet. Für spätere Trainingsläufe sind Early Stopping oder eine geringere Epochenzahl sinnvoll.
- **Testdaten:** Nicht verwendet.
- **Artefakte:** `models/runs/04_baseline_15_epochs/` und `results/runs/04_baseline_15_epochs/`

### Normalization MPS v1 – Durchführungsprotokoll

- **Datum:** 29.08.2026
- **Ziel:** Die in der Aufgabenstellung geforderte Normalisierung datenbasiert ergänzen und ihren isolierten Nutzen messen.
- **Änderung:** Nach der Graustufen-Umwandlung und Skalierung auf 0 bis 1 wurden alle Bilder mit `Normalize(mean=0.507739, std=0.255078)` normalisiert. Die Werte stammen ausschließlich aus den Trainingsbildern.
- **Unveränderte Einstellungen:** MPS, Seed 42, 15 Epochen, Batchgröße 64, Lernrate 0,001, keine Klassen-Gewichtung, gleiche CNN-Architektur
- **Bester Checkpoint:** Epoche 7 mit Validation Accuracy 56,88 % und Validation Macro-F1 52,56 %
- **Vergleich zum vorherigen Favoriten:** +1,01 Prozentpunkte Validation Accuracy und +1,93 Prozentpunkte Validation Macro-F1
- **Laufzeit:** 202,1 Sekunden
- **Entscheidung:** Die datenbasierte Normalisierung wird für die nächsten Modellvarianten beibehalten.
- **Testdaten:** Nicht verwendet.
- **Artefakte:** `models/runs/05_normalization/` und `results/runs/05_normalization/`

### Run 06: Horizontales Spiegeln – Durchführungsprotokoll

- **Datum:** 29.08.2026
- **Ziel:** Durch leichte, für frontale Gesichter plausible Variation im Training die Generalisierungsfähigkeit des normalisierten CNN verbessern.
- **Änderung:** Die Trainingsbilder wurden nach der Graustufen-Umwandlung mit Wahrscheinlichkeit 0,5 horizontal gespiegelt. Erst danach folgten Tensor-Umwandlung und dieselbe datenbasierte Normalisierung wie in Run 05. Der Validierungssplit erhielt keine Zufallstransformation und blieb damit ein fairer, konstanter Vergleich.
- **Unveränderte Einstellungen:** MPS, Seed 42, 15 maximale Epochen, Batchgröße 64, Lernrate 0,001, gleiche CNN-Architektur, keine Klassen-Gewichtung und gleicher stratifizierter 80/20-Split.
- **Bester Checkpoint:** Epoche 12 mit Validation Accuracy 58,13 %, Macro Precision 56,63 %, Macro Recall 53,96 % und Macro-F1 54,84 %.
- **Vergleich zu Run 05:** +1,25 Prozentpunkte Validation Accuracy und +2,28 Prozentpunkte Macro-F1. Damit verbessert sich nicht nur die Mehrheitsklassen-Accuracy, sondern auch die gleichgewichtete Klassenleistung.
- **Laufzeit:** 208,1 Sekunden.
- **Entscheidung:** Der bisher beste Validierungsstand wird als neuer Favorit festgehalten. Der Testsatz wurde nicht verwendet und bleibt für die finale, einmalige Endbewertung reserviert.
- **Artefakte:** `models/runs/06_augmentation_horizontal_flip/` und `results/runs/06_augmentation_horizontal_flip/`

### Run 07: Dropout p=0,30 – Durchführungsprotokoll

- **Datum:** 29.08.2026
- **Ziel:** Prüfen, ob zufälliges Deaktivieren von Neuronen nach der ersten voll verbundenen Schicht das Generalisieren verbessert.
- **Änderung:** `Dropout(p=0.30)` wurde als einzige neue Architekturkomponente nach der ersten linearen Schicht eingefügt. Training und Auswertung verwenden denselben Dropout-Parameter, wobei PyTorch Dropout in der Auswertung automatisch deaktiviert.
- **Unveränderte Einstellungen:** Normalisierung aus Trainingspixeln, horizontales Spiegeln mit Wahrscheinlichkeit 0,5 ausschließlich im Trainingssplit, MPS, Seed 42, 15 maximale Epochen, Batchgröße 64, Lernrate 0,001 und keine Klassen-Gewichtung.
- **Bester Checkpoint:** Epoche 12 mit Validation Accuracy 58,12 %, Macro Precision 57,43 %, Macro Recall 51,98 % und Macro-F1 53,16 %.
- **Vergleich zu Run 06:** Die Accuracy blieb nahezu unverändert (−0,02 Prozentpunkte), der Macro-F1 sank aber um 1,68 Prozentpunkte. Für die ungleich großen Emotionsklassen ist dies eine Verschlechterung.
- **Laufzeit:** 207,3 Sekunden.
- **Entscheidung:** Die Dropout-Variante p=0,30 wird verworfen. Das Favoritenmodell bleibt Run 06 ohne Dropout.
- **Testdaten:** Nicht verwendet.
- **Artefakte:** `models/runs/07_dropout_p030/` und `results/runs/07_dropout_p030/`

### Run 08: Dropout p=0,10 – Durchführungsprotokoll

- **Datum:** 29.08.2026
- **Ziel:** Die Dropout-Hypothese nach dem negativen Ergebnis von p=0,30 mit einer deutlich geringeren Wahrscheinlichkeit überprüfen.
- **Änderung:** Als einzige Änderung gegenüber Run 06 wurde `Dropout(p=0.10)` nach der ersten linearen Schicht eingesetzt.
- **Unveränderte Einstellungen:** Normalisierung aus Trainingspixeln, horizontales Spiegeln mit Wahrscheinlichkeit 0,5 nur im Trainingssplit, MPS, Seed 42, 15 maximale Epochen, Batchgröße 64, Lernrate 0,001 und keine Klassen-Gewichtung.
- **Bester Checkpoint:** Epoche 9 mit Validation Accuracy 57,91 %, Macro Precision 56,05 %, Macro Recall 52,21 % und Macro-F1 53,16 %.
- **Vergleich zu Run 06:** −0,23 Prozentpunkte Accuracy und −1,68 Prozentpunkte Macro-F1. Der Macro-F1 ist praktisch identisch mit Run 07 (Dropout p=0,30), aber deutlich schlechter als ohne Dropout.
- **Laufzeit:** 206,6 Sekunden.
- **Entscheidung:** Verworfen. Zwei getestete Dropout-Stärken liefern keinen Vorteil; Run 06 bleibt das Favoritenmodell.
- **Testdaten:** Nicht verwendet.
- **Artefakte:** `models/runs/08_dropout_p010/` und `results/runs/08_dropout_p010/`

### Run 09: Batch Normalization – Durchführungsprotokoll

- **Datum:** 30.08.2026
- **Ziel:** Die einfache CNN-Architektur durch Batch Normalization erweitern und den Effekt isoliert messen.
- **Änderung:** Nach jeder Convolution-Schicht wurde Batch Normalization eingefügt. Während des Trainings normalisiert sie die Zwischenwerte je Mini-Batch und lernt dabei stabile Mittelwerte und Standardabweichungen für die spätere Auswertung.
- **Unveränderte Einstellungen:** Kein Dropout, Normalisierung aus Trainingspixeln, horizontales Spiegeln mit Wahrscheinlichkeit 0,5 nur im Trainingssplit, MPS, Seed 42, 15 maximale Epochen, Batchgröße 64, Lernrate 0,001 und keine Klassen-Gewichtung.
- **Bester Checkpoint:** Epoche 12 mit Validation Accuracy 59,14 %, Macro Precision 57,02 %, Macro Recall 53,40 % und Macro-F1 54,67 %.
- **Vergleich zu Run 06:** +1,01 Prozentpunkte Accuracy, aber −0,17 Prozentpunkte Macro-F1. Der Unterschied im Macro-F1 ist klein; wegen der Klassenungleichheit wird er jedoch nicht zugunsten von Run 09 überinterpretiert.
- **Laufzeit:** 265,8 Sekunden.
- **Zwischenentscheidung:** Der einzelne Seed-42-Lauf genügte noch nicht für eine sichere Auswahl. Deshalb wurden die Konfigurationen in Run 10 und Run 11 mit Trainings-Seed 43 wiederholt.
- **Testdaten:** Nicht verwendet.
- **Artefakte:** `models/runs/09_batch_normalization/` und `results/runs/09_batch_normalization/`

### Run 10: Wiederholung von Run 06 mit Seed 43 – Durchführungsprotokoll

- **Datum:** 30.08.2026
- **Ziel:** Den Einfluss zufälliger Modellinitialisierung, Datenreihenfolge und Augmentation messen, ohne den Validation-Split zu verändern.
- **Änderung:** Das Trainingsskript trennt nun Trainings-Seed und Validation-Split-Seed. Der Split bleibt reproduzierbar auf Seed 42; für Training wurde Seed 43 verwendet.
- **Unveränderte Einstellungen:** Architektur ohne Batch Normalization, kein Dropout, Normalisierung aus Trainingspixeln, horizontales Spiegeln mit Wahrscheinlichkeit 0,5 nur im Trainingssplit, 15 maximale Epochen, Batchgröße 64, Lernrate 0,001, keine Klassen-Gewichtung und MPS.
- **Bester Checkpoint:** Epoche 12 mit Validation Accuracy 57,47 %, Macro Precision 54,75 %, Macro Recall 52,82 % und Macro-F1 53,46 %.
- **Laufzeit:** 318,2 Sekunden.
- **Einordnung:** Gegenüber dem Seed-42-Lauf derselben Konfiguration (Run 06) sank der Macro-F1 um 1,38 Prozentpunkte. Ein einzelner Trainingslauf ist daher keine ausreichende Grundlage für eine endgültige Architekturentscheidung.
- **Testdaten:** Nicht verwendet.
- **Artefakte:** `models/runs/10_repeat_run06_seed43/` und `results/runs/10_repeat_run06_seed43/`

### Run 11: Wiederholung von Run 09 mit Seed 43 – Durchführungsprotokoll

- **Datum:** 30.08.2026
- **Ziel:** Batch Normalization unter identischen Wiederholungsbedingungen direkt mit Run 10 vergleichen.
- **Änderung:** Gegenüber Run 10 ausschließlich Batch Normalization nach den drei Convolution-Schichten.
- **Unveränderte Einstellungen:** Trainings-Seed 43, Validation-Split-Seed 42, kein Dropout, Normalisierung aus Trainingspixeln, horizontales Spiegeln mit Wahrscheinlichkeit 0,5 nur im Trainingssplit, 15 maximale Epochen, Batchgröße 64, Lernrate 0,001, keine Klassen-Gewichtung und MPS.
- **Bester Checkpoint:** Epoche 12 mit Validation Accuracy 59,06 %, Macro Precision 57,60 %, Macro Recall 52,99 % und Macro-F1 54,17 %.
- **Laufzeit:** 384,5 Sekunden.
- **Vergleich zu Run 10:** +1,58 Prozentpunkte Accuracy und +0,71 Prozentpunkte Macro-F1.
- **Entscheidung über beide Seeds:** Ohne Batch Normalization beträgt der Mittelwert aus Run 06 und Run 10 57,80 % Accuracy und 54,15 % Macro-F1. Mit Batch Normalization beträgt er aus Run 09 und Run 11 59,10 % beziehungsweise 54,42 %. Batch Normalization zeigt damit einen konsistenten Accuracy-Vorteil und einen kleinen durchschnittlichen Macro-F1-Vorteil; diese Konfiguration wird für das finale Modell ausgewählt.
- **Testdaten:** Nicht verwendet.
- **Artefakte:** `models/runs/11_repeat_run09_seed43/` und `results/runs/11_repeat_run09_seed43/`

### Run 12: Finales Batch-Normalization-Modell – Durchführungsprotokoll

- **Datum:** 30.08.2026
- **Ziel:** Die ausgewählte Batch-Normalization-Konfiguration für die finale Demonstration mit sämtlichen Trainingsbildern trainieren und anschließend auf dem Testsplit bewerten.
- **Training:** Alle 28.709 Bilder des ursprünglichen Trainingsordners, 12 Epochen. Die Zahl 12 wurde vorab aus den besten Validierungs-Epochen der Batch-Normalization-Runs 09 und 11 abgeleitet. Für diesen finalen Lauf wurde kein Validation-Split mehr abgetrennt und keine weitere Modellwahl vorgenommen.
- **Konfiguration:** Batch Normalization nach jeder Convolution-Schicht, kein Dropout, Normalisierung mit Trainingspixel-Statistiken, horizontales Spiegeln mit Wahrscheinlichkeit 0,5 nur im Training, Batchgröße 64, Lernrate 0,001, Trainings-Seed 42 und MPS.
- **Trainingsergebnis:** Finale Train Accuracy 69,47 %, Laufzeit 217,1 Sekunden.
- **Testresultat:** Accuracy 59,21 %, Macro Precision 59,70 %, Macro Recall 55,07 % und Macro-F1 56,42 % auf 7.178 Testbildern.
- **Fehleranalyse:** Am besten erkannt werden `happy` (F1 79,79 %) und `surprise` (F1 74,70 %). Schwieriger bleiben `fear` (F1 42,54 %) und `angry` (F1 46,02 %). Besonders häufig wird `fear` als `sad` (267 Fälle) und `neutral` als `sad` (316 Fälle) vorhergesagt.
- **Vergleich zur Baseline-Testauswertung:** Gegenüber Run 02 steigt die Accuracy von 53,05 % auf 59,21 % und der Macro-F1 von 45,79 % auf 56,42 %.
- **Entscheidung:** Dieses Modell wird in der geplanten Streamlit-Demo verwendet. Es ist der Endstand der Modelloptimierung; folgende Arbeitsschritte ändern die Modellkonfiguration nicht mehr.
- **Artefakte:** `models/runs/12_final_batch_normalization/` und `results/runs/12_final_batch_normalization/`

### Problem: Inkonsistente Vorverarbeitung bei der ersten Auswertung

- **Symptom:** Die erste externe Validation-Auswertung des normalisierten Modells ergab nur 38,30 % Accuracy und stand damit im Widerspruch zur während des Trainings gemessenen Accuracy von 56,88 %.
- **Ursache:** `src/evaluate_model.py` nutzte zunächst keine Normalisierung, während das Modell mit normalisierten Bildern trainiert worden war.
- **Lösung:** Die Auswertung akzeptiert jetzt die Option `--normalization train_statistics` und verwendet dann exakt dieselben Werte wie das Trainingsskript.
- **Verifizierung:** Nach der Korrektur reproduzierte die Auswertung 56,88 % Validation Accuracy. Die falsche Zwischenmessung wird nicht als Experimentergebnis verwendet.
- **Konsequenz:** Für jedes zukünftige Modell wird die verwendete Vorverarbeitung in Training und Evaluation explizit als Teil der Experimentkonfiguration dokumentiert.

### Einschränkung: Testsplit bereits in der frühen Baseline genutzt

- **Ausgangslage:** Run 02 wurde früh im Projekt einmal auf dem Testsplit ausgewertet, um die reproduzierbare MPS-Baseline einzuordnen.
- **Konsequenz:** Der Testsplit war nicht über den gesamten Projektverlauf strikt unangetastet. Die späteren Konfigurationsentscheidungen für Normalisierung, Datenaugmentation, Dropout und Batch Normalization wurden jedoch anhand des Validierungssplits und der Seed-Wiederholungen getroffen, nicht anhand der finalen Testmetriken.
- **Umgang:** Run 12 ist die abschließende Testevaluation der ausgewählten Konfiguration. Weitere Modelloptimierungen anhand der Testwerte finden nicht statt.
- **Bedeutung für den Bericht:** Die frühe Baseline-Testauswertung und diese Einschränkung werden transparent erwähnt; die finale Testmessung ist daher als abschließende Bewertung des ausgewählten Modells, nicht als vollständig einmalig reservierter Hold-out-Test über das gesamte Projekt, einzuordnen.

### Fehleranalyse der Confusion Matrix

Die Confusion Matrix des damaligen Favoriten Run 04 wurde auf dem Validation-Split analysiert (`results/runs/04_baseline_15_epochs/04_baseline_15_epochs_validation_confusion_matrix.png`). Die Zeilen zeigen die tatsächliche, die Spalten die vorhergesagte Emotion; Werte auf der Diagonalen sind korrekte Klassifikationen.

- **Gut erkennbare Emotionen:** `happy` (1.120 von 1.443 korrekt) und `surprise` (434 von 634 korrekt).
- **Schwierigste Emotionen:** `disgust` (21 von 87 korrekt) und `fear` (200 von 820 korrekt).
- **Wichtige Verwechslungen:** `fear` wird häufig als `sad` (184 Fälle) oder `neutral` (143) vorhergesagt. `sad` wird häufig mit `neutral` (215) verwechselt; `neutral` wiederum oft mit `sad` (182).
- **Interpretation:** Sichtbar ähnliche, weniger ausgeprägte negative bzw. neutrale Gesichtsausdrücke sind für die einfache Baseline schwerer zu unterscheiden als klar positive oder überraschte Ausdrücke.
- **Konsequenz:** Das nächste Experiment soll durch leichte Datenaugmentation die Generalisierungsfähigkeit verbessern. Die Wirkung wird insbesondere für `fear`, `sad`, `neutral` und `disgust` anhand des Validation Macro-F1 geprüft.

## Mac-Setup (29.08.2026)

- Projektpfad: `/Users/fabianlinder/Projects/University/Computer_Vision/FacialEmotionRecognition`
- Python: 3.14.0
- Virtuelle Umgebung: `.venv/`
- Installierte Kernpakete: PyTorch 2.13.0, Torchvision 0.28.0, Pandas, NumPy, Matplotlib, scikit-learn, Jupyter und Streamlit
- Apple-GPU-Test: MPS ist eingebaut und verfügbar

Die frühere Windows-`.venv` wurde entfernt und durch die lokale Mac-Umgebung ersetzt.

## Probleme und technische Entscheidungen

### Wechsel von Windows auf Mac

- **Symptom / Ausgangslage:** Auf dem bisherigen Windows-Rechner stand keine NVIDIA-GPU für CUDA-beschleunigtes PyTorch-Training zur Verfügung.
- **Entscheidung:** Das Projekt wurde auf einen Mac mit Apple Silicon übertragen und dort lokal unter `~/Projects/University/Computer_Vision/FacialEmotionRecognition` eingerichtet.
- **Technische Folge:** Die Windows-virtuelle Umgebung war nicht mit macOS kompatibel und wurde durch eine neue `.venv` mit Python 3.14 ersetzt.
- **Lösung:** PyTorch wurde für macOS installiert; die Apple-GPU-Schnittstelle MPS wurde erfolgreich geprüft. Das Trainingsskript priorisiert nun `mps`, anschließend `cuda` und zuletzt `cpu`.
- **Auswirkung auf das Projekt:** Kommende Trainingsläufe können die Apple-GPU nutzen. Ergebnisse werden weiterhin mit Gerät, Python-/Paketversionen und Einstellungen protokolliert, damit sie trotz Plattformwechsel nachvollziehbar bleiben.

## Geräteauswahl beim Training

`src/train_baseline.py` nutzt nun diese Priorität:

1. Apple-GPU über `mps` auf diesem Mac
2. NVIDIA-GPU über `cuda`, falls verfügbar
3. CPU als Fallback

Dadurch sollte beim Start des Trainings `Verwendetes Gerät: mps` erscheinen.

## Reproduzierbare Befehle

Im Projektordner:

```bash
source .venv/bin/activate
python src/analyze_dataset.py
python src/visualize_dataset.py
python src/compute_data_statistics.py
python src/train_baseline.py
python src/evaluate_model.py --experiment-name 02_baseline_mps --split test
python src/evaluate_model.py --experiment-name 05_normalization --split validation --normalization train_statistics
python src/train_baseline.py --experiment-name 06_augmentation_horizontal_flip --epochs 15 --normalization train_statistics --augmentation horizontal_flip
python src/evaluate_model.py --experiment-name 06_augmentation_horizontal_flip --split validation --normalization train_statistics
python src/train_baseline.py --experiment-name 07_dropout_p030 --epochs 15 --normalization train_statistics --augmentation horizontal_flip --dropout-probability 0.30
python src/evaluate_model.py --experiment-name 07_dropout_p030 --split validation --normalization train_statistics --dropout-probability 0.30
python src/train_baseline.py --experiment-name 08_dropout_p010 --epochs 15 --normalization train_statistics --augmentation horizontal_flip --dropout-probability 0.10
python src/evaluate_model.py --experiment-name 08_dropout_p010 --split validation --normalization train_statistics --dropout-probability 0.10
python src/train_baseline.py --experiment-name 09_batch_normalization --epochs 15 --normalization train_statistics --augmentation horizontal_flip --batch-normalization
python src/evaluate_model.py --experiment-name 09_batch_normalization --split validation --normalization train_statistics --batch-normalization
python src/train_baseline.py --experiment-name 10_repeat_run06_seed43 --epochs 15 --normalization train_statistics --augmentation horizontal_flip --training-seed 43
python src/evaluate_model.py --experiment-name 10_repeat_run06_seed43 --split validation --normalization train_statistics
python src/train_baseline.py --experiment-name 11_repeat_run09_seed43 --epochs 15 --normalization train_statistics --augmentation horizontal_flip --batch-normalization --training-seed 43
python src/evaluate_model.py --experiment-name 11_repeat_run09_seed43 --split validation --normalization train_statistics --batch-normalization
python src/train_baseline.py --experiment-name 12_final_batch_normalization --epochs 12 --normalization train_statistics --augmentation horizontal_flip --batch-normalization --training-seed 42 --use-all-training-data
python src/evaluate_model.py --experiment-name 12_final_batch_normalization --split test --normalization train_statistics --batch-normalization
```

## Nächste Schritte

1. Die Streamlit-Demo mit Beispielbildern und mindestens einem selbst bereitgestellten Bild prüfen.
2. Aus den dokumentierten Ergebnissen Abbildungen, Modellvergleich, Fehleranalyse, Limitationen und Methodik für Projektbericht, Präsentation und Demo-Video zusammenstellen.

### Webanwendung: Streamlit-Demo (19.09.2026)

- **Ziel:** Den verpflichtenden Anwendungsteil als kleine, nachvollziehbare Demo umsetzen, ohne die bereits ausgewählte Modellkonfiguration oder Testdaten zu verändern.
- **Implementierung:** `app/app.py` lädt das finale Modell aus Run 12 mit Batch Normalization. Nutzende können ein JPG- oder PNG-Bild hochladen; die App wandelt es in ein 48 × 48 Pixel großes Graustufenbild um und normalisiert mit den ausschließlich aus dem Trainingssplit ermittelten Werten (Mittelwert 0,507739; Standardabweichung 0,255078).
- **Anzeige:** Bildvorschau, wahrscheinlichste der sieben Klassen, höchste Modellwahrscheinlichkeit, Balkendiagramm und Tabelle der vollständigen Wahrscheinlichkeitsverteilung.
- **Transparenz:** Die App weist darauf hin, dass die Ausgabe keine psychologische oder medizinische Diagnose ist, nur berechtigt bereitgestellte Bilder verwendet werden dürfen und Abweichungen vom FER-2013-Bildformat die Vorhersage beeinträchtigen können.
- **Modell und Daten:** Es werden ausschließlich die gespeicherten Gewichte `models/runs/12_final_batch_normalization/12_final_batch_normalization_best.pth` verwendet. Die App trainiert nicht und greift nicht auf den Testsplit zu.
- **Technische Prüfung:** `app/app.py` wurde syntaktisch geprüft und lokal über Streamlit gestartet; der lokale Gesundheitscheck antwortete erfolgreich. Zusätzlich wurde die Inferenzkette mit einem Testbild geprüft: Die Eingabe hat die erwartete Form 1 × 1 × 48 × 48, die sieben Softmax-Wahrscheinlichkeiten summieren sich zu 1,000000 und das Modell gab eine gültige Klasse zurück. Dies war ausschließlich ein Funktionstest der Anwendung, keine erneute Evaluation und keine Modelloptimierung.
- **Darstellungsprüfung:** Ein End-to-End-Test mit einem Bild der Testklasse `happy` führte in der Oberfläche zur Vorhersage `glücklich` mit 99,8 % Modellwahrscheinlichkeit. Die Bildvorschau wurde anschließend auf 320 Pixel Breite begrenzt, damit Vorhersage und Wahrscheinlichkeitsdiagramm gemeinsam in einem kompakten, für Bericht und Präsentation geeigneten Screenshot sichtbar sind.
- **Kompatibilität:** Eine Streamlit-Hinweismeldung zur künftig entfernten Option `use_container_width` in der Ergebnistabelle wurde durch die aktuelle Einstellung `width="stretch"` ersetzt. Die Vorhersagelogik und Darstellung der Metriken bleiben unverändert.
- **Demo-Video-Entwurf:** Für die spätere Abgabe wurde `results/app_demo/demo_video_emotionserkennung_draft.mp4` erstellt. Das Video ist 54 Sekunden lang, hat 1.920 × 1.080 Pixel, 25 fps und H.264-Kodierung. Es zeigt eine kurze Einordnung von Aufgabe, Datensatz und finalem Modell, anschließend drei echte App-Screenshots (`happy`, `fear`, `disgust`) und eine abschließende Grenzenreflexion. Das Video enthält bewusst keine künstliche Stimme oder Musik; für die finale Abgabe kann eine eigene, gesprochene Erklärung ergänzt werden.
- **Reproduzierbarkeit des Videoexports:** Für die lokale MP4-Kodierung wurde `imageio-ffmpeg` in Version 0.6.0 ausschließlich in der vorhandenen `.venv` installiert. Die Streamlit-App, das Modell und die Modellmetriken sind davon unabhängig und unverändert.
- **Qualitativer App-Test:** Die vollständige Oberfläche wurde am 19.09.2026 mit drei einzelnen Bildern aus dem vorhandenen Testordner bedient. Das Bild der Klasse `happy` wurde als `glücklich` mit 99,8 % Modellwahrscheinlichkeit, das Bild der Klasse `fear` als `Angst` mit 61,3 % erkannt. Ein Bild der Klasse `disgust` wurde als `traurig` mit 63,7 % vorhergesagt. Diese drei Einzelvorhersagen sind ein Funktionstest der Upload- und Anzeigeoberfläche, keine neue quantitative Evaluation und wurden nicht zur Modelländerung genutzt. Sie veranschaulichen zugleich die bekannte Schwierigkeit der Minderheitsklasse `disgust`.
- **Screenshots:** Kompakte Screenshots der drei Durchläufe liegen unter `results/app_demo/app_test_happy.png`, `results/app_demo/app_test_fear.png` und `results/app_demo/app_test_disgust.png`. Der `happy`-Screenshot eignet sich für die Präsentation der vorgesehenen Anwendung; der `disgust`-Screenshot kann bei Bedarf als transparentes Beispiel einer Modellgrenze verwendet werden.
- **Nächster Schritt:** Die App zusätzlich mit mindestens einem eigenen, zulässig bereitgestellten Bild testen und anschließend die passenden Screenshots für Bericht, Präsentation und Demo-Video auswählen.

## Aufgabenbezug und Abgabeplanung

Die bisherige Modellarbeit erfüllt die Teile Datenanalyse, CNN-Implementierung, Training, Validation, datenbasierte Normalisierung, Datenaugmentation sowie Architektur- und Wiederholungsversuche mit zwei Trainings-Seeds. Die Batch-Normalization-Konfiguration wurde anhand der Mittelwerte ausgewählt, auf allen Trainingsbildern final trainiert und auf dem Testsplit bewertet. Die Streamlit-Webanwendung ist implementiert und mit drei vorhandenen Bildern funktional geprüft; Screenshots und ein 54-sekündiger Demo-Video-Entwurf liegen vor. Offen bleiben der Test mit einem eigenen, zulässig bereitgestellten Bild, die finale Präsentation und das finale Demo-Video mit Cloud-Link sowie die Aufbereitung für den Bericht.

## Endabgabe-Checkliste

- [x] Projektziel und Klassen beschrieben
- [x] Datensatzgröße und Klassenverteilung dokumentiert
- [x] Baseline-Methode und bisheriges Validation-Ergebnis dokumentiert
- [x] Reproduzierbare Mac-Umgebung und Startbefehle dokumentiert
- [ ] Datenquelle, Lizenz und gegebenenfalls Zitierweise des Datensatzes ergänzen
- [x] Finales Evaluationsprotokoll mit Test-Accuracy, Macro-F1, Precision, Recall und Confusion Matrix ergänzt
- [x] Vergleich aller relevanten Modellvarianten und Hyperparameter dokumentiert
- [x] Interpretation der Fehlerbilder und der Klassenungleichgewichte ergänzt
- [ ] Limitationen, ethische Aspekte und mögliche Verzerrungen ergänzen
- [ ] Finale Ergebnisse, Abbildungen und Quellenverzeichnis für die Abgabe zusammenstellen


### Abgabeplanung: Bestandsprüfung (24.10.2026)

- **Pflichtbestandteile:** Projektplan, Webanwendung, Bericht, Präsentation und Demo-Video (1, 6, 7, 8).
- **Prüfung:** Projektlog, App-Code und vorhandene Ergebnisdateien gesichtet. Keine neuen Trainingsläufe oder Funktionstests durchgeführt.
- **Ergebnis:** Der frühere Planungsabsatz bezeichnete die Webanwendung noch als offen, obwohl Implementierung und Funktionstests bereits dokumentiert waren; der Status wurde korrigiert.
- **Empfohlene Reihenfolge:** Eigenes zulässig bereitgestelltes Gesichtsbild in der App prüfen; Abgabevorgaben abgleichen und Datenquelle/Lizenz/Zitate klären; Bericht mit Experimentvergleich, finaler Evaluation und Limitationen fertigstellen; Präsentation und Demo-Video finalisieren; Cloud-Link und vollständiges Abgabepaket prüfen.
- **Abgrenzung:** Run 12 bleibt der dokumentierte finale Modellstand. Diese Planung ist eine Empfehlung, keine neue Modellentscheidung oder Bestätigung einer fertigen Abgabe.


### Berichtsgliederung und Schreibplan (24.10.2026)

- **Pflichtbestandteile:** Projektplanung und vollständige Dokumentation (1 und 7).
- **Ergebnis:** `docs/report_outline.md` als Arbeitsentwurf mit sieben Hauptkapiteln, Leitfragen, vorhandenen Ergebnissen, Abbildungsvorschlägen, Quellenlücken und Schreibreihenfolge erstellt. Deutsche Überschriften orientieren sich an den vorhandenen Projektnotizen; Sprache und formale Prüfungsanforderungen sind noch zu bestätigen.
- **Methodische Präzisierung:** Die Normalisierungsstatistiken wurden aus allen 28.709 Bildern des ursprünglichen Trainingsordners berechnet. Der spätere Validierungsanteil war darin enthalten. Die frühere Aussage, es entstehe keine Informationsübertragung aus Validation, ist daher zu weitgehend; korrekt ist der Ausschluss der Testbilder. Im Bericht wird dieser Umfang transparent dargestellt. Keine Neuberechnung oder Änderung der Modelle vorgenommen.
- **Präzisierung der Modellwahl:** Das Trainingsskript speichert den besten Checkpoint anhand der Validation Accuracy. Die dokumentierte Bewertung der Konfigurationen berücksichtigt zusätzlich Macro-F1 und die Seed-Wiederholungen. Diese beiden Entscheidungen werden im Schreibplan unterschieden.
- **Nächster Schreibschritt:** Abschnitt 3.1 zu Datensatz, Klassenverteilung und Konsequenzen für die Metriken verfassen; Datenquelle und Lizenz zunächst als offene Quellenprüfung markieren.


### Schreibplan an frühere Leitfadensauswertung angepasst (24.10.2026)

- Nutzer bestätigt Deutsch und verweist auf den Leitfaden in einem anderen Chat. Im Chat „Projektwahl und Umsetzungsplan“ wurden 7–10 Seiten Textteil, Einleitung 10–15 %, Hauptteil 70–80 % und Fazit 10–15 % sowie die Bewertungsgewichte wiedergefunden. Das Original-PDF war über den Abruf nicht zugänglich; der Schreibplan kennzeichnet die frühere Auswertung als Quelle und die ausstehende Originalprüfung.
- `docs/report_outline.md` auf acht Kapitel mit insgesamt zehn geplanten Textseiten angepasst (1,25 Einleitung, 7,5 Hauptteil, 1,25 Fazit). Grundlagen bleiben knapp, Durchführung und Reflexion erhalten ausreichend Raum.
- Die frühere Präferenz für selbst formulierte Berichtstexte mit Unterstützung durch Stichpunkte und Feedback wurde übernommen. Früher geplantes Transfer Learning und systematische Robustheitstests werden nicht als tatsächlich durchgeführte Arbeiten dargestellt.


### Berichtsentwurf: Baseline und zeitliche Gliederung (25.10.2026)

- Abschnitte 3.2/3.3 beschreiben die ursprüngliche Datenvorbereitung und Baseline. Auf Wunsch des Nutzers werden die später eingeführte Standardisierung und das horizontale Spiegeln ausführlich erst in Kapitel 4 behandelt, um Wiederholungen zu vermeiden und die Entwicklung zeitlich nachvollziehbar zu machen.
- Für den Formulierungsvorschlag zu 3.3 wurden Modellcode und Trainingseinstellungen geprüft: drei Faltungsblöcke mit 32/64/128 Filtern, 3×3-Kernen, ReLU und 2×2-Max-Pooling, anschließend 128 verborgene Einheiten und sieben Ausgaben; Baseline mit fünf Epochen, Batchgröße 64, Adam und Lernrate 0,001. Keine neuen Experimente durchgeführt.

### Eigene Bilder für Demo vorbereitet (08.11.2026)

- Zwei vom Nutzer bereitgestellte Fotos als quadratische Gesichtsausschnitte unter `results/app_demo/eigene_bilder/` gespeichert und visuell geprüft (500 × 500 und 240 × 240 Pixel).
- Ausschließlich zugeschnitten, Originaldateien unverändert. Noch keine Modellvorhersage oder Bewertung dieser Bilder durchgeführt.

### KI-bearbeitete Demo-Bilder (08.11.2026)

- Nutzer berichtet für beide eigenen Gesichtsausschnitte Vorhersagen Angst bzw. Traurigkeit; Zuordnung zum einzelnen Bild und Wahrscheinlichkeiten nicht gesichert.
- Auf Nutzerwunsch zwei KI-bearbeitete Varianten erzeugt: engere Gesichtsausschnitte, angeglichene Beleuchtung und Ausrichtung. Generative Bearbeitung kann Gesichtsdetails verändern; keine rein geometrische Vorverarbeitung. Dateien in `results/app_demo/eigene_bilder/ki_bearbeitet/`.
- Originale und ursprüngliche Ausschnitte erhalten. Die Varianten sind als KI-bearbeitet zu kennzeichnen und keine unabhängigen Original-Testbilder. Verbesserte Erkennung wurde nicht geprüft oder bestätigt.


### Repository-Vorbereitung (29.11.2026)

- Pflichtbestandteil 7: Code und Ergebnisse für ein privates GitHub-Repository vorbereitet. README mit Startanleitung und installierte direkte Abhängigkeiten ergänzt.
- Irreführende Beschreibung eines unberührten Testsplits im Evaluationsskript korrigiert; Modell und Trainingslogik unverändert.
- Upload-Ausschlüsse auf persönliche Fotos, KI-bearbeitete Varianten, Videos, lokale Konfiguration und Datensatzbilder erweitert. Finale Modellgewichte und kleine experimentelle Ergebnisse werden mitgeführt.
- Sachliche KI-Nutzungshinweise bleiben erhalten; keine Aussage über eine automatische Erkennbarkeit von Urheberschaft getroffen.
- Bei der Codeprüfung bestätigt: Die inverse Klassengewichtung verwendet Häufigkeiten aus dem gesamten ursprünglichen Trainingsordner, einschließlich des späteren Validierungsanteils. Dies ist eine zusätzliche methodische Einschränkung der historischen Auswertung; keine nachträgliche Änderung der Versuche vorgenommen.
- Prüfung: Python-Syntax erfolgreich; finale Modellgewichte auf CPU geladen, Ausgabeform 1 × 7 mit endlichen Werten geprüft. Musterbezogene Geheimnisprüfung ohne Treffer. 77 vorbereitete Dateien vor Ergänzung von `.gitattributes`, insgesamt 5,33 MB. Zeilenenden in Python/CSV vereinheitlicht, Messwerte unverändert. GitHub-Anmeldung steht noch aus.
- GitHub-Anmeldung erfolgreich; privates Repository `https://github.com/F2A4/facial-emotion-recognition` erstellt und den initialen Commit auf `main` hochgeladen. Die lokale Installation verwendet Git aus den Command Line Tools, da der Standard-Git-Aufruf durch die ausstehende Xcode-Lizenzbestätigung blockiert wird.
