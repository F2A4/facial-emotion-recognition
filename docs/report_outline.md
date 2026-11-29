# Schreibplan für den Projektbericht

Stand: 24.10.2026. Deutscher Schreibplan auf Basis des Projektlogs, des Codes und der früheren Leitfadensauswertung im Chat „Projektwahl und Umsetzungsplan“ (6a92dc5e-a654-83eb-874b-9f031490bca3). Dort dokumentiert: Bachelor-Projektbericht mit 7–10 Seiten Textteil; Einleitung ca. 10–15 %, Hauptteil ca. 70–80 %, Fazit ca. 10–15 %. Das Original-PDF war beim aktuellen Chatabruf nicht verfügbar; die Angaben wurden aus der früheren Auswertung übernommen, nicht erneut am PDF verifiziert. Weitere Formalia bleiben am Original zu prüfen.

Arbeitsweise: Stichpunkte und Argumentationsgerüste; der endgültige Bericht wird vom Nutzer selbst formuliert. Keine Übernahme von Texten oder Inhalten aus der Referenzarbeit des Freundes.

## Seitenplan: Ziel 10 Seiten Textteil

| Kapitel | Seitenbudget |
| --- | ---: |
| 1. Einleitung und Zielsetzung | 1,25 |
| 2. Fachliche Grundlagen | 0,5 |
| 3. Daten und methodisches Vorgehen | 1,5 |
| 4. Durchführung und Modelloptimierung | 2 |
| 5. Finale Evaluation und Fehleranalyse | 1,5 |
| 6. Webanwendung und praktische Erprobung | 1 |
| 7. Diskussion und Reflexion | 1 |
| 8. Fazit und Ausblick | 1,25 |
| **Gesamt** | **10** |

Dies ist unsere geplante Aufteilung, keine vorgeschriebene Kapitelstruktur. Einleitung 12,5 %, Hauptteil (Kapitel 2–7) 75 %, Fazit 12,5 %. Abbildungen und Tabellen bei der Platzplanung berücksichtigen; genaue Zählregeln am Originalleitfaden prüfen. Unterpunkte im Schreibplan sind inhaltliche Hilfen und müssen nicht alle eigene Überschriften im Bericht werden.

Die frühere Auswertung nennt folgende Bewertung: Prozess 25 %, Qualität/Reflexion 25 %, Transfer 15 %, Kreativität 15 %, Ressourcen 10 %, Dokumentation 10 %. Deshalb Entscheidungen und Fehleranalyse sichtbar machen. Theorie unmittelbar mit ihrer Anwendung verbinden; Hardware, Zeitbedarf und Werkzeugwahl knapp begründen. Den tatsächlichen Projektumfang beschreiben: Das früher geplante ResNet18 und systematische Bildstörungstests wurden im dokumentierten Endstand nicht umgesetzt.

## Arbeitstitel

**Entwicklung und Evaluation eines CNN-basierten Systems zur Klassifikation von Gesichtsausdrücken für soziale Anwendungen**

Im Text zwischen sichtbarem Gesichtsausdruck, Datensatzlabel und tatsächlichem emotionalem Zustand unterscheiden. Das System klassifiziert Bilder in sieben vorgegebene Kategorien; die tatsächlichen Gefühle einer Person wurden nicht überprüft.

## Leitgedanke des Berichts

Aus einer einfachen CNN-Baseline wurde durch dokumentierte Vergleichsexperimente ein finales Modell entwickelt und in einer Webanwendung demonstriert. Der Bericht zeigt die Verbesserungen ebenso wie die Grenzen des Systems und beantwortet die drei vorhandenen Forschungsfragen.

## 1. Einleitung und Zielsetzung — 1,25 Seiten

### 1.1 Problemstellung und Anwendungskontext
- Erklären, welche Aufgabe die bildbasierte Klassifikation von Gesichtsausdrücken erfüllt und warum sie für die Aufgabenstellung relevant ist.
- Einen konkreten sozialen Demonstrationskontext beschreiben, beispielsweise eine freiwillige Anwendung zur Veranschaulichung maschineller Bildinterpretation. Dies als vorgeschlagenes Szenario kennzeichnen, nicht als bereits untersuchten Einsatz.
- Abgrenzen: keine Diagnose, keine verlässliche Ermittlung innerer Gefühle und keine validierte Grundlage für Entscheidungen über Personen.

### 1.2 Ziele und Forschungsfragen
Die vorhandenen Fragen sinngemäß übernehmen:
1. Welche Leistung erreicht das CNN auf FER-2013, gemessen an Accuracy und Macro-F1?
2. Welche untersuchten Veränderungen verbessern die Validierungsleistung?
3. Wie lässt sich das Modell in einer verständlichen, datenschutzbewussten Webanwendung demonstrieren?

### 1.3 Projektumfang und Vorgehensplan
Die Phasen Datenanalyse → Baseline → kontrollierte Experimente → finale Evaluation → Webanwendung → Dokumentation beschreiben. Einen rückblickend rekonstruierten Ablauf nicht als vorab festgelegten Zeitplan darstellen.

**Schreibziel:** Nach diesem Kapitel sind Aufgabe, Erfolgskriterien und Grenzen des Vorhabens klar.

## 2. Fachliche Grundlagen — 0,5 Seiten

- CNN-Grundprinzip: Convolution, ReLU, Pooling und Klassifikationsschichten; nur so ausführlich, wie für das eigene Modell nötig.
- Unterschied zwischen Training, Validation und Test sowie Bedeutung von Overfitting.
- Zweck von Normalisierung, Datenaugmentation, Dropout und Batch Normalization.
- Accuracy, Precision, Recall und F1 erklären; begründen, warum Macro-F1 bei ungleichen Klassengrößen zusätzlich benötigt wird.

**Quellenbedarf:** Fachliche Aussagen mit geprüften wissenschaftlichen oder offiziellen Quellen belegen. Quellen sind noch zu recherchieren; keine ungeprüften Literaturangaben übernehmen.

## 3. Daten und methodisches Vorgehen — 1,5 Seiten

### 3.1 Datensatz und Datenanalyse
- FER-2013, sieben Klassen, 35.887 Bilder: 28.709 im ursprünglichen Trainingsordner und 7.178 im Testordner.
- Tatsächlich verwendete Bezugsquelle, Version bzw. Aufbereitung, Lizenz und Zitierweise ergänzen. Nicht ohne Prüfung behaupten, dass die Ordneraufteilung exakt dem ursprünglichen Benchmark-Protokoll entspricht.
- Klassenungleichgewicht erklären: beispielsweise 436 Trainingsbilder für `disgust` gegenüber 7.215 für `happy`.
- Vorhandene Klassenverteilung und Beispielbilder verwenden; Herkunft und zulässige Verwendung der Abbildungen prüfen.

### 3.2 Aufteilung und Vorverarbeitung

**Aktualisierte Schreibentscheidung (25.10.2026):** Hier nur zusätzliche Trainings-/Validierungsaufteilung und ursprüngliche Skalierung beschreiben. Die folgenden Detailnotizen zu Standardisierung und Spiegelung werden ausführlich in Kapitel 4 verwendet.
- Stratifizierter 80/20-Split des ursprünglichen Trainingsordners; Split-Seed 42. Training und Validation vom externen Testordner unterscheiden.
- Graustufen, 48 × 48 Pixel, Tensorwerte und Normalisierung erläutern.
- Mittelwert 0,507739 und Standardabweichung 0,255078 stammen aus allen 28.709 Bildern des ursprünglichen Trainingsordners. Damit ist der spätere Validierungsanteil enthalten; Testbilder sind ausgeschlossen. Diese methodische Einschränkung transparent benennen.
- Horizontales Spiegeln mit Wahrscheinlichkeit 0,5 ausschließlich während des Trainings erklären.

### 3.3 Baseline und Trainingsverfahren
- Drei Convolution-Blöcke mit 32, 64 und 128 Kanälen, ReLU, Max-Pooling und zwei linearen Schichten beschreiben.
- Cross-Entropy, Adam, Lernrate 0,001, Batchgröße 64 und zunächst fünf Epochen nennen.
- Run 02 als nachvollziehbaren Hauptvergleich verwenden; Run 01 höchstens als historisches Vorstadium erwähnen.
- Checkpoint-Auswahl anhand der höchsten Validation Accuracy von der späteren Konfigurationsbewertung mit Accuracy und Macro-F1 unterscheiden.
- Umgebung, Seeds und relevante Softwareversionen knapp dokumentieren; Befehle in den Anhang verschieben.

**Abbildungen:** Klassenverteilung, Beispielbilder, übersichtliches Architektur- oder Ablaufdiagramm.

## 4. Durchführung und Modelloptimierung — 2 Seiten

Jeden Versuch nach demselben Muster beschreiben: **Motivation → veränderte Einstellung → Ergebnis → Entscheidung**. Ergebnisse dürfen auch negativ sein; allgemeine Aussagen über die grundsätzliche Wirksamkeit einer Methode lassen sich daraus nicht ableiten.

### 4.1 Baseline und erste Verbesserungen
- Run 02: reproduzierbare Baseline.
- Run 03: inverse Klassengewichtung; schwächeres Gesamtergebnis, deshalb nicht übernommen.
- Run 04: 15 statt fünf maximale Epochen; bester Checkpoint statt letzter Epoche.
- Runs 05 und 06: Normalisierung und anschließend horizontales Spiegeln.

### 4.2 Architekturversuche und Wiederholungen
- Runs 07/08: Dropout 0,30 und 0,10; kein Vorteil im beobachteten Macro-F1.
- Run 09: Batch Normalization; bessere Accuracy, zunächst kein klarer Macro-F1-Vorteil.
- Runs 10/11: Wiederholung mit Trainings-Seed 43 bei unverändertem Split.
- Auswahl begründen: mittlere Validation Accuracy 59,10 % und Macro-F1 54,42 % mit Batch Normalization gegenüber 57,80 % und 54,15 % ohne. Den kleinen Macro-F1-Abstand und nur zwei Seeds ausdrücklich berücksichtigen; keine statistische Signifikanz behaupten.

### 4.3 Finales Training und technische Probleme
- Run 12 auf allen 28.709 Trainingsbildern; zwölf Epochen vorab aus Runs 09/11 abgeleitet; keine weitere Checkpoint-Auswahl auf Validation.
- Das Problem unterschiedlicher Vorverarbeitung in Training und Evaluation erklären: Symptom, Ursache, Korrektur und Bedeutung. Die fehlerhafte Zwischenmessung nicht als gültiges Modellresultat darstellen.

**Darstellung:** Eine kompakte Tabelle der Validierungsexperimente und eine passende Lernkurve. Ausführliche Run-Protokolle gehören in den Anhang.

## 5. Finale Evaluation und Fehleranalyse — 1,5 Seiten

- Testprotokoll und 7.178 Testbilder beschreiben; von den Validierungsexperimenten getrennt halten.
- Run 12: Accuracy 59,21 %, Macro Precision 59,70 %, Macro Recall 55,07 %, Macro-F1 56,42 %.
- Vergleich zu Run 02: 53,05 % Accuracy und 45,79 % Macro-F1; Verbesserung um 6,16 bzw. 10,63 Prozentpunkte.
- Finale Confusion Matrix und klassenweise Ergebnisse interpretieren: `happy` und `surprise` stärker, `fear` und `angry` schwächer. Konkrete Verwechslungen anhand der gespeicherten Zahlen zeigen.
- Offenlegen, dass Run 02 bereits früh auf dem Testsplit ausgewertet wurde. Spätere Auswahl erfolgte über Validation; dennoch war der Testsplit über den Gesamtverlauf nicht vollständig unberührt.

**Schreibziel:** Messergebnisse präsentieren und ihre Bedeutung erklären, ohne eine Übertragbarkeit auf beliebige Alltagsbilder zu behaupten.

## 6. Webanwendung und praktische Erprobung — 1 Seite

- Nutzerablauf: JPG/PNG auswählen → Bild vorverarbeiten → finales Modell ausführen → Klasse und Wahrscheinlichkeitsverteilung anzeigen.
- Modell aus Run 12 und identische Normalisierung erklären. Die App skaliert das bereitgestellte Bild; keine automatische Gesichtserkennung oder Gesichtslokalisierung behaupten.
- Oberfläche mit einem aussagekräftigen Screenshot erläutern.
- Dokumentierte Funktionstests: `happy` korrekt, `fear` korrekt, `disgust` als `sad` vorhergesagt. Diese Einzelbeispiele sind keine zusätzliche Genauigkeitsmessung.
- Noch offenen Test mit einem eigenen zulässig bereitgestellten Bild durchführen und erst danach beschreiben.
- Modellwahrscheinlichkeit nicht als bewiesene Wahrscheinlichkeit des tatsächlichen Gefühls interpretieren.
- Hinweise zu berechtigt verwendeten Bildern, lokaler Demonstration und Grenzen erläutern. Aussagen zu Speicherung oder Löschung nur nach Prüfung des tatsächlichen Verhaltens treffen.

## 7. Diskussion und Reflexion — 1 Seite

### 7.1 Grenzen und verantwortungsvoller Einsatz
- Unausgewogene Klassen, niedrige Bildauflösung, mögliche Labelunsicherheit und Unterschiede zu eigenen Bildern diskutieren; externe Erklärungen mit Quellen belegen.
- Keine demografische Fairnessprüfung durchgeführt: mögliche Verzerrungen als offene Frage behandeln, nicht als gemessenes Ergebnis.
- Frühe Testauswertung, Normalisierungsstatistiken einschließlich Validierungsanteil und begrenzte Seed-Wiederholungen reflektieren.
- Grenzen der Ableitung innerer Emotionen aus Gesichtsausdrücken diskutieren und belegen.

### 7.2 Persönliche Reflexion
- Eigene Lernerfahrungen beschreiben: kontrollierte Vergleiche, konsistente Vorverarbeitung, getrennte Datensplits, Dokumentation und Umgang mit fehlgeschlagenen Ansätzen.

## 8. Fazit und Ausblick — 1,25 Seiten

- Für jede der drei Forschungsfragen eine kurze, durch die Ergebnisse gestützte Antwort geben.
- Erreichte Ziele zusammenführen: Datenpipeline, kontrollierte Optimierung, finale Testevaluation und funktionierende Demonstration.
- Wichtigste Einschränkung zusammenfassen, ohne die gesamte Diskussion zu wiederholen.
- Verbesserungen als zukünftige Arbeit kennzeichnen, beispielsweise sauberere Isolation der Vorverarbeitungsstatistiken, breitere Robustheitsprüfungen oder Gesichtslokalisierung.
- Mit einer klaren Einordnung abschließen, wofür das System demonstrativ geeignet ist und welche Aussagen die Untersuchung nicht trägt. Keine neuen Messergebnisse einführen.

## Bestandteile außerhalb des Haupttexts

Nach verbindlicher Prüfungsanleitung: Deckblatt, Inhaltsverzeichnis, gegebenenfalls Abbildungs-/Tabellenverzeichnis, Literaturverzeichnis, Anhang und verlangte Erklärungen. Anhang: detaillierte Experimenttabelle, Startanleitung, zusätzliche Metriken und Demo-Video-Link. Keine ungeprüften Pflichtbestandteile oder Seitenvorgaben annehmen.

## Empfohlene Schreibreihenfolge

1. **Kapitel 3:** Zuerst Datensatz und Methode aus den vorhandenen Unterlagen in eigenen Worten beschreiben.
2. **Kapitel 4:** Vergleichstabelle anlegen, danach die Entscheidungen erläutern.
3. **Kapitel 5:** Finale Ergebnisse und Fehleranalyse schreiben.
4. **Kapitel 6:** Anwendung dokumentieren und eigenen Bildtest ergänzen.
5. **Kapitel 7 und 8:** Grenzen reflektieren, Forschungsfragen beantworten und Fazit formulieren.
6. **Kapitel 1 und 2:** Einleitung und erforderliche Grundlagen passend zum tatsächlich beschriebenen Projekt ausarbeiten.
7. **Schlussprüfung:** Quellen, Bildunterschriften, Zahlen, Begriffe, Verweise und Formvorgaben abgleichen.

## Konkreter erster Schreibauftrag

Für Abschnitt 3.1 drei kurze Absätze verfassen:
1. Welcher Datensatz wurde verwendet und welche Klassifikationsaufgabe bilden die sieben Labels ab?
2. Wie viele Bilder enthalten die vorhandenen Ordner und wie ungleich sind die Klassen verteilt?
3. Warum beeinflusst diese Verteilung die Wahl der Bewertungsmetriken?

Bezugsquelle und Lizenz als `[Quelle/Lizenz noch prüfen]` markieren, bis sie verifiziert sind. Noch keine Trainingsresultate in diesen Abschnitt aufnehmen.
