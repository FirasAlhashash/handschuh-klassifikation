# Prototyping von KI-Systemen: Klassifizierung

Studienprojekt im Team aus dem Kurs „Prototyping von KI-Systemen“. Wir haben Bilder von Händen an einer Maschine in zwei Klassen eingeteilt:

- **True:** Hand ohne Handschuh
- **False:** Hand mit Handschuh

Das Label steht im Dateinamen, zum Beispiel `3_False.jpg`.

## Daten

Die Bilder wurden vom Lehrstuhl gestellt. Im Repo liegen zwei Ordner:

| Ordner | Bilder | Verwendung |
|---|---:|---|
| [`train2`](data/train2) | 33 (9 True, 24 False) | Training und Kreuzvalidierung |
| [`test2`](data/test2) | 14 (6 True, 8 False) | nur für den abschließenden Test |

Zwischen `train2` und `test2` wurden mit dem Prüfskript [`pruefe_ueberschneidungen.py`](src/pruefe_ueberschneidungen.py) keine identischen oder sehr ähnlichen Bilder gefunden.

## Modelle

- KNN, Random Forest und logistische Regression auf Merkmalen aus einem vortrainierten ResNet-18
- kleines CNN, trainiert auf Varianten der Trainingsbilder (`src/augmentation.py`)

## Starten

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Alles aus dem Repo-Ordner starten, zum Beispiel `python src/vergleich.py`. Vorher einmal `python src/augmentation.py` ausführen, das legt den Ordner `data/augmentiert/` an. Beim ersten Lauf von `img2vec_pytorch` werden die ResNet-Gewichte heruntergeladen.

## Ergebnisse

`src/vergleich.py` testet alle Modelle mit denselben Folds (5 Folds, 5 Wiederholungen) auf `train2`:

| Modell | Balanced Accuracy | F1 |
|---|---:|---:|
| immer „False“ | 0,50 | 0,00 |
| KNN (k = 3) | 0,77 ± 0,07 | 0,69 ± 0,12 |
| KNN (k = 5) | 0,77 ± 0,05 | 0,70 ± 0,09 |
| KNN (k = 7) | 0,82 ± 0,02 | 0,77 ± 0,04 |
| Logistische Regression mit Klassengewichten | 0,98 ± 0,03 | 0,98 ± 0,03 |
| Random Forest | 0,60 ± 0,08 | 0,30 ± 0,22 |
| CNN (3 Epochen) | 0,47 ± 0,04 | 0,00 ± 0,00 |
| CNN (10 Epochen) | 0,57 ± 0,06 | 0,27 ± 0,17 |

Die logistische Regression war am besten. Auf `test2` hat sie alle 14 Bilder richtig erkannt (`src/finaler_test.py`).

## Grenzen

- Sehr wenige Bilder: 33 zum Training, 14 zum Test. Ein Testbild mehr oder weniger richtig ändert die Accuracy um 7 Prozentpunkte.
- Die Klassen sind ungleich verteilt. Eine hohe Accuracy kann einfach heißen, dass das Modell meistens „False“ sagt.
- Die CNN-Ergebnisse schwanken je nach Zufallsstartwert.
