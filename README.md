# Handschuh-Erkennung an einer Maschine

Teamprojekt aus dem Kurs „Prototyping von KI-Systemen“. Das Programm erkennt auf einem Foto, ob eine Hand an der Maschine einen Handschuh trägt.

| True: ohne Handschuh | False: mit Handschuh |
|---|---|
| <img src="data/train2/20_True.jpg" width="260" alt="Hand ohne Handschuh"> | <img src="data/train2/8_False.jpg" width="260" alt="Hand mit rotem Handschuh"> |

## Daten

Die Bilder kommen vom Lehrstuhl. Das Label steht im Dateinamen, zum Beispiel `3_False.jpg`.

- `data/train2`: 33 Bilder (9 True, 24 False) für Training und Kreuzvalidierung
- `data/test2`: 14 Bilder (6 True, 8 False) für den Test am Ende

## Ergebnisse

Ein vortrainiertes ResNet-18 berechnet für jedes Bild 512 Merkmale. Darauf haben wir einfache Modelle trainiert und zum Vergleich ein kleines eigenes CNN. Alle Modelle wurden mit denselben Folds verglichen (5 Folds, 5 Wiederholungen, nur `train2`). F1 bezieht sich auf die Klasse True.

| Modell | Balanced Accuracy | F1 |
|---|---:|---:|
| immer „False“ | 0,50 | 0,00 |
| Logistische Regression | 0,98 ± 0,03 | 0,98 ± 0,03 |
| KNN (k = 3) | 0,77 ± 0,07 | 0,69 ± 0,12 |
| KNN (k = 5) | 0,77 ± 0,05 | 0,70 ± 0,09 |
| KNN (k = 7) | 0,82 ± 0,02 | 0,77 ± 0,04 |
| Random Forest | 0,60 ± 0,08 | 0,30 ± 0,22 |
| CNN (3 Epochen) | 0,47 ± 0,04 | 0,00 ± 0,00 |
| CNN (10 Epochen) | 0,57 ± 0,06 | 0,27 ± 0,17 |

Die logistische Regression mit Klassengewichten war am besten. Auf `test2` hat sie alle 14 Bilder richtig erkannt. Das CNN sagt fast immer „False“, für ein eigenes Netz sind es zu wenige Bilder.

## Starten

Getestet mit Python 3.11. Beim ersten Start werden die ResNet-Gewichte heruntergeladen.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python src/predict.py data/test2/5_True.jpg   # ein Bild prüfen
python src/finaler_test.py                    # Test auf test2
python src/augmentation.py                    # Varianten für das CNN, nur einmal nötig
python src/vergleich.py                       # Tabelle oben, dauert ein paar Minuten
pytest
```

## Grenzen

- Der Datensatz ist sehr klein. 14 von 14 richtig heißt nicht, dass das Modell immer richtig liegt.
- Alle Bilder zeigen dieselbe Maschine und nur drei Handschuhfarben.
- Einige Personen sind in mehreren Bildern zu sehen, vermutlich auch in Training und Test. Die Werte können deshalb zu gut sein.
- `test2` wurde schon bei früheren Versionen des Projekts benutzt und war nicht mehr ganz neu.
- Auch bei einem Bild ohne Hand gibt das Programm eine der beiden Klassen aus.

Code und README habe ich mit Claude Opus überarbeitet.
