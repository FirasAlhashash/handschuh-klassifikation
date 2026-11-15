# Prototyping von KI-Systemen: Klassifizierung

Studienprojekt im Team aus dem Kurs „Prototyping von KI-Systemen“. Wir haben Bilder von Händen an einer Maschine in zwei Klassen eingeteilt:

- **True:** Hand ohne Handschuh
- **False:** Hand mit Handschuh

Das Label steht im Dateinamen, zum Beispiel `3_False.jpg`.

## Daten

Die Bilder wurden vom Lehrstuhl gestellt. Im Repo liegen vier Ordner:

| Ordner | Bilder | Verwendung |
|---|---:|---|
| [`train2`](train2) | 30 (7 True, 23 False) | Training und Kreuzvalidierung |
| [`test2`](test2) | 14 (6 True, 8 False) | nur für den abschließenden Test |
| [`train1`](train1) | 18 | nicht verwendet, 15 davon liegen auch in `train2` |
| [`test1`](test1) | 14 | nicht verwendet, enthält verkleinerte Kopien von Bildern aus `train2` und `test2` |

Zwischen `train2` und `test2` wurden mit dem Prüfskript [`pruefe_ueberschneidungen.py`](pruefe_ueberschneidungen.py) keine identischen oder sehr ähnlichen Bilder gefunden.

## Modelle

- [`knn_bildmerkmale.py`](knn_bildmerkmale.py): Merkmale mit einem vortrainierten ResNet-18 (`img2vec_pytorch`), danach PCA und KNN. PCA und KNN stecken in einer Pipeline, die Grid Search läuft mit 5-facher Kreuzvalidierung.
- [`Vergleich von Random Forest und KNN.py`](Vergleich%20von%20Random%20Forest%20und%20KNN.py): dieselben Merkmale, Random Forest und KNN (k = 3) im Vergleich.
- [`Daten augmentation.ipynb`](Daten%20augmentation.ipynb): erzeugt 13 Varianten pro Trainingsbild (Drehung, Spiegelung, Zoom, Helligkeit) in 32 × 32 Pixeln.
- [`CNNs Optimierung.py`](CNNs%20Optimierung.py): kleines CNN mit drei Faltungsschichten und 5-facher Kreuzvalidierung, danach Test auf `test2`.
- [`model_tuning.py`](model_tuning.py): Suche über Batchgröße und Epochenzahl für dasselbe CNN, mit TensorBoard-Logs.

Die Folds werden über die Originalbilder gebildet. Varianten eines Bildes bleiben im selben Fold, und validiert wird nur auf Originalen.

## Starten

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install notebook
```

Alles aus dem Repo-Ordner starten. Für die CNN-Skripte zuerst `Daten augmentation.ipynb` ausführen, das legt den Ordner `augmentiert/` an. Beim ersten Lauf von `img2vec_pytorch` werden die ResNet-Gewichte heruntergeladen.

## Ergebnisse (kurzer Probelauf, November 2026)

Ein kurzer Probelauf auf `test2` mit den Einstellungen aus den Skripten, ohne ausführliches Tuning:

| Modell | Accuracy auf `test2` |
|---|---:|
| immer „False“ vorhersagen (Vergleich) | 0,57 |
| KNN mit PCA, Grid Search | 0,86 |
| KNN (k = 3) | 0,86 |
| Random Forest | 0,57 |
| CNN (3 Epochen) | 0,57 |

Das CNN hat im Probelauf alle Testbilder als „False“ eingestuft. In der Kreuzvalidierung lag es bei 77 %, genau dem Anteil der False-Bilder in `train2`. `model_tuning.py` wurde nur mit einer Kombination und einer Epoche getestet, um zu sehen, ob es durchläuft. Dafür gibt es keine Ergebnisse.

## Grenzen

- Sehr wenige Bilder: 30 zum Training, 14 zum Test. Ein Testbild mehr oder weniger richtig ändert die Accuracy um 7 Prozentpunkte.
- Die Klassen sind ungleich verteilt. Eine hohe Accuracy kann einfach heißen, dass das Modell meistens „False“ sagt.
- Die CNN-Ergebnisse schwanken je nach Zufallsstartwert.

## Überarbeitung (November 2026)

Feste Computerpfade wurden durch relative Pfade ersetzt, `CNN.py` heißt jetzt `knn_bildmerkmale.py`. In der Kreuzvalidierung bekommt jeder Fold ein neues Modell. Die PCA wird nur noch auf den Trainingsdaten eines Folds gelernt. Außerdem werden die Validierungsdaten in `model_tuning.py` nicht mehr durch Trainingsdaten überschrieben.
