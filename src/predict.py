"""Aufruf: python src/predict.py bild.jpg"""
import sys
from pathlib import Path

from daten import TRAIN, bildpfade, label
from merkmale import berechne_merkmale
from modelle import BESTES_MODELL


def main():
    if len(sys.argv) != 2:
        sys.exit('Aufruf: python src/predict.py bild.jpg')
    bild = Path(sys.argv[1])
    if not bild.is_file():
        sys.exit(f'Datei nicht gefunden: {bild}')

    # Bei 33 Bildern dauert das Training nur Sekunden, deshalb wird kein Modell gespeichert.
    train = bildpfade(TRAIN)
    BESTES_MODELL.fit(berechne_merkmale(train), [label(p) for p in train])

    ohne_handschuh = BESTES_MODELL.predict_proba(berechne_merkmale([bild]))[0, 1]
    if ohne_handschuh > 0.5:
        print(f'True (ohne Handschuh), Wahrscheinlichkeit {ohne_handschuh:.1%}')
    else:
        print(f'False (mit Handschuh), Wahrscheinlichkeit {1 - ohne_handschuh:.1%}')


if __name__ == '__main__':
    main()
