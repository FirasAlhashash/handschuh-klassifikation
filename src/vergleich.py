"""Vergleicht alle Modelle mit denselben Folds auf train2. test2 wird hier nicht benutzt."""
import numpy as np

import cnn
from auswertung import kreuzvalidierung, zeige_ergebnis
from daten import TRAIN, bildpfade, label
from merkmale import berechne_merkmale
from modelle import MODELLE


def main():
    pfade = bildpfade(TRAIN)
    y = np.array([label(p) for p in pfade])

    X = berechne_merkmale(pfade)
    for name, modell in MODELLE.items():
        ergebnis = kreuzvalidierung(lambda train, val: modell.fit(X[train], y[train]).predict(X[val]), y)
        zeige_ergebnis(name, y, ergebnis)

    for epochen in [3, 10]:
        zeige_ergebnis(f'CNN ({epochen} Epochen)', y, kreuzvalidierung(cnn.vorhersage_funktion(epochen), y))


if __name__ == '__main__':
    main()
