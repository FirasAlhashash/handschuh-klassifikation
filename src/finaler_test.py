"""Trainiert das gewählte Modell auf train2 und testet es auf test2."""
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from daten import TEST, TRAIN, bildpfade, label
from merkmale import berechne_merkmale
from modelle import BESTES_MODELL


def main():
    train, test = bildpfade(TRAIN), bildpfade(TEST)
    y_train, y_test = [label(p) for p in train], [label(p) for p in test]

    BESTES_MODELL.fit(berechne_merkmale(train), y_train)
    vorhersage = BESTES_MODELL.predict(berechne_merkmale(test))

    print(f'Accuracy:          {accuracy_score(y_test, vorhersage):.2f}')
    print(f'Balanced Accuracy: {balanced_accuracy_score(y_test, vorhersage):.2f}')
    print(f'F1:                {f1_score(y_test, vorhersage):.2f}')
    print('Konfusionsmatrix (Zeilen = echte Klasse, Spalten = Vorhersage, Reihenfolge False, True):')
    print(confusion_matrix(y_test, vorhersage))
    print('Falsch erkannt:', [p.name for p, y, v in zip(test, y_test, vorhersage) if y != v])


if __name__ == '__main__':
    main()
