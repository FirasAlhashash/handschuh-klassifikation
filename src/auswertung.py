import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

FOLDS = 5
WIEDERHOLUNGEN = 5


def kreuzvalidierung(vorhersagen, y):
    """Eine Zeile pro Wiederholung, jedes Bild wird darin genau einmal vorhergesagt.

    vorhersagen(train, val) trainiert auf den Indizes train und gibt die Klassen für val zurück.
    """
    ergebnis = np.empty((WIEDERHOLUNGEN, len(y)), dtype=int)
    for i in range(WIEDERHOLUNGEN):
        # fester Startwert, damit alle Modelle dieselben Folds bekommen
        for train, val in StratifiedKFold(FOLDS, shuffle=True, random_state=i).split(y, y):
            ergebnis[i, val] = vorhersagen(train, val)
    return ergebnis


def zeige_ergebnis(name, y, ergebnis):
    balanced = [balanced_accuracy_score(y, zeile) for zeile in ergebnis]
    f1 = [f1_score(y, zeile, zero_division=0) for zeile in ergebnis]
    # Summe über alle Wiederholungen: Zeilen = echte Klasse, Spalten = Vorhersage (False, True)
    matrix = sum(confusion_matrix(y, zeile, labels=[0, 1]) for zeile in ergebnis)
    print(f'{name:20} Balanced Accuracy {np.mean(balanced):.2f} +- {np.std(balanced):.2f}   '
          f'F1 {np.mean(f1):.2f} +- {np.std(f1):.2f}   Matrix {matrix.tolist()}', flush=True)
