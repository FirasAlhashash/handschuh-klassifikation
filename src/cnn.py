import numpy as np
from keras.layers import Conv2D, Dense, Flatten, Input, MaxPooling2D
from keras.models import Sequential
from keras.optimizers import Adam
from keras.preprocessing.image import img_to_array, load_img
from keras.utils import set_random_seed
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold

from daten import AUGMENTIERT, TEST, TRAIN, bildpfade, label, original_name

BILDGROESSE = (32, 32)


def lade_bilder(ordner):
    """Bilder (Werte 0 bis 1), Labels und Namen der Originalbilder"""
    pfade = bildpfade(ordner)
    bilder = np.array([img_to_array(load_img(p, target_size=BILDGROESSE)) for p in pfade]) / 255.0
    return bilder, np.array([label(p) for p in pfade]), np.array([original_name(p) for p in pfade])


def erstelle_modell():
    model = Sequential([
        Input((*BILDGROESSE, 3)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def main():
    set_random_seed(42)
    originale, y, namen = lade_bilder(TRAIN)
    varianten, y_varianten, gruppen = lade_bilder(AUGMENTIERT)

    # Training auf Varianten der Trainings-Originale, Validierung auf den übrigen Originalen
    genauigkeiten = []
    for train, val in KFold(n_splits=5, shuffle=True, random_state=42).split(originale):
        maske = np.isin(gruppen, namen[train])
        model = erstelle_modell()
        model.fit(varianten[maske], y_varianten[maske], batch_size=10, epochs=3, verbose=0)
        genauigkeiten.append(model.evaluate(originale[val], y[val], verbose=0)[1])
    print(f'Kreuzvalidierung: {np.mean(genauigkeiten):.3f} +- {np.std(genauigkeiten):.3f}')

    model = erstelle_modell()
    model.fit(varianten, y_varianten, batch_size=10, epochs=3, verbose=0)
    test, y_test, _ = lade_bilder(TEST)
    vorhersage = (model.predict(test, verbose=0).ravel() > 0.5).astype(int)
    print('Konfusionsmatrix (test2):')
    print(confusion_matrix(y_test, vorhersage, labels=[0, 1]))


if __name__ == '__main__':
    main()
