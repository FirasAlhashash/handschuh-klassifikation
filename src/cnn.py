import numpy as np
from keras.layers import Conv2D, Dense, Flatten, Input, MaxPooling2D
from keras.models import Sequential
from keras.optimizers import Adam
from keras.preprocessing.image import img_to_array, load_img
from keras.utils import set_random_seed

from daten import AUGMENTIERT, TRAIN, bildpfade, label, original_name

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


def vorhersage_funktion(epochen):
    originale, _, namen = lade_bilder(TRAIN)
    varianten, y_varianten, gruppen = lade_bilder(AUGMENTIERT)

    def vorhersagen(train, val):
        # Training nur auf Varianten der Trainingsbilder, Validierung auf unveränderten Originalen
        maske = np.isin(gruppen, namen[train])
        set_random_seed(42)
        model = erstelle_modell()
        model.fit(varianten[maske], y_varianten[maske], batch_size=10, epochs=epochen, verbose=0)
        return (model.predict(originale[val], verbose=0).ravel() > 0.5).astype(int)

    return vorhersagen
