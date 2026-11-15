from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.optimizers import Adam, RMSprop, SGD
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.model_selection import KFold
import seaborn as sns
import matplotlib.pyplot as plt
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.callbacks import TensorBoard

IMAGE_SIZE = (32, 32)
NUM_CLASSES = 2
BILD_ENDUNGEN = ('.jpg', '.jpeg', '.png')

# relative Pfade, Skript aus dem Repo-Ordner starten
# test2 wird hier nicht verwendet, es bleibt für den abschließenden Test reserviert
original_directory = 'train2'       # Originalbilder
image_directory = 'augmentiert'     # Varianten aus "Daten augmentation.ipynb"
images = []
labels = []
groups = []
is_original = []
for directory in [original_directory, image_directory]:
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Ordner '{directory}' fehlt. Skript bitte aus dem Repo-Ordner starten "
                                "und vorher 'Daten augmentation.ipynb' ausführen.")

# Originale und Varianten in ein Array laden, damit die Folds über die Originale gebildet werden können
for directory in [original_directory, image_directory]:
    for filename in sorted(os.listdir(directory)):
        if filename.lower().endswith(BILD_ENDUNGEN):
            img_path = os.path.join(directory, filename)
            img = load_img(img_path, target_size=IMAGE_SIZE)
            x = img_to_array(img)
            images.append(x)
            if 'True' in filename:
                labels.append(1)  # True label
            else:
                labels.append(0)  # False label
            # Name des Originalbilds, z. B. "3_False"
            groups.append('_'.join(filename.split('_')[:2]).split('.')[0])
            is_original.append(directory == original_directory)
if not images:
    raise FileNotFoundError("Keine Bilder (.jpg, .jpeg, .png) gefunden.")
# Trainings- und Validierungsdaten gleich normalisieren
images = np.array(images) / 255.0
labels = np.array(labels)
groups = np.array(groups)
is_original = np.array(is_original)

# Folds über die Originalbilder: trainiert wird auf den Varianten der Trainings-Originale,
# validiert auf den übrigen Originalen ohne Augmentation. So landen Varianten eines Bildes nie in Training und Validierung zugleich.
original_names = groups[is_original]
cv_splits = []
for train_o, val_o in KFold(n_splits=3, shuffle=True, random_state=7).split(original_names):
    train_idx = np.where(~is_original & np.isin(groups, original_names[train_o]))[0]
    val_idx = np.where(is_original & np.isin(groups, original_names[val_o]))[0]
    cv_splits.append((train_idx, val_idx))

def create_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model
seed = 7
tf.random.set_seed(seed)
# Define the parameter grid as usual
batch_size = [5, 10]
epochs = [5, 10]
param_grid = dict(batch_size=batch_size, epochs=epochs)

# Grid Search von Hand statt mit GridSearchCV: so bekommt jeder Fold seinen eigenen
# Validierungsfold als validation_data, und TensorBoard zeigt genau diesen an.
results = []
for param in ParameterGrid(param_grid):
    fold_scores = []
    for fold_no, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        model = create_model()
        log_dir = os.path.join('tensorboard_log_dic', f"batch{param['batch_size']}_epochs{param['epochs']}_fold{fold_no}")
        tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
        model.fit(images[train_idx], labels[train_idx], batch_size=param['batch_size'], epochs=param['epochs'],
                  validation_data=(images[val_idx], labels[val_idx]), callbacks=[tensorboard_callback], verbose=0)
        fold_scores.append(model.evaluate(images[val_idx], labels[val_idx], verbose=0)[1])
    results.append((np.mean(fold_scores), np.std(fold_scores), param))

best = max(results, key=lambda r: r[0])
print("Best: %f using %s" % (best[0], best[2]))
for mean, stdev, param in results:
    print("%f (%f) with: %r" % (mean, stdev, param))
