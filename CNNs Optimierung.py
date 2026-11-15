
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.optimizers import Adam
from keras.utils import to_categorical, set_random_seed
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold
import seaborn as sns
import matplotlib.pyplot as plt
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

IMAGE_SIZE = (32, 32)
NUM_CLASSES = 2
BATCH_SIZE = 10
EPOCHS = 3
BILD_ENDUNGEN = ('.jpg', '.jpeg', '.png')

set_random_seed(42)

# relative Pfade, Skript aus dem Repo-Ordner starten
original_directory = 'train2'       # Originalbilder
image_directory = 'augmentiert'     # Varianten aus "Daten augmentation.ipynb"


def load_images(directory):
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Ordner '{directory}' fehlt. Skript bitte aus dem Repo-Ordner starten "
                                "und vorher 'Daten augmentation.ipynb' ausführen.")
    images = []
    labels = []
    groups = []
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
            # Name des Originalbilds, z. B. "3_False" aus "3_False.jpg" oder "3_False_0_1234.jpeg"
            groups.append('_'.join(filename.split('_')[:2]).split('.')[0])
    if not images:
        raise FileNotFoundError(f"Keine Bilder (.jpg, .jpeg, .png) in '{directory}' gefunden.")
    return np.array(images) / 255.0, np.array(labels), np.array(groups)


originals, original_labels, original_names = load_images(original_directory)
images, labels, groups = load_images(image_directory)

fehlend = sorted(set(original_names) - set(groups))
if fehlend:
    raise FileNotFoundError(f"Für diese Originalbilder gibt es keine Varianten in '{image_directory}': {fehlend}")


def create_model():
    # für jeden Fold ein neues Modell mit neuem Optimizer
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
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model


n_splits = 5
kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

# Speichern der Ergebnisse
fold_no = 1
loss_per_fold = []
accuracy_per_fold = []

# Aufgeteilt werden die Originalbilder, nicht die Varianten.
# Training: Varianten der Trainings-Originale. Validierung: die übrigen Originale ohne Augmentation.
for train_index, val_index in kf.split(originals):
    train_mask = np.isin(groups, original_names[train_index])
    X_train, y_train = images[train_mask], labels[train_mask]
    X_val, y_val = originals[val_index], original_labels[val_index]

    model = create_model()
    # Trainiere das Modell mit dem aktuellen Fold
    print(f'Training for fold {fold_no} ...')
    history = model.fit(X_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS,
                        validation_data=(X_val, y_val), verbose=1)

    # Evaluiere das Modell
    scores = model.evaluate(X_val, y_val, verbose=0)
    print(f'Score for fold {fold_no}: loss of {scores[0]}; accuracy of {scores[1]*100}%')
    loss_per_fold.append(scores[0])
    accuracy_per_fold.append(scores[1] * 100)

    # Nächste Fold
    fold_no += 1

# Durchschnittliche Ergebnisse aus allen Folds

print('Score per fold')
for i in range(0, len(accuracy_per_fold)):
    print('------------------------------------------------------------------------')
    print(f'> Fold {i+1} - Loss: {loss_per_fold[i]} - Accuracy: {accuracy_per_fold[i]}%')

print('Average scores for all folds:')
print(f'> Accuracy: {np.mean(accuracy_per_fold)} (+- {np.std(accuracy_per_fold)})')
print(f'> Loss: {np.mean(loss_per_fold)}')


# Pfad zum Verzeichnis mit den Testdaten (Originale, nicht augmentiert)
test_data_directory = 'test2'


# abschließendes Modell frisch initialisieren
model = create_model()

# trainiern
model.fit(images, labels, batch_size=BATCH_SIZE, epochs=EPOCHS, verbose=1)
# Laden der Testdaten
test_images, test_labels, _ = load_images(test_data_directory)

predictions = model.predict(test_images)
predictions = [1 if pred > 0.5 else 0 for pred in predictions]

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(test_labels, predictions, labels=[0, 1])
sns.heatmap(cm, annot=True, fmt='d')
plt.title('Konfusionsmatrix')
plt.ylabel('Tatsächliche Klasse')
plt.xlabel('Vorhergesagte Klasse')
plt.show()


TP = cm[1, 1]
TN = cm[0, 0]
FP = cm[0, 1]
FN = cm[1, 0]

print(f'True Positives: {TP}')
print(f'True Negatives: {TN}')
print(f'False Positives: {FP}')
print(f'False Negatives: {FN}')
