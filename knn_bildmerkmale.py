import os
import pickle
from img2vec_pytorch import Img2Vec
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import numpy as np

img2vec = Img2Vec()
# relative Pfade, Skript aus dem Repo-Ordner starten
train_dir = 'train2'
test_dir = 'test2'
BILD_ENDUNGEN = ('.jpg', '.jpeg', '.png')

data = {}

# Funktion zum Extrahieren der Kategorie aus dem Dateinamen
def get_category(filename):
    return filename.split('_')[1].split('.')[0]  # Annahme: Format ist "number_category.jpg"

def load_features(dir_):
    if not os.path.isdir(dir_):
        raise FileNotFoundError(f"Ordner '{dir_}' fehlt. Skript bitte aus dem Repo-Ordner starten.")
    features = []
    labels = []
    for img_path in sorted(os.listdir(dir_)):
        if img_path.lower().endswith(BILD_ENDUNGEN):  # Nur Bilddateien verarbeiten
            img_path_ = os.path.join(dir_, img_path)
            img = Image.open(img_path_).convert('RGB')  # png kann einen Alphakanal haben
            img_features = img2vec.get_vec(img)
            features.append(img_features)
            labels.append(get_category(img_path))
    if not features:
        raise FileNotFoundError(f"Keine Bilder (.jpg, .jpeg, .png) in '{dir_}' gefunden.")
    return features, labels

# Trainings- und Testdaten liegen ohne Unterordner vor, das Label steht im Dateinamen
data['training_data'], data['training_labels'] = load_features(train_dir)
data['test_data'], data['test_labels'] = load_features(test_dir)

# PCA steckt jetzt in der Pipeline. So wird sie in der Grid Search
# in jedem Fold nur auf den Trainingsdaten des Folds gelernt.
pipeline = Pipeline([
    ('pca', PCA(n_components=0.95)),
    ('knn', KNeighborsClassifier())
])

# Grid Search
param_grid = {
    'knn__n_neighbors': [3, 5, 7, 9],
    'knn__weights': ['uniform', 'distance'],
    'knn__algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute']
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring=['accuracy', 'precision_macro', 'f1_macro'],
    refit='accuracy',
    n_jobs=-1
)

grid_search.fit(data['training_data'], data['training_labels'])

# Bestes Modell
best_model = grid_search.best_estimator_

# Vorhersagen mit dem besten Modell auf Testdaten
y_pred = best_model.predict(data['test_data'])

# Metriken berechnen für Testdaten
accuracy = accuracy_score(data['test_labels'], y_pred)
precision = precision_score(data['test_labels'], y_pred, average='macro')
f1 = f1_score(data['test_labels'], y_pred, average='macro')

print(f"Best parameters: {grid_search.best_params_}")
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Test Precision: {precision:.4f}")
print(f"Test F1 Score: {f1:.4f}")

# Confusion Matrix für Testdaten
conf_matrix = confusion_matrix(data['test_labels'], y_pred)
print("Confusion Matrix (Test Data):")
print(conf_matrix)

# Visualisierung der Confusion Matrix
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (Test Data)')
plt.show()
