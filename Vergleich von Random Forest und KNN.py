import os
import pickle
from img2vec_pytorch import Img2Vec
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
img2vec = Img2Vec()
# relative Pfade, Skript aus dem Repo-Ordner starten
train_dir = 'train2'
val_dir = 'test2'
BILD_ENDUNGEN = ('.jpg', '.jpeg', '.png')

data = {}
for j, dir_ in enumerate([train_dir, val_dir]):
    if not os.path.isdir(dir_):
        raise FileNotFoundError(f"Ordner '{dir_}' fehlt. Skript bitte aus dem Repo-Ordner starten.")
    features = []
    labels = []
    # die Bilder liegen ohne Unterordner vor, das Label steht im Dateinamen (z. B. 3_False.jpg)
    for img_path in sorted(os.listdir(dir_)):
        if not img_path.lower().endswith(BILD_ENDUNGEN):
            continue
        img_path_ = os.path.join(dir_, img_path)
        img = Image.open(img_path_).convert('RGB')

        img_features = img2vec.get_vec(img)

        features.append(img_features)
        labels.append(img_path.split('_')[1].split('.')[0])
    if not features:
        raise FileNotFoundError(f"Keine Bilder (.jpg, .jpeg, .png) in '{dir_}' gefunden.")

    data[['training_data', 'validation_data'][j]] = features
    data[['training_labels', 'validation_labels'][j]] = labels

from sklearn.decomposition import PCA
pca = PCA(n_components=0.95)  # Keep components that explain 95% of the variance

# Fit and transform the training features
pca.fit(data['training_data'])
transformed_training_data = pca.transform(data['training_data'])

# Transform the validation features using the fitted PCA
transformed_validation_data = pca.transform(data['validation_data'])

# Replace the original data with the transformed data
data['training_data'] = transformed_training_data
data['validation_data'] = transformed_validation_data
model = RandomForestClassifier(random_state=0)
model.fit(data['training_data'], data['training_labels'])

# test performance
y_pred = model.predict(data['validation_data'])
score = accuracy_score(y_pred, data['validation_labels'])

print(score)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Create a KNN model with k=5 (you can adjust this hyperparameter)
model = KNeighborsClassifier(n_neighbors=3)

# Fit the model to the training data
model.fit(data['training_data'], data['training_labels'])

# Test performance on the validation data
y_pred = model.predict(data['validation_data'])
score = accuracy_score(y_pred, data['validation_labels'])

print(score)
