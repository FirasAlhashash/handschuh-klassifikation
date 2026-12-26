from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

# Die PCA steckt in der Pipeline, damit sie in jedem Fold nur die Trainingsdaten sieht.
MODELLE = {
    'immer False': DummyClassifier(strategy='constant', constant=0),
    'KNN (k = 3)': make_pipeline(PCA(n_components=0.95), KNeighborsClassifier(n_neighbors=3)),
    'KNN (k = 5)': make_pipeline(PCA(n_components=0.95), KNeighborsClassifier(n_neighbors=5)),
    'KNN (k = 7)': make_pipeline(PCA(n_components=0.95), KNeighborsClassifier(n_neighbors=7)),
    'Random Forest': make_pipeline(PCA(n_components=0.95), RandomForestClassifier(random_state=0)),
}
