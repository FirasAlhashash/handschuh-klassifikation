from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from daten import TEST, TRAIN, bildpfade, label
from merkmale import berechne_merkmale


def main():
    train, test = bildpfade(TRAIN), bildpfade(TEST)
    y_train, y_test = [label(p) for p in train], [label(p) for p in test]

    # PCA in der Pipeline, damit sie in jedem Fold nur die Trainingsdaten sieht
    pipeline = Pipeline([('pca', PCA(n_components=0.95)), ('knn', KNeighborsClassifier())])
    param_grid = {'knn__n_neighbors': [3, 5, 7, 9], 'knn__weights': ['uniform', 'distance']}
    suche = GridSearchCV(pipeline, param_grid, cv=5)
    suche.fit(berechne_merkmale(train), y_train)

    vorhersage = suche.predict(berechne_merkmale(test))
    print(f'Beste Parameter: {suche.best_params_}')
    print(f'Accuracy (test2): {accuracy_score(y_test, vorhersage):.3f}')
    print(f"F1 macro (test2): {f1_score(y_test, vorhersage, average='macro'):.3f}")
    print(confusion_matrix(y_test, vorhersage))


if __name__ == '__main__':
    main()
