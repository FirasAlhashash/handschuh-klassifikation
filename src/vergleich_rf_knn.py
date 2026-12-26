from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

from daten import TEST, TRAIN, bildpfade, label
from merkmale import berechne_merkmale


def main():
    train, test = bildpfade(TRAIN), bildpfade(TEST)
    X_train, X_test = berechne_merkmale(train), berechne_merkmale(test)
    y_train, y_test = [label(p) for p in train], [label(p) for p in test]

    for modell in [RandomForestClassifier(random_state=0), KNeighborsClassifier(n_neighbors=3)]:
        pipeline = make_pipeline(PCA(n_components=0.95), modell).fit(X_train, y_train)
        print(f'{type(modell).__name__}: {pipeline.score(X_test, y_test):.3f}')


if __name__ == '__main__':
    main()
