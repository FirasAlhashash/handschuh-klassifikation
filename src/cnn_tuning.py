import numpy as np
from keras.callbacks import TensorBoard
from keras.utils import set_random_seed
from sklearn.model_selection import KFold, ParameterGrid

from cnn import erstelle_modell, lade_bilder
from daten import AUGMENTIERT, TRAIN


def main():
    set_random_seed(7)
    originale, y, namen = lade_bilder(TRAIN)
    varianten, y_varianten, gruppen = lade_bilder(AUGMENTIERT)
    folds = list(KFold(n_splits=3, shuffle=True, random_state=7).split(originale))

    for param in ParameterGrid({'batch_size': [5, 10], 'epochs': [5, 10]}):
        werte = []
        for nr, (train, val) in enumerate(folds, start=1):
            maske = np.isin(gruppen, namen[train])
            log = f"tensorboard_log_dic/batch{param['batch_size']}_epochs{param['epochs']}_fold{nr}"
            model = erstelle_modell()
            model.fit(varianten[maske], y_varianten[maske], validation_data=(originale[val], y[val]),
                      callbacks=[TensorBoard(log_dir=log)], verbose=0, **param)
            werte.append(model.evaluate(originale[val], y[val], verbose=0)[1])
        print(f'{np.mean(werte):.3f} +- {np.std(werte):.3f}  {param}')


if __name__ == '__main__':
    main()
