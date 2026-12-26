import numpy as np
import pytest

from auswertung import WIEDERHOLUNGEN, kreuzvalidierung
from daten import TEST, TRAIN, bildpfade, label, original_name
from modelle import MODELLE


def test_label_aus_dateiname():
    assert label('3_True.jpg') == 1
    assert label('3_False.jpg') == 0
    with pytest.raises(ValueError):
        label('hand.jpg')


def test_variante_gehoert_zum_original():
    assert original_name('3_False_0_1234.jpeg') == original_name('3_False.jpg') == '3_False'


def test_anzahl_der_bilder():
    train = [label(p) for p in bildpfade(TRAIN)]
    test = [label(p) for p in bildpfade(TEST)]
    assert (len(train), sum(train)) == (33, 9)
    assert (len(test), sum(test)) == (14, 6)


def test_folds_trennen_training_und_validierung():
    y = np.array([0] * 24 + [1] * 9)

    def vorhersagen(train, val):
        assert not set(train) & set(val)
        assert y[val].sum() >= 1
        return y[val]

    ergebnis = kreuzvalidierung(vorhersagen, y)
    assert ergebnis.shape == (WIEDERHOLUNGEN, 33)
    assert (ergebnis == y).all()


def test_immer_false_sagt_nie_true():
    modell = MODELLE['immer False'].fit(np.zeros((4, 2)), [0, 0, 1, 1])
    assert modell.predict(np.zeros((3, 2))).tolist() == [0, 0, 0]
