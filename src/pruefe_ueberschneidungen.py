"""Prüft, ob dieselben oder sehr ähnliche Bilder in train2 und test2 vorkommen."""
import hashlib
from itertools import combinations

import numpy as np
from PIL import Image

from daten import TEST, TRAIN, bildpfade

SCHWELLE = 0.12  # von Hand gewählt, Treffer sind nur Kandidaten


def md5(pfad):
    return hashlib.md5(pfad.read_bytes()).hexdigest()


def kleines_graubild(pfad):
    bild = np.asarray(Image.open(pfad).convert('L').resize((16, 16), Image.BILINEAR), dtype=float)
    return (bild - bild.mean()) / (bild.std() + 1e-6)


def main():
    pfade = bildpfade(TRAIN) + bildpfade(TEST)
    bilder = [(f'{p.parent.name}/{p.name}', md5(p), kleines_graubild(p)) for p in pfade]
    treffer = 0
    for (name_a, md5_a, a), (name_b, md5_b, b) in combinations(bilder, 2):
        abstand = np.abs(a - b).mean()
        if md5_a == md5_b or abstand < SCHWELLE:
            treffer += 1
            print(f'{name_a} ~ {name_b} (Abstand {abstand:.3f})')
    print(f'{len(bilder)} Bilder geprüft, {treffer} Treffer')


if __name__ == '__main__':
    main()
