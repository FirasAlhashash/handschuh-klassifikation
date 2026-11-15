import os
import hashlib
from itertools import combinations
from PIL import Image
import numpy as np

# Prüft, ob dieselben Bilder in mehreren Ordnern vorkommen
ordner = ['train1', 'train2', 'test1', 'test2']
BILD_ENDUNGEN = ('.jpg', '.jpeg', '.png')

bilder = []
for o in ordner:
    if not os.path.isdir(o):
        print(f"Ordner '{o}' fehlt, wird übersprungen.")
        continue
    for f in sorted(os.listdir(o)):
        if f.lower().endswith(BILD_ENDUNGEN):
            pfad = os.path.join(o, f)
            with open(pfad, 'rb') as datei:
                md5 = hashlib.md5(datei.read()).hexdigest()
            # kleines Graustufenbild, damit auch verkleinerte Kopien auffallen
            klein = np.asarray(Image.open(pfad).convert('L').resize((16, 16), Image.BILINEAR), dtype=float)
            klein = (klein - klein.mean()) / (klein.std() + 1e-6)
            bilder.append((pfad, md5, klein))

print('Byte-gleiche Bilder:')
for a, b in combinations(bilder, 2):
    if a[1] == b[1]:
        print(f'  {a[0]} = {b[0]}')

# Schwelle von Hand gewählt. Treffer sind nur Kandidaten und sollten angesehen werden.
print('Sehr ähnliche Bilder (z. B. verkleinerte Kopien):')
for a, b in combinations(bilder, 2):
    abstand = np.abs(a[2] - b[2]).mean()
    if a[1] != b[1] and abstand < 0.12:
        print(f'  {a[0]} ~ {b[0]}  (Abstand {abstand:.3f})')
