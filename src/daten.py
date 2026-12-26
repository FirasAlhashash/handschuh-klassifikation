from pathlib import Path

DATEN = Path(__file__).resolve().parent.parent / 'data'
TRAIN = DATEN / 'train2'
TEST = DATEN / 'test2'
AUGMENTIERT = DATEN / 'augmentiert'
BILD_ENDUNGEN = ('.jpg', '.jpeg', '.png')


def bildpfade(ordner):
    ordner = Path(ordner)
    if not ordner.is_dir():
        raise FileNotFoundError(f"Ordner '{ordner}' fehlt.")
    pfade = sorted(p for p in ordner.iterdir() if p.suffix.lower() in BILD_ENDUNGEN)
    if not pfade:
        raise FileNotFoundError(f"Keine Bilder in '{ordner}' gefunden.")
    return pfade


def original_name(pfad):
    # "3_False" aus "3_False.jpg" oder aus der Variante "3_False_0_1234.jpeg"
    return '_'.join(Path(pfad).stem.split('_')[:2])


def label(pfad):
    """1 = True (ohne Handschuh), 0 = False (mit Handschuh)"""
    klasse = original_name(pfad).split('_')[-1]
    if klasse not in ('True', 'False'):
        raise ValueError(f"Kein Label im Dateinamen: {pfad}")
    return int(klasse == 'True')
