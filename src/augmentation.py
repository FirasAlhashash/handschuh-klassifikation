import numpy as np
from keras.preprocessing.image import img_to_array, load_img
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from daten import AUGMENTIERT, TRAIN, bildpfade

VARIANTEN = 13

datagen = ImageDataGenerator(
    rotation_range=8,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=(0.7, 1.3),
    fill_mode='nearest')


def main():
    AUGMENTIERT.mkdir(exist_ok=True)
    if any(AUGMENTIERT.iterdir()):
        raise RuntimeError(f"'{AUGMENTIERT}' ist nicht leer. Bitte vorher leeren.")

    np.random.seed(42)
    for pfad in bildpfade(TRAIN):
        bild = load_img(pfad).resize((32, 32), Image.NEAREST)
        x = img_to_array(bild)[np.newaxis]
        # Der Präfix hält fest, zu welchem Original eine Variante gehört.
        generator = datagen.flow(x, batch_size=1, save_to_dir=AUGMENTIERT,
                                 save_prefix=pfad.stem, save_format='jpeg')
        for _ in range(VARIANTEN):
            next(generator)


if __name__ == '__main__':
    main()
