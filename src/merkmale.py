import numpy as np
from img2vec_pytorch import Img2Vec
from PIL import Image


def berechne_merkmale(pfade):
    """512 Merkmale pro Bild aus einem vortrainierten ResNet-18"""
    img2vec = Img2Vec()
    return np.array([img2vec.get_vec(Image.open(p).convert('RGB')) for p in pfade])
