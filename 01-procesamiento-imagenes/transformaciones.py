
# -*- coding: utf-8 -*-
import cv2
import numpy as np

# Aplica negativo a la imagen
def imagen_negativa(img):
    return 255 - img

# Corrige brillo usando gamma
def correccion_gamma(img, gamma=2.0):
    if gamma <= 0:
        raise ValueError("gamma must be greater than zero")
    tabla = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, tabla)

# Ajusta contraste linealmente
def escalado_lineal(img):
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

# Ajusta usando logaritmo
def escalado_logaritmico(img):
    img_float = np.float32(img)
    img_log = np.log1p(img_float)
    return cv2.normalize(img_log, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
