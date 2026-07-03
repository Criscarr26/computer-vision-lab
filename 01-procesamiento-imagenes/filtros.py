
# -*- coding: utf-8 -*-
import cv2

# Aplica filtros comunes
def aplicar_filtros(img):
    return {
        "Media": cv2.blur(img, (5, 5)),
        "Mediana": cv2.medianBlur(img, 5),
        "Gaussiano": cv2.GaussianBlur(img, (5, 5), 0),
        "Laplaciano": cv2.Laplacian(img, cv2.CV_64F).astype("uint8")
    }
