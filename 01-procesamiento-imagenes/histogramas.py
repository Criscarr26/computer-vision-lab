# -*- coding: utf-8 -*-
import cv2
import matplotlib.pyplot as plt

# Muestra histograma simple
def mostrar_histograma(img, titulo="Histograma"):
    plt.figure()
    if len(img.shape) == 2:
        plt.hist(img.ravel(), 256, [0, 256])
    else:
        for i, color in enumerate(['b', 'g', 'r']):
            plt.hist(img[:, :, i].ravel(), 256, [0, 256], color=color, alpha=0.5)
    plt.title(titulo)
    plt.xlabel("Valor")
    plt.ylabel("Frecuencia")
    plt.show()

# Ecualiza imagen
def ecualizacion_histograma(img):
    if len(img.shape) == 2:
        return cv2.equalizeHist(img)
    else:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

# Usa CLAHE para mejorar contraste
def ecualizacion_adaptativa(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    if len(img.shape) == 2:
        return clahe.apply(img)
    else:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
