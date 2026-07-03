import cv2
import os
from transformaciones import imagen_negativa, correccion_gamma, escalado_lineal, escalado_logaritmico
from histogramas import ecualizacion_histograma, ecualizacion_adaptativa
from filtros import aplicar_filtros

def guardar_imagen(nombre, img, carpeta):
    ruta = os.path.join(os.path.dirname(__file__), "..", "resultados", carpeta)
    ruta = os.path.abspath(ruta)
    os.makedirs(ruta, exist_ok=True)
    cv2.imwrite(os.path.join(ruta, f"{nombre}.jpg"), img)

def cargar_imagen(ruta, escala_grises=False):
    # Asegura que la ruta sea absoluta, relativa a este archivo
    ruta_absoluta = ruta
    if not os.path.isabs(ruta):
        ruta_absoluta = os.path.join(os.path.dirname(__file__), '..', '..', ruta)
        ruta_absoluta = os.path.abspath(ruta_absoluta)
    if escala_grises:
        return cv2.imread(ruta_absoluta, cv2.IMREAD_GRAYSCALE)
    else:
        return cv2.imread(ruta_absoluta)

def procesar_imagen(img, tipo="Imagen"):
    print(f"\nProcesando: {tipo}")
    carpeta = tipo.lower()

    # Transformaciones
    img_neg = imagen_negativa(img)
    img_gamma = correccion_gamma(img, 2.2)
    img_lin = escalado_lineal(img)
    img_log = escalado_logaritmico(img)

    guardar_imagen("negativa", img_neg, carpeta)
    guardar_imagen("gamma", img_gamma, carpeta)
    guardar_imagen("escalado_lineal", img_lin, carpeta)
    guardar_imagen("escalado_log", img_log, carpeta)

    # Histogramas
    hist_ec = ecualizacion_histograma(img)
    hist_clahe = ecualizacion_adaptativa(img)

    guardar_imagen("ecualizacion", hist_ec, carpeta)
    guardar_imagen("clahe", hist_clahe, carpeta)

    # Filtros
    filtros = aplicar_filtros(img)
    for nombre_filtro, resultado in filtros.items():
        guardar_imagen(f"filtro_{nombre_filtro.lower()}", resultado, carpeta)

    # Mostrar alguno si quieres
    cv2.imshow(f"{tipo} - Gamma", img_gamma)
    cv2.waitKey(0)
