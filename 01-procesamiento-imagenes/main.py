from transformaciones import *
from histogramas import *
from filtros import *
from utils import cargar_imagen, procesar_imagen

# Cargar imágenes
color = cargar_imagen("procesamiento_imagenes/imagenes/color.jpg")
gris = cargar_imagen("procesamiento_imagenes/imagenes/gris.jpg", escala_grises=True)

# Procesar cada imagen
procesar_imagen(color, "Color")
procesar_imagen(gris, "Gris")
