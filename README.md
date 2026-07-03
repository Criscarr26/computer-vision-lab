# Computer Vision Lab

Colección de prácticas de visión por computadora con **OpenCV** desarrolladas en
varias asignaturas del ITLA (Procesamiento de Imágenes, Reconocimiento de Escenas
y Reconocimiento de Elementos), consolidadas por tema.

## Contenido

| Módulo | Tema |
|---|---|
| [01-procesamiento-imagenes](01-procesamiento-imagenes/) | Paquete modular en Python: filtros, histogramas y transformaciones geométricas, con imágenes de prueba |
| [02-filtros](02-filtros/) | Filtros de suavizado (promedio, gaussiano, kernel lineal) aplicados a imágenes reales, y su rol como preprocesamiento para reconocimiento de escenas |
| [03-bordes-contornos-features](03-bordes-contornos-features/) | Detección de bordes, contornos y características (Canny, contornos, features) con resultados incluidos |
| [04-reconocimiento-escenas](04-reconocimiento-escenas/) | Detección de figuras geométricas y práctica de reconocimiento de escenas |

Los notebooks conservan sus salidas ejecutadas, así que los resultados se pueden
ver directamente en GitHub sin correr nada.

## Uso

```bash
pip install opencv-python numpy matplotlib
```

- Los notebooks (`.ipynb`) corren en Jupyter o Google Colab.
- El módulo 01 se ejecuta con `python main.py` desde su carpeta.
- `02-filtros/run_filtros.py` funciona tanto en local (ventanas de OpenCV) como
  en Colab (subida de archivos y matplotlib) — detecta el entorno automáticamente.

## Temas cubiertos

- Filtros de convolución: promedio, gaussiano y kernels personalizados
- Histogramas y ecualización
- Transformaciones geométricas (escalado, rotación)
- Detección de bordes y contornos, extracción de features
- Detección de figuras geométricas
- Preprocesamiento de imágenes como etapa de un pipeline de reconocimiento

## Licencia

[MIT](LICENSE)
