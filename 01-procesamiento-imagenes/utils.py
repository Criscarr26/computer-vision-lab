from pathlib import Path

import cv2
import numpy as np

from transformaciones import (
    correccion_gamma,
    escalado_lineal,
    escalado_logaritmico,
    imagen_negativa,
)
from histogramas import ecualizacion_adaptativa, ecualizacion_histograma
from filtros import aplicar_filtros


MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent


def _validar_imagen(img):
    if not isinstance(img, np.ndarray) or img.size == 0:
        raise ValueError("Expected a non-empty NumPy image array")


def guardar_imagen(nombre, img, carpeta, output_root=None):
    _validar_imagen(img)
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "resultados"
    output_dir = root / carpeta
    output_dir.mkdir(parents=True, exist_ok=True)
    ruta = output_dir / f"{nombre}.jpg"
    if not cv2.imwrite(str(ruta), img):
        raise OSError(f"Could not save image to {ruta}")
    return ruta


def cargar_imagen(ruta, escala_grises=False):
    path = Path(ruta)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {path}")
    flag = cv2.IMREAD_GRAYSCALE if escala_grises else cv2.IMREAD_COLOR
    imagen = cv2.imread(str(path), flag)
    if imagen is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return imagen


def procesar_imagen(img, tipo="Image", output_root=None, show=False):
    _validar_imagen(img)
    results = {
        "negative": imagen_negativa(img),
        "gamma": correccion_gamma(img, 2.2),
        "linear_scale": escalado_lineal(img),
        "log_scale": escalado_logaritmico(img),
        "histogram_equalization": ecualizacion_histograma(img),
        "clahe": ecualizacion_adaptativa(img),
    }
    results.update({f"filter_{name.lower()}": image
                    for name, image in aplicar_filtros(img).items()})

    for name, result in results.items():
        guardar_imagen(name, result, tipo.lower(), output_root)

    if show:
        cv2.imshow(f"{tipo} - Gamma", results["gamma"])
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return results
