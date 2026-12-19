"""Tests using synthetic raster inputs; no external or personal images are used."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
IMAGE_MODULE = ROOT / "01-procesamiento-imagenes"
FILTER_MODULE = ROOT / "02-filtros"
sys.path.insert(0, str(IMAGE_MODULE))
sys.path.insert(0, str(FILTER_MODULE))

from filtros import aplicar_filtros  # noqa: E402
from histogramas import ecualizacion_adaptativa, ecualizacion_histograma  # noqa: E402
from transformaciones import (  # noqa: E402
    correccion_gamma,
    escalado_lineal,
    escalado_logaritmico,
    imagen_negativa,
)
from utils import cargar_imagen, procesar_imagen  # noqa: E402
from run_filtros import apply_filters  # noqa: E402


def synthetic_gray_image():
    """Create a labelled synthetic grayscale image for deterministic tests."""
    return np.tile(np.arange(64, dtype=np.uint8), (48, 1))


class ImageProcessingTests(unittest.TestCase):
    def test_transforms_and_filters_preserve_input_shape(self):
        image = synthetic_gray_image()
        outputs = [
            imagen_negativa(image),
            correccion_gamma(image, 2.0),
            escalado_lineal(image),
            escalado_logaritmico(image),
            ecualizacion_histograma(image),
            ecualizacion_adaptativa(image),
            *aplicar_filtros(image).values(),
            *apply_filters(image).values(),
        ]
        for output in outputs:
            with self.subTest(shape=output.shape, dtype=output.dtype):
                self.assertEqual(output.shape, image.shape)
                self.assertEqual(output.dtype, np.uint8)

    def test_color_histogram_equalization_preserves_color_dimensions(self):
        image = cv2.cvtColor(synthetic_gray_image(), cv2.COLOR_GRAY2BGR)
        self.assertEqual(ecualizacion_histograma(image).shape, image.shape)
        self.assertEqual(ecualizacion_adaptativa(image).shape, image.shape)

    def test_gamma_rejects_non_positive_values(self):
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            correccion_gamma(synthetic_gray_image(), 0)

    def test_processing_rejects_empty_image_inputs(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            procesar_imagen(None)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            apply_filters(np.array([], dtype=np.uint8))

    def test_image_loading_reports_missing_files(self):
        with self.assertRaises(FileNotFoundError):
            cargar_imagen(ROOT / "missing-image.png")

    def test_processing_saves_all_outputs_without_opening_a_window(self):
        image = synthetic_gray_image()
        with tempfile.TemporaryDirectory() as folder:
            outputs = procesar_imagen(image, "Synthetic", Path(folder))
            saved = list((Path(folder) / "synthetic").glob("*.jpg"))
        self.assertEqual(len(outputs), 10)
        self.assertEqual(len(saved), 10)

    def test_main_processes_bundled_images_from_any_working_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(
                [sys.executable, str(IMAGE_MODULE / "main.py"), "--output-dir", folder],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(len(list((Path(folder) / "color").glob("*.jpg"))), 10)
            self.assertEqual(len(list((Path(folder) / "grayscale").glob("*.jpg"))), 10)

    def test_filter_runner_saves_three_filter_results_for_three_images(self):
        with tempfile.TemporaryDirectory() as folder:
            image_path = Path(folder) / "synthetic.png"
            self.assertTrue(cv2.imwrite(str(image_path), synthetic_gray_image()))
            output_dir = Path(folder) / "filtered"
            subprocess.run(
                [sys.executable, str(FILTER_MODULE / "run_filtros.py"),
                 *([str(image_path)] * 3), "--output-dir", str(output_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(len(list(output_dir.glob("*.png"))), 3)

    def test_filter_runner_rejects_the_wrong_number_of_paths(self):
        completed = subprocess.run(
            [sys.executable, str(FILTER_MODULE / "run_filtros.py"), "only-one.jpg"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("exactly three", completed.stderr)

if __name__ == "__main__":
    unittest.main()
