# Computer Vision Lab

Collection of computer vision exercises with **OpenCV** built across several
ITLA courses (Image Processing, Scene Recognition and Element Recognition),
consolidated by topic.

## Contents

| Module | Topic |
|---|---|
| [01-procesamiento-imagenes](01-procesamiento-imagenes/) | Modular Python package: filters, histograms and geometric transformations, with test images |
| [02-filtros](02-filtros/) | Smoothing filters (mean, Gaussian, linear kernel) applied to real images, and their role as preprocessing for scene recognition |
| [03-bordes-contornos-features](03-bordes-contornos-features/) | Edge, contour and feature detection (Canny, contours, features) with results included |
| [04-reconocimiento-escenas](04-reconocimiento-escenas/) | Geometric shape detection and scene recognition practice |

The notebooks keep their executed outputs, so the results can be viewed directly
on GitHub without running anything.

## Usage

```bash
pip install opencv-python numpy matplotlib
```

- The notebooks (`.ipynb`) run in Jupyter or Google Colab.
- Module 01 runs with `python main.py` from its folder.
- `02-filtros/run_filtros.py` works both locally (OpenCV windows) and on
  Colab (file upload and matplotlib) — it detects the environment automatically.

## Topics covered

- Convolution filters: mean, Gaussian and custom kernels
- Histograms and equalization
- Geometric transformations (scaling, rotation)
- Edge and contour detection, feature extraction
- Geometric shape detection
- Image preprocessing as a stage of a recognition pipeline

## License

[MIT](LICENSE)
