# Computer Vision Lab

A collection of Python and Jupyter exercises for image processing, filtering, edge and contour detection, feature extraction, and geometric scene recognition. The notebooks retain their executed outputs for review on GitHub. Their markdown and comments are in English; in notebooks with saved outputs, printed labels stay in Spanish so they match those outputs.

## Problem and approach

The lab demonstrates common computer vision operations and how image preprocessing can support downstream feature and shape recognition. The exercises are organized by topic, with a small reusable Python module for filters, histograms, and image transforms.

## Features

- Image transforms: negative, gamma correction, linear normalization, and logarithmic scaling.
- Histogram equalization and CLAHE for grayscale and color images.
- Mean, median, Gaussian, and Laplacian filters.
- Separate notebooks for real-image filtering, edge and contour detection, features, and geometric shape recognition.
- Local and Google Colab workflows for the three-image filter exercise.

## How it works

Module 01 loads the bundled color and grayscale sample images, applies transformations, histogram operations, and filters, then saves the results under `resultados/`. Module 02 applies mean, Gaussian, and linear-kernel smoothing to three supplied grayscale images. The notebooks in modules 02–04 demonstrate additional techniques with their own image examples.

## Stack

Python 3, OpenCV, NumPy, and Matplotlib. The notebooks run in Jupyter; the filter exercise also supports Google Colab. Install Python dependencies from `requirements.txt`.

## Structure

```text
01-procesamiento-imagenes/      Reusable transforms, histograms, filters, sample images
02-filtros/                     Three-image filter runner and notebook
03-bordes-contornos-features/   Edge, contour, and feature notebook
04-reconocimiento-escenas/      Shape and scene recognition notebooks
tests/                          Automated tests using generated synthetic image arrays
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `.venv/bin/python` in place of `.venv/Scripts/python.exe`.

## Usage

Process the bundled color and grayscale images from any working directory:

```bash
.venv/Scripts/python.exe 01-procesamiento-imagenes/main.py --output-dir outputs
```

Add `--show` to open the gamma-corrected results in a desktop window. Headless runs save ten output images per input under `outputs/color` and `outputs/grayscale`.

Filter three images and save the outputs without opening GUI windows:

```bash
.venv/Scripts/python.exe 02-filtros/run_filtros.py image1.jpg image2.jpg image3.jpg --output-dir outputs/filters
```

Omit `--output-dir` to show the original and filtered images in OpenCV windows. In Google Colab, run the script without image paths to upload three images through the Colab file picker. Open the `.ipynb` files in Jupyter or Colab to follow the notebook exercises.

## Tests

Run the automated suite with:

```bash
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The suite covers image transforms, grayscale and color equalization, filter output shapes, gamma and image-input validation, missing image files, the bundled-image main program, and the three-image filter runner. Test images are generated in memory or temporary folders; no personal images are used.

## Synthetic data

There is no machine-learning training dataset in this repository. The bundled JPEGs are sample inputs for image-processing exercises. Automated tests create labelled synthetic raster inputs, used only to verify image operations and output saving.

## Limitations

- This repository is a set of learning exercises, not a complete scene-classification application or trained recognition model.
- Notebook results depend on their sample images and parameters; they do not establish accuracy on a representative dataset.
- GUI display requires a desktop environment. Use `--output-dir` for headless processing.
- The Colab upload path requires the Google Colab runtime.

## Next steps

- Add automated tests for key notebook algorithms and malformed image data.
- Consolidate notebook preprocessing into reusable functions where exercises share the same logic.
- Add a small labelled evaluation dataset before reporting recognition accuracy.

## License

MIT. See [LICENSE](LICENSE).
