import argparse
from pathlib import Path

from utils import MODULE_DIR, PROJECT_ROOT, cargar_imagen, procesar_imagen


def main(argv=None):
    parser = argparse.ArgumentParser(description="Process the bundled color and grayscale sample images.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "resultados",
        help="Directory where processed images are saved (default: resultados).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the gamma-corrected image in a GUI window after processing.",
    )
    args = parser.parse_args(argv)

    samples = (
        (MODULE_DIR / "imagenes" / "color.jpg", "Color", False),
        (MODULE_DIR / "imagenes" / "gris.jpg", "Grayscale", True),
    )
    for path, label, grayscale in samples:
        image = cargar_imagen(path, escala_grises=grayscale)
        results = procesar_imagen(image, label, args.output_dir, args.show)
        print(f"Processed {label}: saved {len(results)} outputs to {args.output_dir / label.lower()}")


if __name__ == "__main__":
    main()
