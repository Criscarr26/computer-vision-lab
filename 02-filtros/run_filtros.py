import argparse
from pathlib import Path

import cv2
import numpy as np


def apply_filters(img):
    if not isinstance(img, np.ndarray) or img.size == 0:
        raise ValueError("Expected a non-empty NumPy image array")
    blur = cv2.blur(img, ksize=(5, 5))
    gaussian = cv2.GaussianBlur(img, ksize=(5, 5), sigmaX=0)
    kernel = np.ones((5, 5), dtype=np.float32) / 25.0
    linear = cv2.filter2D(img, ddepth=-1, kernel=kernel)
    return {"mean": blur, "gaussian": gaussian, "linear": linear}


def _load_colab_images():
    from google.colab import files

    uploaded = files.upload()
    if len(uploaded) != 3:
        raise ValueError("Upload exactly three images.")
    return [(name, cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE))
            for name, data in uploaded.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Apply smoothing filters to three grayscale images.")
    parser.add_argument("images", nargs="*", help="Image paths; prompts for three paths when omitted.")
    parser.add_argument("--output-dir", type=Path, help="Save filtered images here instead of opening windows.")
    args = parser.parse_args(argv)

    try:
        import google.colab  # noqa: F401
        in_colab = True
    except ImportError:
        in_colab = False

    if in_colab and not args.images:
        images = _load_colab_images()
    else:
        paths = args.images
        if not paths:
            paths = [input(f"Image path {index}: ").strip() for index in range(1, 4)]
        if len(paths) != 3 or any(not path for path in paths):
            parser.error("provide exactly three non-empty image paths")
        images = [(path, cv2.imread(path, cv2.IMREAD_GRAYSCALE)) for path in paths]

    for name, image in images:
        if image is None:
            print(f"Could not read image: {name}")
            continue
        filtered = apply_filters(image)
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(name).stem or "uploaded"
            for filter_name, result in filtered.items():
                destination = args.output_dir / f"{stem}_{filter_name}.png"
                if not cv2.imwrite(str(destination), result):
                    raise OSError(f"Could not save image to {destination}")
            print(f"Saved filtered results for {name} to {args.output_dir}")
        elif in_colab:
            import matplotlib.pyplot as plt

            titles = ["Original", "Mean", "Gaussian", "Linear"]
            plt.figure(figsize=(12, 3))
            for index, result in enumerate([image, *filtered.values()]):
                plt.subplot(1, 4, index + 1)
                plt.imshow(result, cmap="gray")
                plt.title(titles[index])
                plt.axis("off")
            plt.suptitle(name)
            plt.show()
        else:
            cv2.imshow(f"{name} - Original", image)
            for filter_name, result in filtered.items():
                cv2.imshow(f"{name} - {filter_name}", result)
            print(f"Showing {name}. Press any key to close the windows.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    print("Done")


if __name__ == "__main__":
    main()
