import cv2
import numpy as np

# detecta si se está ejecutando en Colab
IN_COLAB = False
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    pass

paths = []
if IN_COLAB:
    # usar el widget de subida de Colab
    from google.colab import files
    print("Sube tres imágenes mediante el selector de archivos:")
    uploaded = files.upload()
    # uploaded es dict: nombre->bytes
    paths = list(uploaded.keys())
    if len(paths) != 3:
        raise ValueError("Debe subir exactamente tres imágenes.")
else:
    # solicitar al usuario las tres rutas de imagen en local
    print("Introduce las rutas completas de las tres imágenes (una por línea):")
    for i in range(1,4):
        ruta = input(f"Ruta imagen {i}: ").strip()
        if ruta:
            paths.append(ruta)
    if len(paths) != 3:
        print("Se necesitan exactamente tres rutas. Saliendo.")
        sys.exit(1)

def apply_filters(img):
    blur = cv2.blur(img, ksize=(5,5))
    gauss = cv2.GaussianBlur(img, ksize=(5,5), sigmaX=0)
    kernel = np.ones((5,5), dtype=np.float32) / 25.0
    linear = cv2.filter2D(img, ddepth=-1, kernel=kernel)
    return blur, gauss, linear

for path in paths:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"No se pudo abrir {path}")
        continue
    b,g,l = apply_filters(img)
    if IN_COLAB:
        # mostrar inline con matplotlib
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12,3))
        for j,im in enumerate([img,b,g,l]):
            titles = ["Original","Promedio","Gaussiano","Lineal"]
            plt.subplot(1,4,j+1)
            plt.imshow(im, cmap="gray")
            plt.title(titles[j])
            plt.axis("off")
        plt.suptitle(path, y=1.05, fontsize=14)
        plt.show()
    else:
        # mostrar resultados en ventanas emergentes
        cv2.imshow(f"{path} - Original", img)
        cv2.imshow(f"{path} - Promedio", b)
        cv2.imshow(f"{path} - Gaussiano", g)
        cv2.imshow(f"{path} - Lineal", l)
        print(f"Mostrando resultados para {path}. Presiona cualquier tecla para cerrar las ventanas...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

print("Listo")
