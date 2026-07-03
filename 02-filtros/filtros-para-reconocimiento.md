# Uso de filtros para reconocimiento de escenas

El procesamiento previo de imágenes mediante filtros de suavizado puede ser
una etapa importante en un sistema de reconocimiento de escenas. A continuación
se describe cómo aprovechar los resultados generados por `run_filtros.py`.

## 1. Reducción de ruido

Los filtros promediado y gaussiano atenúan el ruido presente en la imagen, lo
que facilita la extracción de características (bordes, esquinas, texturas)
importantes para la clasificación. Por ejemplo, un detector de bordes como
Canny funciona mejor en una imagen con menos ruido; aplicar primero un
filtro gaussiano mejora la estabilidad de los contornos detectados.

## 2. Preservación de bordes

Un sistema de reconocimiento de escenas suele basarse en descriptores de
borde o en redes neuronales que capturan la estructura geométrica. El filtro
gaussiano mantiene los contornos más nítidos que un promedio simple, y un
kernel lineal diseñado para realce puede incluso acentuarlos. Estos filtros
dan versiones de la imagen con distintos niveles de detalle, útiles para
modelos multiescala o pirámides de imágenes.

## 3. Generación de canales adicionales

Las salidas de los tres filtros pueden considerarse canales adicionales al
canal original. Por ejemplo, en vez de alimentar una red convolucional sólo con
la imagen cruda, se puede concatenar la versión gaussiana y la versión
filtrada linealmente como entradas; el modelo aprenderá automáticamente a usar
cada una según convenga.

## 4. Preprocesamiento dinámico

En sistemas en tiempo real (cámaras de vigilancia, vehículos autónomos) se
puede escoger dinámicamente el filtro en función del nivel de ruido detectado
en el frame actual. Si el ruido es alto, se aplica gaussiano; si ya está
limpio, se omite para ahorrar cómputo. Esto mejora la precisión sin sacrificar
velocidad.

## 5. Ejemplo de integración con reconocimiento simple

```python
import cv2
from tensorflow.keras.models import load_model

# cargar modelo entrenado para clasificación de escenas
model = load_model('modelo_escenas.h5')

# leer fotograma de cámara
img = cv2.imread('frame.jpg', cv2.IMREAD_GRAYSCALE)

# aplicar filtrado rápido (mismo apply_filters del script anterior)
blur, gauss, linear = apply_filters(img)

# concatenar canales (H,W,3)
stacked = cv2.merge([img, gauss, linear])
stacked = stacked.reshape((1,)+stacked.shape+(1,))  # añadir batch y canal

# predicción
pred = model.predict(stacked)
print('Escena predicha:', pred)
```

En este ejemplo se utiliza la versión gaussiana y la lineal junto con la
original como características adicionales para la red.

## 6. Conclusión

Los resultados de los filtros sirven como preprocesamiento robusto, diversidad
de canales y mejora en la detección de características. Pueden incorporarse a
un pipeline de reconocimiento de escenas clásico o de aprendizaje profundo.