# Using filters for scene recognition

Preprocessing images with smoothing filters can be an important stage in
a scene recognition system. This note describes how to use the results
produced by `run_filtros.py`.

## 1. Noise reduction

The averaging (box) and Gaussian filters attenuate the noise in the
image, which makes it easier to extract the features (edges, corners,
textures) that matter for classification. For example, an edge detector
such as Canny works better on a less noisy image; applying a Gaussian
filter first makes the detected contours more stable.

## 2. Edge preservation

A scene recognition system usually relies on edge descriptors or on
neural networks that capture geometric structure. The Gaussian filter
keeps contours sharper than a plain average, and a linear kernel
designed for sharpening can even accentuate them. These filters give
versions of the image with different levels of detail, which are useful
for multiscale models or image pyramids.

## 3. Extra channels

The outputs of the three filters can be treated as channels added to the
original one. For example, instead of feeding a convolutional network
only the raw image, the Gaussian and the linearly filtered versions can
be stacked as inputs; the model learns on its own how much to use each.

## 4. Dynamic preprocessing

In real-time systems (security cameras, autonomous vehicles) the filter
can be chosen on the fly from the noise level detected in the current
frame. If the noise is high, apply the Gaussian filter; if the frame is
already clean, skip it to save computation. This improves accuracy
without giving up speed.

## 5. Example: plugging it into a simple classifier

```python
import cv2
import numpy as np
from tensorflow.keras.models import load_model

from run_filtros import apply_filters

# load a model trained for scene classification (illustrative file name)
model = load_model('scene_model.h5')

# read a camera frame
img = cv2.imread('frame.jpg', cv2.IMREAD_GRAYSCALE)

# quick filtering, with the same apply_filters as run_filtros.py
blur, gauss, linear = apply_filters(img)

# stack the channels into (H, W, 3), then add the batch dimension
stacked = cv2.merge([img, gauss, linear])
batch = stacked[np.newaxis, ...]  # (1, H, W, 3)

# prediction
pred = model.predict(batch)
print('Predicted scene:', pred)
```

Here the Gaussian and linear versions are used together with the
original as extra features for the network. The model file is only an
example; this repository does not include a trained scene classifier.

## 6. Conclusion

The filter outputs provide robust preprocessing, channel diversity and
better feature detection. They can be added to a classic or a deep
learning scene recognition pipeline.
