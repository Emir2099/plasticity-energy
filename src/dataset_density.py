"""Pixel statistics of the two data sets: python3 -I src/dataset_density.py MNIST_DIR FASHION_MNIST_DIR
Prints, for the 60,000 training images of each data set, the fraction of nonzero pixels and the mean pixel intensity (0 to 1). Needs numpy."""
import gzip
import os
import sys

import numpy as np

if len(sys.argv) != 3:
    sys.exit(__doc__)
for name, folder in (("MNIST", sys.argv[1]), ("Fashion-MNIST", sys.argv[2])):
    raw = gzip.open(os.path.join(folder, "train-images-idx3-ubyte.gz")).read()
    a = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(-1, 784)
    print(f"{name:14s} images {a.shape[0]}  nonzero pixels {100 * (a > 0).mean():.1f}%  mean intensity {a.mean() / 255:.3f}")
