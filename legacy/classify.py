"""Run the non-commercial naod488/Fabric_Classification CNN on local photos."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

LABELS = ("Cotton", "Denim", "Nylon", "Polyester", "Silk", "Wool")


def load_classifier():
    # Recreate the inference layers only, skipping legacy training augmentation.
    layers = keras.layers
    model = keras.Sequential([keras.Input((400, 400, 3)), layers.Rescaling(1 / 255)])
    for filters in (32, 32, 32, 64):
        model.add(layers.Conv2D(filters, 3, activation="relu"))
        model.add(layers.MaxPooling2D(2))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(len(LABELS)))
    model.load_weights(Path(__file__).with_name("Model-4a-Aug-fa.h5"))
    return model


def classify(model, path):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        pixels = np.asarray(rgb.resize((400, 400), Image.Resampling.NEAREST), dtype=np.float32)
    logits = model(pixels[None], training=False)
    scores = keras.ops.softmax(logits)[0].numpy()
    return [(LABELS[i], float(scores[i])) for i in np.argsort(-scores)]


if __name__ == "__main__":
    cnn = load_classifier()
    for photo in sys.argv[1:] or [Path(__file__).with_name("test_Wool_im_1.png")]:
        print(Path(photo).name)
        for label, score in classify(cnn, photo):
            print(f"  {label:10} {score:.2%}")
