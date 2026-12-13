from pathlib import Path

import cv2
import numpy as np

from tensorflow.keras.models import load_model

HERE = Path(__file__).resolve().parent
model = load_model(HERE.parent / "Model" / "CatDogModel.keras")

img = cv2.imread(str(HERE / "test-img" / "test2.png"))  # <-- put your image path here
if img is None:
    raise FileNotFoundError("Image not found, check the path")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (128, 128))
# no img / 255.0 here: the model already has a Rescaling layer
img = np.expand_dims(img.astype("float32"), axis=0)

res = model.predict(img)
print(res)

if res[0][0] > 0.5:
    print("Dog")
else:
    print("Cat")