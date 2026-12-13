from pathlib import Path

import cv2
import numpy as np

from tensorflow.keras.models import load_model

HERE = Path(__file__).resolve().parent
model = load_model(HERE.parent / "Model" / "CatDogModel.keras")

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("Could not open webcam")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    new_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    new_frame = cv2.resize(new_frame, (128, 128))
    new_frame = np.expand_dims(new_frame.astype("float32"), axis=0)

    res = model.predict(new_frame, verbose=0)
    predictionText = "Dog" if res[0][0] > 0.5 else "Cat"

    cv2.putText(
        frame,
        predictionText,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 255, 255),
        2,
    )

    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
