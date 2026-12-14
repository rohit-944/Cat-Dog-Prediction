# Cat-Dog-Pridiction

A CNN built with TensorFlow/Keras that classifies an image as **Cat** or **Dog**. It can predict from a single image or live from a webcam.

Training runs on an AMD Radeon GPU (tested on an RX 6500M, 4 GB) through **DirectML** on Windows.

## Project structure

```
Cat-Dog-Pridiction/
├── Datasets/              # Training images (not in Git, see "Dataset")
│   ├── Cat/
│   └── Dog/
├── Model/
│   └── CatDogModel.keras  # Trained model
├── Notebook/
│   └── Main.ipynb         # Load data, build, train and save the model
├── scr/
│   ├── Test1.py           # Predict a single image
│   ├── Test2.py           # Predict a single image
│   ├── TestUseCam.py      # Live prediction from the webcam
│   └── test-img/          # Sample images
├── requirements.txt
└── README.md
```

## Model

- Input: 128 × 128 RGB image
- `Rescaling(1/255)` → 3 × (`Conv2D` + `MaxPool2D`) → `Flatten` → `Dense(128)` → `Dense(64)` → `Dense(1, sigmoid)`
- Loss: binary cross-entropy, optimizer: Adam, 10 epochs, 80/20 train/validation split
- Output: a value from 0 to 1. **> 0.5 = Dog**, **≤ 0.5 = Cat**

## Setup (Windows)

Python **3.10** is required, because `tensorflow-directml-plugin` only supports TensorFlow 2.10 on Python 3.9 and 3.10.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that the GPU is detected:

```powershell
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

You should see `GPU:0`. Install the latest AMD Adrenalin driver if no GPU is listed.

> Without an AMD/DirectML GPU, the same requirements still run on the CPU.

## Dataset

The images are not stored in Git (about 25,000 JPGs, ~800 MB). Download the
[Dog and Cat Classification Dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)
from Kaggle and place the images like this:

```
Datasets/Cat/*.jpg
Datasets/Dog/*.jpg
```

The folder names set the labels: `Cat = 0`, `Dog = 1`.

## Usage

**Train:** open `Notebook/Main.ipynb` in VS Code, select the `.venv` kernel, and run all cells. The model is saved to `Model/CatDogModel.keras`.

**Predict a single image:**

```powershell
python scr\Test1.py
```

Change the image name in `Test1.py` to test a different file from `scr/test-img/`.

**Live webcam prediction:**

```powershell
python scr\TestUseCam.py
```

Press `q` in the "Frame" window to quit.

## Notes

- The model was saved with TensorFlow 2.10. Load it with the same version. Newer TensorFlow (Keras 3) cannot open this file.
- With 4 GB of VRAM, lower `batch_size` in `Main.ipynb` (for example to 16) if you get out-of-memory errors.
