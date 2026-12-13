# Plant Disease Prediction

A local web app that predicts a plant leaf category from an uploaded image. It uses a TensorFlow image classification model with a FastAPI backend and a simple HTML frontend.

> This is a college project prototype. Predictions can be incorrect and should not be treated as expert diagnosis.

## Features

- Upload a JPG, PNG, or WebP leaf image.
- Preview the selected image.
- Get a predicted class and model confidence.
- Run the frontend and backend locally.

## Project structure

```text
plant_disease_prediction/
├── app.py
├── train_model.py
├── model.keras
├── class_names.json
├── requirements.txt
├── train/
│   ├── class_name_1/
│   └── ...
├── test/
│   ├── class_name_1/
│   └── ...
└── frontend/
    └── index.html
```

Each class folder should contain images for that class. The `train` and `test` folders should have matching class names.

## Requirements

- Windows
- Python
- The dataset arranged in the folder structure shown above

## Install

Open PowerShell in the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install tensorflow fastapi uvicorn python-multipart pillow
```

## Train the model

If `model.keras` and `class_names.json` are already present, you can skip this step.

To train or retrain the model, make sure the `train` folder is in place, then run:

```powershell
.\.venv\Scripts\python.exe train_model.py
```

The script saves `model.keras` and `class_names.json` in the project folder. The first run downloads pretrained MobileNetV2 weights and needs an internet connection.

## Run the app locally

Start the backend in one PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

Start the frontend in a second PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --directory frontend
```

Open the frontend at:

```text
http://127.0.0.1:5500
```

You can also open the API page at:

```text
http://127.0.0.1:8000/docs
```

Keep both terminal windows open while using the app.

## Dataset

The dataset is organized into class-named folders under `train` and `test`. The training script uses the `train` folder and reserves part of it for validation.

The dataset is not included in this repository because of its size. Download the dataset separately and place its `train` and `test` folders in the project directory.

## Model performance and limitations

During one training run, the model reached approximately **59% validation accuracy**. Results may vary between runs. The confidence shown for an individual image is the model’s confidence in its selected class; it is not the model’s overall accuracy.

The model only predicts classes it was trained on. Test it with images it did not use for training, and treat its output as an estimate.

