# PlantCare AI — Plant Health Detection System

A complete school capstone software prototype using a real image-classification model. The app is built with Streamlit and the training pipeline uses TensorFlow/Keras with MobileNetV2 transfer learning.

## What is included
- `app.py`: interactive website interface for uploading a leaf image and viewing predictions.
- `train.py`: trains a CNN-based transfer-learning classifier on your dataset.
- `requirements.txt`: Python dependencies.
- `models/`: created automatically after training; contains the trained model and class names.

## Important: dataset required
This project does **not** pretend to contain a trained model. You must train it on a properly licensed plant-leaf dataset before the app can make real predictions.

A commonly used educational dataset is PlantVillage. Obtain it from its official or a reputable dataset source and check its licence/terms. Arrange it so each class has its own folder, for example:

```
data/
  PlantVillage/
    Apple___Apple_scab/
      image1.jpg
    Apple___Black_rot/
      image2.jpg
    Tomato___healthy/
      image3.jpg
```

The training script automatically discovers class-folder names. Keep the original class folders; do not mix images from different classes.

## Setup (Windows / macOS / Linux)
Use Python 3.10 or 3.11 in a virtual environment.

```
python -m venv .venv
```
Activate it:
- Windows: `.venv\\Scripts\\activate`
- macOS/Linux: `source .venv/bin/activate`

Install packages:
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the dataset in `data/PlantVillage/`, then train:
```
python train.py
```
Training can take time and needs a compatible computer. TensorFlow may use CPU if no supported GPU is available. If installation fails, check the TensorFlow version support for your operating system and Python version.

Run the website:
```
streamlit run app.py
```
Open the local address printed in the terminal (usually `http://localhost:8501`).

## Model details
- Architecture: MobileNetV2 pretrained on ImageNet, with a new softmax classification head.
- Input: RGB leaf image resized to 224 × 224.
- Augmentation: random horizontal flip, rotation, zoom, and contrast.
- Training: frozen feature extractor followed by partial fine-tuning.
- Output: probability distribution over the dataset's class folders.

## Evaluation and responsible use
For your capstone report, record the actual validation accuracy printed by your own training run. Do not claim a made-up accuracy. For stronger evaluation, create a separate test set that was not used during training and report accuracy, precision, recall, F1-score, and a confusion matrix. Avoid splitting near-duplicate photos across training and test sets.

A model trained on PlantVillage may perform worse on real field photographs because the dataset can have controlled backgrounds and lighting. Treat the result as a preliminary screening aid, not a definitive diagnosis. Similar symptoms can have different causes. Confirm with a qualified agricultural expert before treatment decisions.

## Suggested capstone demo
1. Explain the problem: early plant disease recognition can be difficult.
2. Show the upload screen.
3. Upload a leaf image from a class represented in the training dataset.
4. Explain the predicted class and confidence score.
5. Show the top-three predictions.
6. Explain the limitations and why expert confirmation matters.

## Suggested future improvements
- Add a separate field-photo test set.
- Add Grad-CAM visual explanations.
- Add crop-specific advisory reviewed by agricultural experts.
- Add scan history with user consent and secure storage.
- Deploy to a hosted service after checking its resource limits and privacy requirements.
