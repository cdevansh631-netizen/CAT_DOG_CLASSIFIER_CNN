# 🐾 PawScout

**An interactive cat and dog image classifier built with Streamlit and TensorFlow.**

PawScout lets you upload a photo or capture one with your camera, then predicts whether the image looks more like a cat or a dog. Predictions are shown with both class probabilities and a clear confidence cutoff for uncertain images.

[![Streamlit](https://img.shields.io/badge/Streamlit-1.39+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)

---

## ✨ Features

- **Interactive image upload** — supports JPG, JPEG, PNG, and WebP
- **Live camera capture** — classify a pet directly from a webcam or mobile camera
- **Cat and dog probabilities** — see the score for both classes
- **Uncertainty handling** — images below an 80% confidence threshold are labeled **Neither**
- **Automatic image orientation** — uses EXIF metadata to correct phone photo rotation
- **Fast model loading** — the TensorFlow model is cached by Streamlit
- **Responsive interface** — clean, side-by-side desktop and mobile-friendly layout

## 🖼️ How It Works

1. Choose **Upload photo** or **Use camera**.
2. Select an image or take a new photo.
3. PawScout resizes the image to `256 × 256`, converts it to RGB, and normalizes pixel values.
4. The TensorFlow model returns a dog probability.
5. The app calculates the cat probability and displays the prediction.

```text
Cat probability  = 1 - dog_probability
Dog probability  = model output
Final label      = Cat, Dog, or Neither
```

The result is labeled **Neither** when the highest class probability is below **80%**. This helps prevent a confident-looking label for images that do not closely match either class.

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd CAT_DOG_CLASSIFIER
```

### 2. Create a virtual environment

#### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

#### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the app

Make sure `app.py` and `cat_dog_model.keras` are in the project directory, then run:

```bash
python -m streamlit run app.py
```

Open the local URL shown in the terminal, usually [http://localhost:8501](http://localhost:8501).

## 📦 Requirements

| Package | Supported range |
| --- | --- |
| Streamlit | `>=1.39,<2` |
| TensorFlow | `>=2.16,<3` |
| NumPy | `>=1.26,<3` |
| Pillow | `>=10,<13` |

The app was verified with Python 3.12 and TensorFlow 2.21.

## 📁 Project Structure

```text
CAT_DOG_CLASSIFIER/
├── app.py                  # Streamlit interface and prediction pipeline
├── cat_dog_model.keras     # Pretrained Keras binary classifier
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## 🧠 Model Details

| Property | Value |
| --- | --- |
| Framework | TensorFlow Keras |
| Model file | `cat_dog_model.keras` |
| Input size | `256 × 256 × 3` |
| Pixel preprocessing | Scale to `[0, 1]` |
| Output interpretation | `[0, 1]` dog probability |
| Cat probability | `1 - dog probability` |
| Neither threshold | Highest probability `< 0.80` |

The model predicts a dog for values at or above `0.5` and a cat for values below `0.5`. The final label remains **Neither** unless the winning class reaches at least 80% confidence.

## 💡 Usage Tips

- Use one clear, centered subject in the frame.
- Good lighting improves recognition.
- Avoid heavy filters and extreme crops.
- The model is optimized for cat and dog photographs, not arbitrary objects.
- Predictions are probabilistic and may be incorrect on unusual poses or breeds.

## 🛠️ Troubleshooting

### TensorFlow is not found

Activate the virtual environment and reinstall the dependencies:

```bash
python -m pip install -r requirements.txt
```

### The model cannot be loaded

Confirm that `cat_dog_model.keras` is present at the project root and that you start the app from that same directory:

```bash
python -m streamlit run app.py
```

### Camera access is unavailable

Allow camera permission in your browser. On a remote or hosted deployment, the app normally needs HTTPS or a secure localhost connection for camera access.

### The app is slow on the first launch

TensorFlow and the model file must load before the first prediction. Streamlit caches the loaded model, so subsequent interactions should be faster.

## 🔒 Privacy

PawScout processes uploaded and captured images locally within the running app. Images are not sent to a separate custom API by this project.

When deployed to a public Streamlit host, follow the hosting provider's privacy and logging practices and avoid uploading sensitive images.

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a feature branch:
   ```bash
   git checkout -b feature/improve-pawscout
   ```
3. Make your changes and test the app locally.
4. Commit the update and open a pull request.

Please keep changes focused and avoid committing generated virtual environments, cache folders, or local datasets.
