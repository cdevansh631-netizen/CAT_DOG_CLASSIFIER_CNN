# 🐾 PawScout

**An interactive cat and dog image classifier built with TensorFlow and Streamlit.**

PawScout lets you upload a photo or capture one with your camera, then predicts whether the image looks more like a cat or a dog. The app displays both class probabilities and labels low-confidence results as **Neither**.

[![Open Live App](https://img.shields.io/badge/Open-Live%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://cattyclassifier.streamlit.app/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)

## 🚀 Live Demo

Use the deployed classifier here:

**[https://cattyclassifier.streamlit.app/](https://cattyclassifier.streamlit.app/)**

## ✨ Features

- **Photo upload** — supports JPG, JPEG, PNG, and WebP images
- **Camera capture** — classify a pet directly from a webcam or mobile camera
- **Cat and dog probabilities** — view the score for each class
- **Confidence cutoff** — results below 80% confidence are labeled **Neither**
- **EXIF orientation support** — corrects the rotation of photos taken by phones
- **Cached model loading** — loads the TensorFlow model only once with Streamlit caching
- **Responsive interface** — suitable for desktop and mobile layouts
- **Cloud-hosted model** — downloads the Keras model from Hugging Face

## 🖼️ How It Works

1. Choose **Upload photo** or **Use camera**.
2. Select an image or take a new photo.
3. The app converts the image to RGB and resizes it to `256 × 256`.
4. Pixel values are normalized to the `[0, 1]` range.
5. The TensorFlow model returns a dog probability.
6. The app calculates the cat probability and confidence.

```text
Cat probability  = 1 - Dog probability
Dog probability  = TensorFlow model output
Final label      = Cat, Dog, or Neither
```

The result is labeled **Neither** when neither class reaches the 80% confidence threshold.

## 🧠 Model Details

| Property | Value |
| --- | --- |
| Framework | TensorFlow Keras |
| Model repository | [`itsdev8279/Cat_Dog_Classifier_CNN`](https://huggingface.co/itsdev8279/Cat_Dog_Classifier_CNN) |
| Model file | `cat_dog_model.keras` |
| Input size | `256 × 256 × 3` |
| Pixel preprocessing | Scale to `[0, 1]` |
| Output interpretation | `[0, 1]` dog probability |
| Cat probability | `1 - dog probability` |
| Binary cutoff | 0.5 dog probability |
| Neither threshold | Highest probability below 80% |

The model predicts a dog for values at or above `0.5` and a cat for values below `0.5`. The final label remains **Neither** unless the winning class reaches at least 80% confidence.

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/cdevansh631-netizen/CAT_DOG_CLASSIFIER_CNN.git
cd CAT_DOG_CLASSIFIER_CNN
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

### 4. Start Streamlit

```bash
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). The app downloads `cat_dog_model.keras` from Hugging Face on the first run.

## 📦 Requirements

| Package | Supported range |
| --- | --- |
| Streamlit | `>=1.39,<2` |
| TensorFlow | `>=2.16,<3` |
| NumPy | `>=1.26,<3` |
| Pillow | `>=10,<13` |
| huggingface_hub | Latest available |

The app was verified with Python 3.12 and TensorFlow 2.21.

## 📁 Project Structure

```text
CAT_DOG_CLASSIFIER_CNN/
├── app.py                  # Streamlit interface and prediction pipeline
├── CAT_VS_DOG.ipynb        # Model training and experimentation notebook
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

The deployed app does not require a local Keras file. It downloads the model from Hugging Face:

```python
HF_REPO_ID = "itsdev8279/Cat_Dog_Classifier_CNN"
MODEL_FILENAME = "cat_dog_model.keras"
```

## 💡 Usage Tips

- Use one clear, centered subject in the frame.
- Good lighting improves recognition.
- Avoid heavy filters and extreme crops.
- The model is optimized for cat and dog photographs, not arbitrary objects.
- Predictions are probabilistic and may be incorrect for unusual poses or breeds.

## 🔧 Troubleshooting

### TensorFlow is not found

Activate the virtual environment and reinstall dependencies:

```bash
python -m pip install -r requirements.txt
```

### The model cannot be downloaded

Check your internet connection and verify that the Hugging Face repository is available:

- [itsdev8279/Cat_Dog_Classifier_CNN](https://huggingface.co/itsdev8279/Cat_Dog_Classifier_CNN)

### Camera access is unavailable

Allow camera permission in your browser. Hosted deployments such as Streamlit Community Cloud normally require HTTPS for camera access.

### The app is slow on the first launch

TensorFlow and the model file must download and load before the first prediction. Streamlit caches the loaded model, so later interactions should be faster.

## 🔒 Privacy

PawScout processes uploaded and captured images within the running app. Images are not sent to a separate custom prediction API by this project.

The app downloads model data from Hugging Face. When deployed publicly, follow the hosting provider's privacy and logging practices and avoid uploading sensitive images.

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a feature branch:

   ```bash
   git checkout -b feature/improve-pawscout
   ```

3. Make your changes and test the app locally.
4. Commit the update and open a pull request.

Please keep changes focused and do not commit virtual environments, cache folders, or local datasets.
