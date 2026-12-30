<div align="center">

# 🐾 PawScout

### Is it a cat, a dog, or neither? Let’s find out.

Upload a photo or use your camera and let PawScout’s CNN classifier take a look.

<a href="https://cattyclassifier.streamlit.app/"><strong>🐱 Try PawScout Live 🐶</strong></a>

<br><br>

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cattyclassifier.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

</div>

---

## 🧭 Explore

[✨ What it does](#-what-it-does) · [🎮 Try it](#-try-it) · [🧠 How it works](#-how-it-works) · [💻 Run locally](#-run-locally) · [❓ FAQ](#-faq)

## ✨ What It Does

- 🖼️ **Choose your photo:** upload a JPG, JPEG, PNG, or WebP image.
- 📸 **Or take one:** capture an image with your webcam or phone camera.
- 🐱 **See the cat score** and 🐶 **the dog score** side by side.
- 🤔 **Get an honest result:** if the model is less than 80% confident, it says **Neither**.
- ⚡ **Skip repeat loading:** Streamlit caches the model after it loads.

## 🎮 Try It

1. Open **[PawScout](https://cattyclassifier.streamlit.app/)**.
2. Choose an image to upload or switch to camera capture.
3. Pick a clear cat or dog photo and see the prediction and class probabilities.

<details>
<summary>💡 Tips for a better prediction</summary>

- Use a clear, well-lit photo with one main subject.
- Keep the cat or dog near the center of the image.
- Avoid heavy filters, extreme crops, and photos of unrelated objects.
- Remember: predictions are estimates and can be wrong.

</details>

## 🧠 How It Works

PawScout corrects image orientation when available, converts the image to RGB, resizes it to `256 × 256`, and scales pixel values to the `[0, 1]` range. The CNN returns a dog probability; the cat probability is calculated from it.

| Score | Meaning |
| --- | --- |
| Dog probability | The model's output |
| Cat probability | `1 - dog probability` |
| Cat or Dog | The higher probability is at least 80% |
| Neither | The higher probability is below 80% |

The binary class boundary is `0.5`: values at or above it favor Dog; values below it favor Cat. A prediction is only shown as Cat or Dog when the winning class also reaches the 80% confidence threshold.

<details>
<summary>🔎 Model and hosting details</summary>

- **Framework:** TensorFlow Keras
- **Model file:** `cat_dog_model.keras`
- **Model repository:** [itsdev8279/Cat_Dog_Classifier_CNN on Hugging Face](https://huggingface.co/itsdev8279/Cat_Dog_Classifier_CNN)
- **Input dimensions:** `256 × 256 × 3`
- **Model loading:** downloaded from Hugging Face and cached by Streamlit

</details>

## 💻 Run Locally

### 1. Get the code

```bash
git clone https://github.com/cdevansh631-netizen/CAT_DOG_CLASSIFIER_CNN.git
cd CAT_DOG_CLASSIFIER_CNN
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies and launch

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed in the terminal, usually [http://localhost:8501](http://localhost:8501). The model is downloaded from Hugging Face the first time the app starts.

<details>
<summary>📦 Main dependencies</summary>

Streamlit, TensorFlow, Keras, NumPy, Pillow, and `huggingface_hub`. See [`requirements.txt`](requirements.txt) for the complete dependency list and pinned versions.

</details>

## ❓ FAQ

<details>
<summary>The camera is not available. What should I do?</summary>

Allow camera access in your browser. On the hosted app, camera access requires a secure connection (HTTPS).

</details>

<details>
<summary>Why does the first prediction take longer?</summary>

The app needs to download and load the model the first time. Streamlit caches the loaded model to speed up later predictions.

</details>

<details>
<summary>Why did I get “Neither”?</summary>

The model's top class probability was below the 80% confidence threshold. Try a clearer, closer photo with better lighting.

</details>

<details>
<summary>The model could not be downloaded. How can I fix it?</summary>

Check your internet connection and confirm the [Hugging Face model repository](https://huggingface.co/itsdev8279/Cat_Dog_Classifier_CNN) is reachable.

</details>

## 🔒 Privacy

Images are processed by the running app and are not sent to a separate custom prediction API by this project. The app does download its model from Hugging Face. For the hosted demo, also review the hosting provider’s privacy practices and avoid uploading sensitive images.

## 🤝 Contribute

Issues and pull requests are welcome. Fork the repository, create a focused branch, test your changes, and open a pull request.

---

<div align="center">

**Ready to meet the model? [Try PawScout now →](https://cattyclassifier.streamlit.app/)**

Made with ❤️ using Python, TensorFlow, and Streamlit

</div>
