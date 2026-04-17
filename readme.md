# Skin Disease Detection using Deep Learning

A deep learning-based web application that classifies skin diseases from images using a Convolutional Neural Network (CNN). The system provides real-time predictions through an interactive Streamlit interface.

---

## 📌 Overview

This project aims to assist in early detection of skin diseases by analyzing images of skin lesions. The model is trained on a multi-class dataset and can classify images into seven different categories.

The application also demonstrates concepts from vector calculus by visualizing image gradients (edge detection).

---

## 🚀 Features

* Upload a skin image for prediction
* Multi-class classification (7 categories)
* Displays:

  * Predicted disease
  * Confidence score
  * Top 3 predictions
* Edge detection using image gradients (Sobel operator)
* Clean and responsive Streamlit UI
* Ready-to-run locally

---

## 🧠 Classes Detected

| Code  | Disease Name         |
| ----- | -------------------- |
| akiec | Actinic keratosis    |
| bcc   | Basal cell carcinoma |
| bkl   | Benign keratosis     |
| df    | Dermatofibroma       |
| mel   | Melanoma             |
| nv    | Melanocytic nevus    |
| vasc  | Vascular lesion      |

---

## 🛠️ Tech Stack

* Python
* TensorFlow / Keras
* Streamlit
* OpenCV
* NumPy
* Pillow

---

## 📂 Project Structure

```
skin-disease-app/
│
├── app.py
├── skin_model.h5
├── requirements.txt
├── README.md
├── sample_images/
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/jyoti_hotwani25/skin-disease-detection.git
cd skin-disease-detection
```

---

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Run the application

```bash
streamlit run app.py
```

---

## 🧪 Sample Images

You can use images from the `sample_images/` folder to test the model.

---

## 📊 Model Performance

* Achieves approximately **75–80% validation accuracy**
* Performs well across multiple classes with high confidence predictions
* Demonstrates good generalization on unseen data

---

## 🔍 Vector Calculus Application

This project integrates vector calculus concepts by:

* Computing image gradients using Sobel operators
* Visualizing:

  * ∂I/∂x (horizontal gradient)
  * ∂I/∂y (vertical gradient)
  * Gradient magnitude

This helps in understanding how edge detection works in image processing.

---

## ⚠️ Disclaimer

This application is for educational purposes only and is **not a substitute for professional medical diagnosis**. Please consult a qualified healthcare provider for medical advice.

---

## 📌 Future Improvements

* Improve model accuracy with larger datasets
* Add Grad-CAM visualization for explainability
* Deploy application online for public access
* Optimize model for mobile devices

---

## 👨‍💻 Author

Developed as a machine learning project integrating deep learning and vector calculus concepts.

---

## ⭐ If you found this useful

Give it a star on GitHub and share it!
