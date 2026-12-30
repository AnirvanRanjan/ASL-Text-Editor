# ASL-Text-Editor 🤟📝

> **Real-time American Sign Language (ASL) fingerspelling recognition text editor powered by OpenCV, MediaPipe, and Scikit-learn.**

---

## 📌 Overview

**ASL-Text-Editor** is an assistive vision application that translates real-time American Sign Language (ASL) fingerspelling into typed text. Designed for accessibility and hands-free human-computer interaction, the application tracks hand landmarks via webcam, classifies ASL letters using a trained Random Forest model, and provides an on-screen interactive text editor with dwell-time selection and text-to-speech feedback.

## 🙋 About This Project

I'm [Anirvan Ranjan](https://www.linkedin.com/in/anirvanranjan), a B.Tech (Hons.) Computer Science & Engineering (AI/ML) student at UPES, Dehradun, India. I built this in 2024 while volunteering in Surat, and it was deployed with Muk-Badhir Vikas Trust, which works with deaf and mute students.

It runs on an ordinary laptop with a webcam: no gloves, sensors or internet connection. The top-3 menu and hover-to-select controls are there because no classifier is right every time, so the person signing always confirms the letter.

**Known limits:** it recognises single letters from still hand shapes, not full signs or sentences. J and Z are normally signed with movement, so expect them to be less reliable. `SPEAK` uses the macOS `say` command, so speech only works on a Mac.

---

## ✨ Features

- **Real-Time Hand Landmark Tracking:** Leverages Google MediaPipe to track 21 hand landmarks in real time with high precision and low latency.
- **Robust Feature Normalization:** Normalizes hand landmarks relative to bounding box origins to maintain invariance across hand distances and camera angles.
- **Machine Learning Classification:** Employs a Scikit-learn Random Forest model trained on hand landmark geometry for 26 ASL alphabet signs (A–Z).
- **Interactive Dwell-Time UI:**
  - Hands-free menu activation with circular progress indicators.
  - Top-3 candidate letter predictions for quick correction and ambiguity resolution.
  - Virtual control actions: **SPACE**, **DELETE**, **LOCK** (confirm), and **SPEAK** (Text-to-Speech).
- **Text-to-Speech (TTS):** Instant audio playback of constructed sentences via system speech synthesis.

---

## 🏗️ How It Works

```
 ┌─────────────┐       ┌─────────────────┐       ┌──────────────────────┐
 │ Video Frame │ ───▶  │ MediaPipe Hands │ ───▶  │ Feature Extraction   │
 │   (Webcam)  │       │ (21 Landmarks)  │       │ (Normalized Vectors) │
 └─────────────┘       └─────────────────┘       └──────────────────────┘
                                                            │
                                                            ▼
 ┌─────────────┐       ┌─────────────────┐       ┌──────────────────────┐
 │ Text Editor │ ◀───  │ Interactive HUD │ ◀───  │   ML Model Predict   │
 │   HUD / TTS │       │ (Dwell / Hover) │       │   (Random Forest)    │
 └─────────────┘       └─────────────────┘       └──────────────────────┘
```

1. **Detection:** Webcam frames are captured and processed by MediaPipe Hands to detect 21 hand landmark coordinates.
2. **Feature Extraction:** Relative coordinate differences are computed with padding to form an 84-dimensional feature vector.
3. **Classification:** The Random Forest classifier predicts letter probabilities and identifies top candidate matches.
4. **Interactive HUD:** When entering capture mode, users can hover their hand over predicted letters or control buttons. Holding position fills a circular progress ring to confirm selection without touching the keyboard.
5. **Speech Synthesis:** Selecting `SPEAK` reads the composed text aloud.

---

## 🎮 Controls & Interface

| Key / Action | Description |
| :--- | :--- |
| **`c`** | Toggle **Capture / Selection Mode** (displays top predictions & control icons) |
| **`q`** | **Quit** the application |
| **Hover (1s)** | Dwell over an on-screen letter or action to select it |
| **`SPACE`** | Insert space between words |
| **`DELETE`** | Remove the previous character (backspace) |
| **`LOCK`** | Lock in selected letter and return to live tracking |
| **`SPEAK`** | Vocalize the accumulated text using text-to-speech |

---

## 📂 Project Structure

```
ASL-Text-Editor/
├── ASL_fin_adv.py     # Main real-time ASL recognition & text editor application
├── ASL_train.py       # Model training and evaluation script
├── model.p            # Trained Random Forest classifier weights
├── requirements.txt   # Project dependencies
├── text_bg.png        # HUD background banner
├── options/           # UI action icons (DELETE, LOCK, SPACE, SPEAK)
│   ├── DELETE.png
│   ├── LOCK.png
│   ├── SPACE.png
│   └── SPEAK.png
├── [A-Z].png          # Letter icons for the selection menu (A to Z)
└── README.md          # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9–3.12 (tested on 3.11). Newer versions won't work, because the app needs MediaPipe 0.10.21.
- Webcam

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/AnirvanRanjan/ASL-Text-Editor.git
   cd ASL-Text-Editor
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate    # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

Launch the real-time ASL text editor:

```bash
python ASL_fin_adv.py
```

- Position your hand in front of the camera to view real-time letter predictions.
- Press **`c`** to enter interactive selection mode, hover over options to type, and press **`q`** to exit.

---

## 🧠 Model Training

To retrain or fine-tune the model with custom dataset landmarks:

1. Place your landmark dataset (`data.pickle`) in the repository root.
2. Run the training script:
   ```bash
   python ASL_train.py
   ```
3. The script splits data into training/validation sets, trains a `RandomForestClassifier`, reports accuracy, and exports the updated model to `model.p`.

---

## 🛠️ Built With

- [OpenCV](https://opencv.org/) – Computer vision and frame rendering
- [MediaPipe](https://developers.google.com/mediapipe) – Real-time hand landmark tracking
- [Scikit-learn](https://scikit-learn.org/) – Random Forest machine learning classification
- [NumPy](https://numpy.org/) & [Pillow](https://python-pillow.org/) – Numerical arrays and image manipulation

---

## 📄 License

The code in this repository is available under the [MIT License](LICENSE).

`model.p` was trained on hand landmarks extracted with MediaPipe from the [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) dataset by Akash Nagaraj (2018, [doi:10.34740/KAGGLE/DSV/29550](https://doi.org/10.34740/KAGGLE/DSV/29550)), which is published under GPL 2. The dataset itself is not included here.
