# Sign Language Recognition App

A deep learning-based sign language recognition application capable of real-time gesture recognition using physical camera input. The project utilizes Google's MediaPipe for hand landmark detection, TensorFlow for neural network training and classification, and Flask to serve a robust and real-time frontend.

## 📁 Directory Structure

The project has been refactored into a scalable, production-ready structure:

```
sign-language-recog/
├── app/                      # Application backend and frontend UI
│   ├── main.py               # Flask application server
│   ├── static/               # Static assets (CSS, JS, Images)
│   └── templates/            # HTML Templates
├── data/                     # Data resources 
│   ├── processed/            # Processed datasets (training data)
│   └── raw/                  # Raw captured datasets
├── models/                   # Produced/downloaded architecture artifacts
│   └── hand_gesture_model.onnx # Pre-trained ONNX file (inference ready)
├── src/                      # Source code (Machine Learning logic)
│   ├── data/                 # Scripts relating to data generation
│   │   ├── collect_data.py   # Webcam data collection script
│   │   └── create_dataset.py # Raw data formatting into datasets
│   └── models/               # Scripts relating to models
│       ├── detecte.py        # Real-time ONNX prediction debugger script
│       ├── test_landmark.py  # Visualize MediaPipe landmarks overlay
│       └── train.py          # Model architecture & train logic
├── requirements.txt
└── README.md
```

## 🛠 Prerequisites

Make sure you have Python 3.8+ installed on your host system.

1. **Activate the environment (if not already active)**:
   ```bash
   # Windows
   sign-env\Scripts\activate
   ```

2. **Install core dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage Guide

### 1. Launch the Application

To run the Flask application server and access the real-time Sign Language inferencer on your web browser:

```bash
cd app
python main.py
```

Then visit `http://localhost:5000` via your browser. Allow camera permissions and use your physical webcam to perform gestures. The UI will process it continuously using hand landmarks and return gesture confidence metrics.

### 2. Live Debugging (Without the Server)

To test gesture recognition locally outside the web/Flask layer using an OpenCV window directly on your Desktop, run:

```bash
cd src/models
python detecte.py
```

## 🧠 Model Training Lifecycle

To train a new model from scratch or tweak the dataset pipeline, follow this workflow lifecycle:

### Step A: Collect Raw Data
Record physical sign gestures locally from your camera feed and label them automatically.

```bash
cd src/data
python collect_data.py
# Type the label/class (e.g. 'A') and perform the gesture 50 times.
```

### Step B: Create Dataset 
Once your data captures are compiled into `data/raw`, transform them into vectorized `.npy` tensors:

```bash
python create_dataset.py
```
This formats your samples efficiently and moves the final tensor artifacts under `data/processed`.

### Step C: Define and Train Architecture
Use TensorFlow/Keras to build a network and feed standard processed vectors as inputs.

```bash
cd ../models
python train.py
```
This will compile a sequential neural network (using Adam optimization and Categorical Cross-Entropy loss) to classify `[1x63]` dimensional landmarks mapping to corresponding letters. Outputs will be serialized to standard `.h5` or exported via `onnx`.

## 📌 Architecture Considerations

- **Fast Inference**: We run models formatted via **ONNX (`onnxruntime`)**, meaning execution overhead drops drastically for low-latency web apps over raw TensorFlow.
- **Robust Feature Extraction**: Raw input images are piped continuously to MediaPipe. MediaPipe outputs coordinates of `21 landmarks`, each possessing `{X, Y, Z}` values `(21 * 3 = 63 features)`. Removing non-normalized background noise dramatically improves our NN optimization constraints vs simple CNNs.
