# Hand Gesture Controlled Drone

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarks-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-MLP-ff6f00)
![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20Camera-green)

This project recognizes hand direction gestures in real time and turns them into directional commands that can be used as a control layer for a drone. It uses MediaPipe Hands to extract 21 hand landmarks, trains a lightweight TensorFlow MLP model, and runs live gesture prediction through a webcam.

## Demo Video

[![Demo Video](assets/demo-thumbnail.jpg)](https://youtu.be/CrZSGM35mRQ)

You can also find the local demo file at [`assets/demo.mp4`](assets/demo.mp4).

## Project Overview

The system follows a simple computer vision and machine learning pipeline:

1. Collect hand landmark samples from a webcam.
2. Label each sample as `up`, `down`, `left`, or `right`.
3. Train a neural network on the landmark coordinates.
4. Run real-time gesture recognition.
5. Map recognized gestures into drone movement commands.

## Features

- Real-time webcam-based hand tracking
- MediaPipe 21-point hand landmark extraction
- Custom dataset collection script
- TensorFlow/Keras MLP gesture classifier
- Live gesture prediction with confidence score
- Demo media and project report included
- English and Turkish documentation

## Repository Structure

```text
Hand-Gesture-Controlled-Drone/
  assets/
    demo.mp4
    demo-thumbnail.jpg
  data/
    README.md
  docs/
    project-report.docx
  models/
    README.md
  src/
    collect_landmarks.py
    train_model.py
    realtime_gesture_demo.py
  .gitignore
  LICENSE
  README.md
  requirements.txt
```

## Installation

```bash
git clone https://github.com/EmirhanSertel/Hand-Gesture-Controlled-Drone.git
cd Hand-Gesture-Controlled-Drone
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

## Usage

### 1. Collect the Dataset

```bash
python src/collect_landmarks.py
```

Keyboard labels:

| Key | Label |
| --- | --- |
| `u` | `up` |
| `d` | `down` |
| `r` | `right` |
| `l` | `left` |
| `q` | quit |

The generated dataset is saved as:

```text
data/hand_landmarks.csv
```

### 2. Train the Model

```bash
python src/train_model.py
```

Generated outputs:

```text
models/gesture_mlp_model.h5
models/label_map.json
assets/training_curves.png
```

### 3. Run Real-Time Gesture Recognition

```bash
python src/realtime_gesture_demo.py
```

Press `q` to close the camera window.

## Gesture Command Mapping

| Gesture | Intended Drone Command |
| --- | --- |
| `up` | Move forward / ascend depending on drone mapping |
| `down` | Move backward / descend depending on drone mapping |
| `left` | Move left |
| `right` | Move right |

The current repository focuses on the hand gesture recognition layer. A real drone integration can be added by connecting the predicted labels to a drone SDK such as DJI Tello, DroneKit, or MAVLink/PyMAVLink.

## Technologies

- Python
- OpenCV
- MediaPipe
- TensorFlow / Keras
- NumPy
- Pandas
- scikit-learn
- Matplotlib

## Team

- Emirhan Sertel
- Alper Ceylan
- Ahmet Bugra Kaplan

## Notes

The dataset and model can be regenerated with the scripts in `src/`. If you already have a collected dataset or trained model, place them under `data/` and `models/` with the filenames shown above.

---

# El Hareketi Kontrollü Drone

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarks-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-MLP-ff6f00)
![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20Camera-green)

Bu proje, el yön hareketlerini gerçek zamanlı olarak algılar ve bu hareketleri drone kontrol katmanında kullanılabilecek yön komutlarına dönüştürür. Projede MediaPipe Hands ile 21 el landmark noktası çıkarılır, TensorFlow tabanlı hafif bir MLP modeli eğitilir ve web kamera üzerinden canlı hareket tahmini yapılır.

## Demo Videosu

[![Demo Videosu](assets/demo-thumbnail.jpg)](https://youtu.be/CrZSGM35mRQ)

Yerel demo dosyası ayrıca [`assets/demo.mp4`](assets/demo.mp4) konumunda bulunur.

## Proje Özeti

Sistem temel olarak şu akışla çalışır:

1. Web kamera ile el landmark verileri toplanır.
2. Her örnek `up`, `down`, `left` veya `right` olarak etiketlenir.
3. Landmark koordinatlarıyla bir sinir ağı eğitilir.
4. Gerçek zamanlı el hareketi tanıma yapılır.
5. Algılanan hareketler drone yön komutlarına eşlenir.

## Özellikler

- Web kamera ile gerçek zamanlı el takibi
- MediaPipe 21 noktalı el landmark çıkarımı
- Özel veri seti toplama scripti
- TensorFlow/Keras MLP hareket sınıflandırıcı
- Güven skoru ile canlı hareket tahmini
- Demo medya ve proje raporu
- İngilizce ve Türkçe dokümantasyon

## Kurulum

```bash
git clone https://github.com/EmirhanSertel/Hand-Gesture-Controlled-Drone.git
cd Hand-Gesture-Controlled-Drone
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS/Linux için:

```bash
source .venv/bin/activate
```

## Kullanım

### 1. Veri Setini Toplama

```bash
python src/collect_landmarks.py
```

Klavye etiketleri:

| Tuş | Etiket |
| --- | --- |
| `u` | `up` |
| `d` | `down` |
| `r` | `right` |
| `l` | `left` |
| `q` | çıkış |

Oluşturulan veri seti şuraya kaydedilir:

```text
data/hand_landmarks.csv
```

### 2. Modeli Eğitme

```bash
python src/train_model.py
```

Oluşturulan çıktılar:

```text
models/gesture_mlp_model.h5
models/label_map.json
assets/training_curves.png
```

### 3. Gerçek Zamanlı Hareket Tanıma

```bash
python src/realtime_gesture_demo.py
```

Kamera penceresini kapatmak için `q` tuşuna basın.

## Hareket-Komut Eşleşmesi

| Hareket | Hedeflenen Drone Komutu |
| --- | --- |
| `up` | Drone eşlemesine göre ileri gitme / yükselme |
| `down` | Drone eşlemesine göre geri gitme / alçalma |
| `left` | Sola gitme |
| `right` | Sağa gitme |

Bu repo el hareketi tanıma katmanına odaklanır. Gerçek drone entegrasyonu için tahmin edilen etiketler DJI Tello, DroneKit veya MAVLink/PyMAVLink gibi bir drone SDK'sına bağlanabilir.

## Kullanılan Teknolojiler

- Python
- OpenCV
- MediaPipe
- TensorFlow / Keras
- NumPy
- Pandas
- scikit-learn
- Matplotlib

## Ekip

- Emirhan Sertel
- Alper Ceylan
- Ahmet Bugra Kaplan

## Notlar

Veri seti ve model `src/` klasöründeki scriptlerle yeniden üretilebilir. Hazır veri seti veya eğitilmiş model varsa yukarıdaki dosya adlarıyla `data/` ve `models/` klasörlerine eklenmelidir.
