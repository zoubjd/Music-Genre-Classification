# 🎵 GTZAN Music Genre Classification

This project explores **music genre classification** using both **traditional machine learning algorithms** and **deep learning techniques**, including **transfer learning** with MobileNetV2.
It is based on the **GTZAN dataset**, a classic benchmark for music genre recognition.

---

## 🧠 Project Overview

The goal of this project is to predict the **genre of a song** based on its extracted audio features and spectrogram images.

We built and compared multiple models:

1. **Decision Tree Classifier** (baseline)
2. **Random Forest Classifier** (ensemble learning)
3. **Convolutional Neural Network (CNN)** built from scratch
4. **Transfer Learning** using **MobileNetV2 (pretrained on ImageNet)**

The project also includes **data visualization** and **comparative performance analysis** between 3-second and 30-second audio feature datasets.

---

## 📊 Dataset

We used the **GTZAN Genre Collection**, consisting of:

* **10 genres:** blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock
* **1000 audio tracks** (100 per genre)
* **Two feature versions:**

  * `features_3_sec.csv` → Short 3-second clips
  * `features_30_sec.csv` → Full 30-second samples
* **Spectrogram images** used for CNN and transfer learning

---

## ⚙️ Tech Stack

| Category          | Tools                                               |
| ----------------- | --------------------------------------------------- |
| **Languages**     | Python                                              |
| **Libraries**     | Pandas, NumPy, Matplotlib, scikit-learn, TensorFlow |
| **ML Algorithms** | Decision Tree, Random Forest                        |
| **Deep Learning** | CNN, MobileNetV2 (Transfer Learning)                |

---

## 🚀 Models and Results

| Model                           | Dataset            | Accuracy |
| ------------------------------- | ------------------ | -------- |
| Decision Tree                   | 3 sec features     | ~64%      |
| Random Forest                   | 3 sec features     | ~87%      |
| Decision Tree                   | 30 sec features    | ~49%      |
| Random Forest                   | 30 sec features    | ~70%      |
| CNN (Custom)                    | Spectrogram images | ~80%      |
| Transfer Learning (MobileNetV2) | Spectrogram images | ~71%      |

> 🧩 Note: The transfer model underperformed, likely due to the dataset size, preprocessing differences, or hyperparameter sensitivity.

---


## 🧩 How to Run

1. Clone this repository

   ```bash
   git clone https://github.com/<your-username>/music-genre-classification.git
   cd music-genre-classification
   ```

2. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

3. Run the notebook or script

   ```bash
   python main.py
   ```

---

## 📦 Requirements

```
pandas
numpy
matplotlib
scikit-learn
tensorflow
```


## 💡 Insights

* Tree-based models perform surprisingly well with simple statistical features.
* Deep learning requires more **careful preprocessing and balanced datasets**.
* Transfer learning from vision models can work, but may need **feature adaptation** for audio spectrograms.

