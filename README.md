<div align="center">

# 🛡️ SentinelAI

### Violence detection in video with EfficientNetB0 + Bidirectional LSTM

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.7-5C3EE8?logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.3-000000?logo=flask&logoColor=white)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-97.17%25-2ea44f)

Deep Learning course project · Tafila Technical University · First semester 2025/2026

</div>

---

SentinelAI watches a short video clip and decides whether it shows violence. A CNN reads every frame for what is in it; a recurrent layer reads the sequence for how it moves. Detections are shown in a web dashboard and can be pushed to an operator over Telegram.

## Results

Evaluated on a held-out test set of **600 videos** (300 violence, 300 non-violence):

| Metric | Score |
|---|---:|
| **Accuracy** | **97.17%** (583 / 600) |
| Precision (violence) | 0.97 |
| Recall (violence) | 0.97 |
| F1-score | 0.97 |

**Confusion matrix**

| | Predicted: Non-violence | Predicted: Violence |
|---|---:|---:|
| **Actual: Non-violence** | 291 | 9 |
| **Actual: Violence** | 8 | 292 |

### Architecture comparison

Three backbones were trained on the same data before choosing one:

| Backbone + LSTM | Test accuracy | Precision | Recall | Verdict |
|---|---:|---:|---:|---|
| ResNet50 | 78.17% | 0.79 | 0.77 | Too heavy for real-time use, plateaued early |
| MobileNetV2 | 95.17% | 0.94 | 0.96 | Fast, but overfit to backgrounds and lighting |
| **EfficientNetB0** | **97.17%** | **0.97** | **0.97** | **Selected:** best accuracy at real-time speed |

> The full analysis, learning curves and error analysis are in [`Report_DeepLearning_Project_Final.pdf`](Report_DeepLearning_Project_Final.pdf). The output saved in `EfficientNet Code.ipynb` is from an earlier evaluation run (95.76%); the figures above are from the final run documented in the report.

## How it works

```mermaid
flowchart LR
    V["Video clip"] --> S["Sample 20 frames<br/>resize 128×128, scale 0–1"]
    S --> C["EfficientNetB0<br/>per frame (TimeDistributed)"]
    C --> P["Global average pooling"]
    P --> L["Bidirectional LSTM (64)"]
    L --> H["Dropout → Dense 64 → Dropout"]
    H --> O{"P(violence) > 0.70?"}
    O -- yes --> A["🚨 Dashboard alert + Telegram"]
    O -- no --> N["✅ Safe scene"]
```

- **Spatial:** EfficientNetB0 pre-trained on ImageNet. Only the **last 20 layers** are unfrozen, so early layers keep generic edge and texture features while deep layers adapt to violent postures.
- **Temporal:** a Bidirectional LSTM reads the 20 frame embeddings in both directions, so the decision is based on motion rather than a single pose.
- **Training:** Adam with `ReduceLROnPlateau`, dropout for regularisation, and sequence-level augmentation (flips, brightness and contrast applied identically across all 20 frames so motion stays consistent).

## Dataset

[Real Life Violence Situations](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset): **2,000 videos**, balanced 1,000 violence / 1,000 non-violence, covering street surveillance and indoor scenes.

## Engineering challenges

| Problem | Fix | Effect |
|---|---|---|
| Loading all videos as Float32 tensors hit **42 GB RAM** on a **30 GB** Kaggle limit and crashed the kernel | Lazy-loading generators that stream batches from disk | Dataset no longer held in memory |
| Tensors still too large per batch | Float32 → Float16 mixed precision | ~50% less memory, same convergence |
| Slow iteration on one GPU | `tf.distribute.MirroredStrategy` on **2× Tesla T4** | ~2× faster training |
| Kaggle and local environments differed | Rebuilt the architecture locally and loaded only the trained weights | Identical behaviour in deployment |

## Run it locally

```bash
git clone https://github.com/MohHassoun/SentinelAI-Violence-Detection.git
cd SentinelAI-Violence-Detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Optional: Telegram alerts
export TELEGRAM_TOKEN="your-bot-token"
export TELEGRAM_CHAT_ID="your-chat-id"

python ENet.py
```

Open http://127.0.0.1:5000, upload a clip (up to 50 MB) and the dashboard shows the verdict and confidence. Without the Telegram variables the app runs normally and simply skips the alert.

## Repository layout

| Path | Contents |
|---|---|
| `ENet.py` | Flask app: rebuilds the model, loads weights, runs inference, sends alerts |
| `sentinel_final.weights.h5` | Trained weights for the EfficientNetB0 + Bi-LSTM model |
| `EfficientNet Code.ipynb` | Training and evaluation of the selected model |
| `ResNet And MobileNet Code.ipynb` | Training of the two baseline models |
| `templates/`, `static/` | Dashboard UI |
| `Report_DeepLearning_Project_Final.pdf` | Full project report |
| `SentinelAI_Intelligent_Violence_Detection_System.pdf` | Presentation slides |

## Team

- **Osaid Al-Hawamdeh**: [@OsaidZiad04](https://github.com/OsaidZiad04)
- **Mohamed Hassouna**: [@MohHassoun](https://github.com/MohHassoun)
- **Hala Al-Awawdeh**

Supervised by **Dr. Mohammad Al-Mse'ideen**, Tafila Technical University.

> This is a fork of the team's original repository, [OsaidZiad04/SentinelAI-Violence-Detection](https://github.com/OsaidZiad04/SentinelAI-Violence-Detection).
