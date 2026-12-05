import os
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.models import Sequential
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import *
import requests
import time

# ==========================================
# 1. System Configuration
# ==========================================
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB limit
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- Model Constants ---
IMAGE_HEIGHT, IMAGE_WIDTH = 128, 128
SEQUENCE_LENGTH = 20
CLASSES_LIST = ["NonViolence", "Violence"]
MODEL_PATH = 'sentinel_final.weights.h5'

# --- Telegram Config ---
# Read from the environment so no secret lives in the repository.
# Leave them unset to run without alerts.
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
LAST_ALERT_TIME = 0
ALERT_COOLDOWN = 3  # Seconds to prevent spamming


# ==========================================
# 2. Alert System (Text Only)
# ==========================================
def send_telegram_alert(video_name):
    """ Sends a text alert to Telegram when violence is detected. """
    global LAST_ALERT_TIME
    if not TELEGRAM_TOKEN or not CHAT_ID:
        return
    current_time = time.time()

    # Anti-Spam Check (Prevents sending too many messages)
    if current_time - LAST_ALERT_TIME > ALERT_COOLDOWN:
        msg = f"🚨 **Security Alert!** \n\n⚠️ Violence Detected via SentinelAI.\n📂 Source: {video_name}\n⏰ Time: Just Now"
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        data = {"chat_id": CHAT_ID, "text": msg, "parse_mode": "Markdown"}

        try:
            requests.post(url, data=data, timeout=10)
            print("✅ Telegram Alert Sent!")
            LAST_ALERT_TIME = current_time
        except Exception as e:
            print(f"❌ Failed to send Telegram alert: {e}")


# ==========================================
# 3. Model Architecture (EfficientNet + LSTM)
# ==========================================
def build_model_structure():
    # Clear backend session to avoid naming conflicts
    tf.keras.backend.clear_session()

    # A. Base CNN (EfficientNetB0)
    cnn_base = EfficientNetB0(
        include_top=False,
        weights=None,
        input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    )
    cnn_base.trainable = True

    # B. Sequential Model (Wrapper)
    model = Sequential([
        # Input Layer
        Input(shape=(SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, 3)),

        # Preprocessing: Rescale pixel values
        TimeDistributed(Lambda(lambda x: x * 255.0)),

        # Feature Extraction
        TimeDistributed(cnn_base),
        TimeDistributed(GlobalAveragePooling2D()),

        # Temporal Analysis (Bi-Directional LSTM)
        Bidirectional(LSTM(64, return_sequences=False)),

        # Classification Head
        Dropout(0.4),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(len(CLASSES_LIST), activation='softmax')
    ])

    return model


# --- Load Weights on Startup ---
print("⏳ Building Architecture & Loading Weights...")
try:
    model = build_model_structure()
    print(f"⏳ Loading raw weights from {MODEL_PATH}...")
    model.load_weights(MODEL_PATH)
    print("✅ Model is Ready! (Weights Loaded Successfully)")
except Exception as e:
    print("\n" + "=" * 50)
    print("❌ FATAL ERROR: Could not load weights.")
    print(f"Details: {e}")
    print("=" * 50 + "\n")


# ==========================================
# 4. Video Preprocessing Pipeline
# ==========================================
def prepare_single_video(video_path):
    frames_list = []
    video_reader = cv2.VideoCapture(video_path)
    video_frames_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))

    # Basic Validation
    if video_frames_count == 0:
        video_reader.release()
        return None

    # Calculate skip window to get uniform samples
    skip_frames_window = max(int(video_frames_count / SEQUENCE_LENGTH), 1)

    for frame_counter in range(SEQUENCE_LENGTH):
        video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_counter * skip_frames_window)
        success, frame = video_reader.read()
        if not success:
            break

        # Resize & Normalize
        resized_frame = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
        normalized_frame = resized_frame / 255.0
        frames_list.append(normalized_frame)

    video_reader.release()

    # Ensure we have exactly SEQUENCE_LENGTH frames
    if len(frames_list) == SEQUENCE_LENGTH:
        return np.expand_dims(np.array(frames_list), axis=0)
    return None


# ==========================================
# 5. Flask Routes & Logic
# ==========================================
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Check if file exists in request
        if 'video_file' not in request.files:
            return redirect(request.url)

        file = request.files['video_file']

        if file.filename == '':
            return redirect(request.url)

        if file:
            # Save file safely
            filename = secure_filename(file.filename)
            video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(video_path)

            # Preprocess the video
            processed_input = prepare_single_video(video_path)

            if processed_input is not None:
                try:
                    # --- AI Inference ---
                    predictions = model.predict(processed_input)[0]
                    violence_score = predictions[1]  # Class 1 is Violence

                    # Log for debugging
                    print(f"🔍 Analysis: Safe={predictions[0]:.2f}, Violence={predictions[1]:.2f}")

                    # Decision Threshold
                    threshold = 0.70

                    if violence_score > threshold:
                        label = "VIOLENCE DETECTED ⚠️"
                        color = "#ff4d4d"
                        confidence = round(violence_score * 100, 2)
                        icon = "🚨"

                        # 🔥 The Surprise: Send Text Alert Only 🔥
                        send_telegram_alert(filename)

                    else:
                        label = "SAFE SCENE ✅"
                        color = "#2ecc71"
                        confidence = round(predictions[0] * 100, 2)
                        icon = "🛡️"

                    return render_template('index.html', prediction=label, color=color, conf=confidence,
                                           video_name=filename, icon=icon)

                except Exception as e:
                    return render_template('index.html', error=f"Internal Error: {e}")
            else:
                return render_template('index.html', error="Video processing failed (Corrupt or too short).")

    return render_template('index.html')


if __name__ == '__main__':
    # Running in debug mode
    app.run(debug=True, use_reloader=False)