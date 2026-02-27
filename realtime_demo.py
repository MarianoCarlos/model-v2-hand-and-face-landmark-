import cv2
import time
from collections import deque, Counter
from landmark_extractor import HandLandmarkExtractor
from onnx_infer import SignONNX

# -------------------------
# Initialize
# -------------------------

extractor = HandLandmarkExtractor(static_image_mode=False)

model = SignONNX(
    "output_static_v4/model/sign_model.onnx",
    "output_static_v4/labels.json",
    "output_static_v4/mean.npy",
    "output_static_v4/std.npy"
)

cap = cv2.VideoCapture(0)

# -------------------------
# Word Buffer Config
# -------------------------

sentence = []
last_added_word = None
last_word_time = 0
WORD_COOLDOWN = 1.2   # seconds

CLEAR_STABLE_FRAMES = 8

# -------------------------
# Stabilization
# -------------------------

history = deque(maxlen=10)
current_label = ""
switch_counter = 0
SWITCH_THRESHOLD = 5

# -------------------------
# FPS
# -------------------------

last_time = time.time()
fps_history = deque(maxlen=10)

# -------------------------
# Main Loop
# -------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    features = extractor.extract(frame)

    # -------------------------
    # Prediction
    # -------------------------

    if features is not None:
        label, conf, _ = model.predict(features)

        if label != "Unknown" and conf > 0.80:
            history.append(label)
        else:
            history.clear()
    else:
        history.clear()

    # -------------------------
    # Stabilize Label
    # -------------------------

    if history:
        most_common, count = Counter(history).most_common(1)[0]

        if most_common != current_label:
            switch_counter += 1
            if switch_counter >= SWITCH_THRESHOLD:
                current_label = most_common
                switch_counter = 0
        else:
            switch_counter = 0

    # -------------------------
    # Sentence Builder Logic
    # -------------------------

    current_time = time.time()

    if current_label == "Clear":
        if history.count("Clear") >= CLEAR_STABLE_FRAMES:
            sentence = []
            print("🧹 Sentence Cleared")
            last_added_word = None
            history.clear()
            time.sleep(0.5)  # small delay to prevent retrigger

    elif current_label and current_label != "Unknown":

        if (
            current_label != last_added_word and
            current_time - last_word_time > WORD_COOLDOWN
        ):
            sentence.append(current_label)
            last_added_word = current_label
            last_word_time = current_time
            print("Added:", current_label)

    # -------------------------
    # FPS
    # -------------------------

    current_time = time.time()
    fps = 1 / (current_time - last_time)
    last_time = current_time

    fps_history.append(fps)
    smooth_fps = sum(fps_history) / len(fps_history)

    # -------------------------
    # Display
    # -------------------------

    cv2.putText(
        frame,
        "Sentence:",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        " ".join(sentence),
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"FPS: {smooth_fps:.1f}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.imshow("Word-Level Sign Recognition (Test Mode)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
