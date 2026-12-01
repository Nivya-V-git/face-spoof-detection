
from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import threading
import time

from collections import deque
from pathlib import Path
from tensorflow.keras.models import load_model


# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "model.h5"

PROTOTXT_PATH = (
    BASE_DIR / "face_detection_files" / "deploy.prototxt"
)

CAFFEMODEL_PATH = (
    BASE_DIR / "face_detection_files"
    / "res10_300x300_ssd_iter_140000.caffemodel"
)

# Check required files before starting the application
for required_file in [
    MODEL_PATH,
    PROTOTXT_PATH,
    CAFFEMODEL_PATH
]:
    if not required_file.exists():
        raise FileNotFoundError(
            f"Required file not found: {required_file}"
        )

# Load trained MobileNetV2 model
model = load_model(str(MODEL_PATH))

# Load OpenCV DNN face detector
face_net = cv2.dnn.readNetFromCaffe(
    str(PROTOTXT_PATH),
    str(CAFFEMODEL_PATH)
)


# --------------------------------------------------
# 2. THRESHOLDS AND TEMPORAL SETTINGS
# --------------------------------------------------

FACE_CONFIDENCE_THRESHOLD = 0.5

MODEL_THRESHOLD = 0.5
TEXTURE_THRESHOLD = 15.0
GLARE_THRESHOLD = 3.0

GLARE_PIXEL_THRESHOLD = 200

PREDICTION_HISTORY_SIZE = 15
DECISION_HISTORY_SIZE = 5

FRAME_WIDTH = 300
FRAME_HEIGHT = 300

FACE_INPUT_SIZE = 224
TEXTURE_INPUT_SIZE = 200


# --------------------------------------------------
# 3. SHARED STATUS
# --------------------------------------------------

status_lock = threading.Lock()

latest_status = {
    "label": "Detecting...",
    "confidence": 0.0,
    "glare_percent": 0.0,
    "texture": 0.0,
    "suggestion": "Align your face with the camera"
}


def update_status(new_status):
    global latest_status

    with status_lock:
        latest_status = new_status.copy()


# --------------------------------------------------
# 4. FACE PREPROCESSING
# --------------------------------------------------

def preprocess_face(face_roi):

    # OpenCV uses BGR; convert to RGB for model input
    face_rgb = cv2.cvtColor(
        face_roi,
        cv2.COLOR_BGR2RGB
    )

    # Resize to MobileNetV2 input dimensions
    face_resized = cv2.resize(
        face_rgb,
        (FACE_INPUT_SIZE, FACE_INPUT_SIZE)
    )

    # Normalize pixel values to [0, 1]
    face_normalized = (
        face_resized.astype(np.float32) / 255.0
    )

    return np.expand_dims(face_normalized, axis=0)


# --------------------------------------------------
# 5. TEXTURE ANALYSIS
# --------------------------------------------------

def texture_variance(face_roi):

    gray = cv2.cvtColor(
        face_roi,
        cv2.COLOR_BGR2GRAY
    )

    gray_resized = cv2.resize(
        gray,
        (TEXTURE_INPUT_SIZE, TEXTURE_INPUT_SIZE)
    )

    laplacian = cv2.Laplacian(
        gray_resized,
        cv2.CV_64F
    )

    texture_score = laplacian.var()

    return float(texture_score)


# --------------------------------------------------
# 6. GLARE DETECTION
# --------------------------------------------------

def glare_detection(face_roi):

    gray = cv2.cvtColor(
        face_roi,
        cv2.COLOR_BGR2GRAY
    )

    overexposed_pixels = np.sum(
        gray > GLARE_PIXEL_THRESHOLD
    )

    total_pixels = gray.size

    if total_pixels == 0:
        return 0.0

    glare_percentage = (
        overexposed_pixels / total_pixels
    ) * 100.0

    return float(glare_percentage)


# --------------------------------------------------
# 7. USER-FACING SUGGESTIONS
# --------------------------------------------------

def generate_suggestion(
    face_roi,
    final_label,
    smoothed_probability,
    texture_score,
    glare_percentage
):

    gray = cv2.cvtColor(
        face_roi,
        cv2.COLOR_BGR2GRAY
    )

    brightness = float(np.mean(gray))

    if brightness < 50:
        return "Improve lighting"

    if brightness > 220:
        return "Reduce overexposure"

    if glare_percentage >= GLARE_THRESHOLD:
        return "Avoid bright reflections"

    if (
        texture_score <= TEXTURE_THRESHOLD
        and final_label == "SPOOF"
    ):
        return "Move closer to the camera"

    if 0.4 <= smoothed_probability <= 0.6:
        return "Hold steady and look directly at the camera"

    if final_label == "REAL":
        return "Authentic face detected"

    return "One or more liveness checks failed"


# --------------------------------------------------
# 8. STRICT MULTI-CUE FUSION
# --------------------------------------------------

def fusion_decision(
    model_probability,
    texture_score,
    glare_percentage
):

    model_is_real = (
        model_probability > MODEL_THRESHOLD
    )

    texture_is_real = (
        texture_score > TEXTURE_THRESHOLD
    )

    glare_is_acceptable = (
        glare_percentage < GLARE_THRESHOLD
    )

    # Strict logical AND:
    # All three cues must indicate REAL

    if (
        model_is_real
        and texture_is_real
        and glare_is_acceptable
    ):
        return "REAL"

    return "SPOOF"


# --------------------------------------------------
# 9. REAL-TIME WEBCAM PROCESSING
# --------------------------------------------------

def generate_frames():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        update_status({
            "label": "Camera unavailable",
            "confidence": 0.0,
            "glare_percent": 0.0,
            "texture": 0.0,
            "suggestion": "Check your webcam connection"
        })

        camera.release()
        return

    # Temporal smoothing: last 15 predictions
    prediction_buffer = deque(
        maxlen=PREDICTION_HISTORY_SIZE
    )

    # Majority voting: last 5 fusion decisions
    decision_buffer = deque(
        maxlen=DECISION_HISTORY_SIZE
    )

    try:

        while True:

            success, frame = camera.read()

            if not success:
                update_status({
                    "label": "Camera error",
                    "confidence": 0.0,
                    "glare_percent": 0.0,
                    "texture": 0.0,
                    "suggestion": "Check your webcam"
                })
                break

            height, width = frame.shape[:2]

            # --------------------------------------
            # FACE DETECTION USING OPENCV DNN
            # --------------------------------------

            resized_frame = cv2.resize(
                frame,
                (FRAME_WIDTH, FRAME_HEIGHT)
            )

            blob = cv2.dnn.blobFromImage(
                resized_frame,
                1.0,
                (FRAME_WIDTH, FRAME_HEIGHT),
                (104.0, 177.0, 123.0)
            )

            face_net.setInput(blob)

            detections = face_net.forward()

            # Select the highest-confidence detected face
            best_detection = None
            best_confidence = 0.0

            for i in range(detections.shape[2]):

                detection_confidence = float(
                    detections[0, 0, i, 2]
                )

                if (
                    detection_confidence
                    > FACE_CONFIDENCE_THRESHOLD
                    and detection_confidence
                    > best_confidence
                ):

                    best_confidence = detection_confidence
                    best_detection = detections[0, 0, i, 3:7]

            # --------------------------------------
            # NO FACE DETECTED
            # --------------------------------------

            if best_detection is None:

                prediction_buffer.clear()
                decision_buffer.clear()

                current_status = {
                    "label": "No face",
                    "confidence": 0.0,
                    "glare_percent": 0.0,
                    "texture": 0.0,
                    "suggestion": "Show your face to the camera"
                }

                update_status(current_status)

                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            else:

                # ----------------------------------
                # FACE REGION EXTRACTION
                # ----------------------------------

                box = best_detection * np.array([
                    width,
                    height,
                    width,
                    height
                ])

                x, y, x2, y2 = box.astype(int)

                # Expand bounding box by 10 pixels
                x = max(0, x - 10)
                y = max(0, y - 10)

                x2 = min(width, x2 + 10)
                y2 = min(height, y2 + 10)

                face_roi = frame[y:y2, x:x2]

                if face_roi.size == 0:
                    continue

                # ----------------------------------
                # MOBILE NET V2 PREDICTION
                # ----------------------------------

                model_input = preprocess_face(face_roi)

                prediction = model.predict(
                    model_input,
                    verbose=0
                )

                # Paper defines sigmoid output as
                # probability of REAL
                model_probability = float(
                    prediction[0][0]
                )

                # Average the last 15 predictions
                prediction_buffer.append(
                    model_probability
                )

                smoothed_probability = float(
                    np.mean(prediction_buffer)
                )

                model_confidence = max(
                    smoothed_probability,
                    1.0 - smoothed_probability
                )

                model_label = (
                    "REAL"
                    if smoothed_probability > MODEL_THRESHOLD
                    else "SPOOF"
                )

                # ----------------------------------
                # TEXTURE ANALYSIS
                # ----------------------------------

                texture_score = texture_variance(
                    face_roi
                )

                # ----------------------------------
                # GLARE DETECTION
                # ----------------------------------

                glare_percentage = glare_detection(
                    face_roi
                )

                # ----------------------------------
                # THREE-CUE FUSION
                # ----------------------------------

                fusion_label = fusion_decision(
                    smoothed_probability,
                    texture_score,
                    glare_percentage
                )

                # ----------------------------------
                # MAJORITY VOTING
                # ----------------------------------

                decision_buffer.append(fusion_label)

                final_label = fusion_label

                if len(decision_buffer) == DECISION_HISTORY_SIZE:

                    real_votes = decision_buffer.count("REAL")
                    spoof_votes = decision_buffer.count("SPOOF")

                    if real_votes > spoof_votes:
                        final_label = "REAL"

                    elif spoof_votes > real_votes:
                        final_label = "SPOOF"

                    # On a tie, retain current fusion decision

                # ----------------------------------
                # USER SUGGESTION
                # ----------------------------------

                suggestion = generate_suggestion(
                    face_roi,
                    final_label,
                    smoothed_probability,
                    texture_score,
                    glare_percentage
                )

                # ----------------------------------
                # UPDATE STATUS
                # ----------------------------------

                current_status = {
                    "label": final_label,
                    "confidence": round(
                        model_confidence, 3
                    ),
                    "glare_percent": round(
                        glare_percentage, 2
                    ),
                    "texture": round(
                        texture_score, 2
                    ),
                    "suggestion": suggestion
                }

                update_status(current_status)

                # ----------------------------------
                # DRAW RESULT ON VIDEO FRAME
                # ----------------------------------

                color = (
                    (0, 255, 0)
                    if final_label == "REAL"
                    else (0, 0, 255)
                )

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"{final_label} | Confidence: "
                    f"{model_confidence * 100:.1f}%",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                # Debug information
                print(
                    f"Model: {model_label} | "
                    f"Probability: {smoothed_probability:.3f} | "
                    f"Texture: {texture_score:.2f} | "
                    f"Glare: {glare_percentage:.2f}% | "
                    f"Fusion: {fusion_label} | "
                    f"Final: {final_label}"
                )

            # --------------------------------------
            # STREAM VIDEO FRAME
            # --------------------------------------

            encoded, buffer = cv2.imencode(
                ".jpg",
                frame
            )

            if not encoded:
                continue

            frame_bytes = buffer.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )

    finally:
        camera.release()


# --------------------------------------------------
# 10. FLASK ROUTES
# --------------------------------------------------

@app.route("/")
def index():

    return render_template("index.html")


@app.route("/video")
def video():

    return Response(
        generate_frames(),
        mimetype=(
            "multipart/x-mixed-replace; boundary=frame"
        )
    )


@app.route("/get_status")
def get_status():

    with status_lock:
        return jsonify(latest_status.copy())


# --------------------------------------------------
# 11. APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
