import cv2
import numpy as np
import onnxruntime as ort
import face_recognition


MODEL_PATH = "anti_spoof_model/minifasnet_v2.onnx"

# ============================================================
# LOAD MODEL
# ============================================================

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("Model loaded!")
print("Input:", input_name)
print("Output:", output_name)


# ============================================================
# SOFTMAX
# ============================================================

def softmax(x):
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


# ============================================================
# 2.7X FACE CROP
# ============================================================

def get_2_7x_crop(frame, face_location):

    top, right, bottom, left = face_location

    face_width = right - left
    face_height = bottom - top

    # Face center
    center_x = (left + right) // 2
    center_y = (top + bottom) // 2

    # 2.7x expansion
    crop_width = int(face_width * 2.7)
    crop_height = int(face_height * 2.7)

    x1 = center_x - crop_width // 2
    y1 = center_y - crop_height // 2
    x2 = center_x + crop_width // 2
    y2 = center_y + crop_height // 2

    # Keep crop inside image
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)

    crop = frame[y1:y2, x1:x2]

    return crop, (x1, y1, x2, y2)


# ============================================================
# ANTI-SPOOF PREDICTION
# ============================================================

def predict(face_crop):

    # Resize to model input
    img = cv2.resize(face_crop, (80, 80))

    # BGR -> float32 [0,1]
    img = img.astype(np.float32) / 255.0

    # HWC -> CHW
    img = np.transpose(img, (2, 0, 1))

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Inference
    output = session.run(
        [output_name],
        {input_name: img}
    )[0][0]

    probabilities = softmax(output)

    live_score = probabilities[0]
    print_score = probabilities[1]
    replay_score = probabilities[2]

    predicted_class = int(np.argmax(probabilities))

    return (
        output,
        probabilities,
        predicted_class,
        live_score,
        print_score,
        replay_score
    )


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print()
print("Camera started.")
print("Face detection + 2.7X crop enabled.")
print("Press Q to quit.")
print()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read camera.")
        break

    # --------------------------------------------------------
    # FACE DETECTION
    # --------------------------------------------------------

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(
        rgb,
        model="hog"
    )

    # --------------------------------------------------------
    # NO FACE
    # --------------------------------------------------------

    if len(face_locations) == 0:

        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        cv2.imshow(
            "Anti-Spoof 2.7X Test",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        continue

    # --------------------------------------------------------
    # USE FIRST FACE
    # --------------------------------------------------------

    face_location = face_locations[0]

    top, right, bottom, left = face_location

    # --------------------------------------------------------
    # CREATE 2.7X CROP
    # --------------------------------------------------------

    crop, crop_box = get_2_7x_crop(
        frame,
        face_location
    )

    if crop.size == 0:
        continue

    # --------------------------------------------------------
    # ANTI-SPOOF
    # --------------------------------------------------------

    raw, prob, pred, live, print_attack, replay = predict(crop)

    # --------------------------------------------------------
    # DRAW ORIGINAL FACE BOX
    # --------------------------------------------------------

    cv2.rectangle(
        frame,
        (left, top),
        (right, bottom),
        (255, 255, 0),
        2
    )

    # --------------------------------------------------------
    # DRAW 2.7X CROP BOX
    # --------------------------------------------------------

    x1, y1, x2, y2 = crop_box

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 0, 255),
        2
    )

    # --------------------------------------------------------
    # DISPLAY SCORES
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"LIVE: {live * 100:.2f}%",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"PRINT: {print_attack * 100:.2f}%",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"REPLAY: {replay * 100:.2f}%",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    if pred == 0:
        status = "LIVE"
    elif pred == 1:
        status = "PRINT SPOOF"
    else:
        status = "REPLAY SPOOF"

    cv2.putText(
        frame,
        f"STATUS: {status}",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # SHOW
    # --------------------------------------------------------

    cv2.imshow(
        "Anti-Spoof 2.7X Test",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()