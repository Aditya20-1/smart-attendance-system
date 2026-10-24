import cv2
import face_recognition
import onnxruntime as ort
import numpy as np


MODEL_PATH = "anti_spoof_model/minifasnet_v2.onnx"


# ==========================================
# LOAD MODEL
# ==========================================

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("Anti-spoofing model loaded!")
print("Input:", input_name)
print("Output:", output_name)
print("\nMODEL INPUT INFO")
for inp in session.get_inputs():
    print("Name:", inp.name)
    print("Shape:", inp.shape)
    print("Type:", inp.type)

print("\nMODEL OUTPUT INFO")
for out in session.get_outputs():
    print("Name:", out.name)
    print("Shape:", out.shape)
    print("Type:", out.type)


# ==========================================
# SOFTMAX
# ==========================================

def softmax(x):
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


# ==========================================
# CAMERA
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print("Camera started.")
print("Press Q to quit.")


# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera.")
        break

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Detect face
    face_locations = face_recognition.face_locations(
        rgb_frame,
        model="hog"
    )

    for face_location in face_locations:

        top, right, bottom, left = face_location

        # ==================================
        # 2.7x FACE CROP
        # ==================================

        face_width = right - left
        face_height = bottom - top

        center_x = (left + right) / 2
        center_y = (top + bottom) / 2

        crop_width = face_width * 2.7
        crop_height = face_height * 2.7

        x1 = int(center_x - crop_width / 2)
        y1 = int(center_y - crop_height / 2)

        x2 = int(center_x + crop_width / 2)
        y2 = int(center_y + crop_height / 2)

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            continue


        # ==================================
        # PREPROCESS
        # ==================================

        # Model expects:
        # BGR
        # 80 x 80
        # float32
        # 0-1

        face = cv2.resize(
            face,
            (80, 80)
        )

        face = face.astype(
            np.float32
        ) / 255.0

        # HWC -> CHW
        face = np.transpose(
            face,
            (2, 0, 1)
        )

        # Add batch dimension
        face = np.expand_dims(
            face,
            axis=0
        )


        # ==================================
        # MODEL PREDICTION
        # ==================================
        # ==================================
        # MODEL PREDICTION
        # ==================================

        output = session.run(
            [output_name],
            {
                input_name: face
            }
        )[0]

        scores = output[0]

        print("RAW MODEL OUTPUT:", scores)
        print("MODEL ARGMAX:", np.argmax(scores))

        probabilities = softmax(scores)

        print("PROBABILITIES:", probabilities)


        # ==================================
        # CORRECT MINIFASNET CLASS MAPPING
        # ==================================

        # Class 0 = PRINT / SPOOF
        # Class 1 = LIVE / REAL
        # Class 2 = REPLAY / SPOOF

        print_probability = float(
            probabilities[0]
        )

        live_probability = float(
            probabilities[1]
        )

        replay_probability = float(
            probabilities[2]
        )


        # ==================================
        # RESULT
        # ==================================

        if live_probability >= 0.50:

            result = "REAL"

            confidence = live_probability * 100

        else:

            result = "SPOOF"

            confidence = max(
                print_probability,
                replay_probability
            ) * 100


        # ==================================
        # FACE BOX
        # ==================================

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )


        # ==================================
        # RESULT TEXT
        # ==================================

        cv2.putText(
            frame,
            f"{result} ({confidence:.1f}%)",
            (left, max(30, top - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )


        # ==================================
        # PROBABILITIES
        # ==================================

        cv2.putText(
            frame,
            f"Live: {live_probability * 100:.1f}%",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Print: {print_probability * 100:.1f}%",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Replay: {replay_probability * 100:.1f}%",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


    # ==========================================
    # SHOW CAMERA
    # ==========================================

    cv2.imshow(
        "Anti-Spoofing Test",
        frame
    )


    # ==========================================
    # QUIT
    # ==========================================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# CLEANUP
# ==========================================

cap.release()
cv2.destroyAllWindows()