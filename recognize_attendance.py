import cv2
import face_recognition
import pickle
import numpy as np
from datetime import datetime
import sqlite3
import onnxruntime as ort
import time


# =========================================================
# CONFIGURATION
# =========================================================

DB_NAME = "attendance.db"

ANTI_SPOOF_MODEL = "anti_spoof_model/minifasnet_v2.onnx"

FACE_MATCH_THRESHOLD = 0.45

ANTI_SPOOF_REAL_THRESHOLD = 0.50

CROP_SCALE = 2.7

INPUT_SIZE = (80, 80)


# =========================================================
# LIVENESS CONFIGURATION
# =========================================================

# Number of frames used to establish the initial face position
LIVENESS_BASELINE_FRAMES = 15

# Number of frames available for movement
LIVENESS_CHECK_FRAMES = 45

# Required change in normalized nose position
LIVENESS_MOVEMENT_THRESHOLD = 0.08

# Minimum face size for reliable liveness
MIN_FACE_SIZE = 80

# Maximum number of liveness attempts
MAX_LIVENESS_ATTEMPTS = 3


# =========================================================
# DATABASE
# =========================================================

conn = sqlite3.connect(DB_NAME)
cursor = conn.cursor()


# =========================================================
# LOAD FACE RECOGNITION MODEL
# =========================================================

with open("face_model.pkl", "rb") as f:
    data = pickle.load(f)

known_encodings = data["encodings"]
known_names = data["names"]


# =========================================================
# LOAD ANTI-SPOOFING MODEL
# =========================================================

print("\nLoading MiniFASNetV2 anti-spoofing model...")

spoof_session = ort.InferenceSession(
    ANTI_SPOOF_MODEL,
    providers=["CPUExecutionProvider"]
)

spoof_input_name = spoof_session.get_inputs()[0].name
spoof_output_name = spoof_session.get_outputs()[0].name

print("Anti-spoofing model loaded.")
print(f"Input : {spoof_input_name}")
print(f"Output: {spoof_output_name}")


# =========================================================
# SOFTMAX
# =========================================================

def softmax(x):

    x = x - np.max(x)

    exp_x = np.exp(x)

    return exp_x / np.sum(exp_x)


# =========================================================
# ANTI-SPOOF FACE CROP
# =========================================================

def crop_face(image, bbox, scale=2.7):

    src_h, src_w = image.shape[:2]

    x, y, box_w, box_h = bbox

    if box_w <= 0 or box_h <= 0:
        return None

    scale = min(
        (src_h - 1) / box_h,
        (src_w - 1) / box_w,
        scale
    )

    new_w = box_w * scale
    new_h = box_h * scale

    center_x = x + box_w / 2
    center_y = y + box_h / 2

    x1 = max(
        0,
        int(center_x - new_w / 2)
    )

    y1 = max(
        0,
        int(center_y - new_h / 2)
    )

    x2 = min(
        src_w - 1,
        int(center_x + new_w / 2)
    )

    y2 = min(
        src_h - 1,
        int(center_y + new_h / 2)
    )

    cropped = image[
        y1:y2 + 1,
        x1:x2 + 1
    ]

    if cropped.size == 0:
        return None

    cropped = cv2.resize(
        cropped,
        INPUT_SIZE
    )

    return cropped


# =========================================================
# ANTI-SPOOF PREDICTION
# =========================================================

def anti_spoof_predict(frame, face_location):

    top, right, bottom, left = face_location

    x = left
    y = top

    box_w = right - left
    box_h = bottom - top

    if box_w <= 0 or box_h <= 0:

        return {
            "label": "Fake",
            "real_score": 0.0,
            "fake_score": 1.0,
            "class": -1
        }

    bbox = [
        x,
        y,
        box_w,
        box_h
    ]

    face_crop = crop_face(
        frame,
        bbox,
        CROP_SCALE
    )

    if face_crop is None:

        return {
            "label": "Fake",
            "real_score": 0.0,
            "fake_score": 1.0,
            "class": -1
        }

    # -----------------------------------------------------
    # MiniFASNetV2 preprocessing
    #
    # BGR
    # float32
    # 0 - 255
    # -----------------------------------------------------

    input_image = face_crop.astype(
        np.float32
    )

    input_image = np.transpose(
        input_image,
        (2, 0, 1)
    )

    input_image = np.expand_dims(
        input_image,
        axis=0
    )

    # -----------------------------------------------------
    # ONNX inference
    # -----------------------------------------------------

    output = spoof_session.run(
        [spoof_output_name],
        {
            spoof_input_name: input_image
        }
    )[0][0]

    probabilities = softmax(output)

    predicted_class = int(
        np.argmax(probabilities)
    )

    # Class 1 = Real
    # Class 0 = Fake
    # Class 2 = Fake

    real_score = float(
        probabilities[1]
    )

    fake_score = float(
        max(
            probabilities[0],
            probabilities[2]
        )
    )

    if (
        predicted_class == 1
        and real_score >= ANTI_SPOOF_REAL_THRESHOLD
    ):

        label = "Real"

    else:

        label = "Fake"

    return {
        "label": label,
        "real_score": real_score,
        "fake_score": fake_score,
        "class": predicted_class
    }


# =========================================================
# GET HEAD MOVEMENT RATIO
# =========================================================

def get_head_ratio(rgb_frame, face_location):

    try:

        landmarks = face_recognition.face_landmarks(
            rgb_frame,
            [face_location]
        )

        if not landmarks:
            return None

        landmark = landmarks[0]

        if (
            "nose_tip" not in landmark
            or "left_eye" not in landmark
            or "right_eye" not in landmark
        ):
            return None

        nose_points = np.array(
            landmark["nose_tip"]
        )

        left_eye_points = np.array(
            landmark["left_eye"]
        )

        right_eye_points = np.array(
            landmark["right_eye"]
        )

        nose_x = np.mean(
            nose_points[:, 0]
        )

        left_eye_x = np.mean(
            left_eye_points[:, 0]
        )

        right_eye_x = np.mean(
            right_eye_points[:, 0]
        )

        eye_distance = (
            right_eye_x - left_eye_x
        )

        if abs(eye_distance) < 1:
            return None

        ratio = (
            nose_x - left_eye_x
        ) / eye_distance

        return float(ratio)

    except Exception:
        return None


# =========================================================
# LIVENESS CHALLENGE
# =========================================================

def perform_liveness_challenge(cap, expected_name):

    print("\n----------------------------------------")
    print("LIVENESS CHALLENGE STARTED")
    print("Instruction: TURN YOUR HEAD TO THE RIGHT")
    print("----------------------------------------")

    baseline_values = []

    movement_values = []

    # -----------------------------------------------------
    # BASELINE
    # -----------------------------------------------------

    print(
        f"Keep your face straight for "
        f"{LIVENESS_BASELINE_FRAMES} frames..."
    )

    baseline_start = time.time()

    while (
        len(baseline_values)
        < LIVENESS_BASELINE_FRAMES
    ):

        ret, frame = cap.read()

        if not ret:
            continue

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        face_locations = face_recognition.face_locations(
            rgb_frame
        )

        if len(face_locations) != 1:

            cv2.putText(
                frame,
                "Keep ONE face in camera",
                (30, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            cv2.imshow(
                "Smart Attendance System",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                return False

            continue

        face_location = face_locations[0]

        top, right, bottom, left = face_location

        face_width = right - left
        face_height = bottom - top

        if (
            face_width < MIN_FACE_SIZE
            or face_height < MIN_FACE_SIZE
        ):
            continue

        ratio = get_head_ratio(
            rgb_frame,
            face_location
        )

        if ratio is not None:

            baseline_values.append(
                ratio
            )

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Keep face straight...",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Baseline: {len(baseline_values)}/"
            f"{LIVENESS_BASELINE_FRAMES}",
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Smart Attendance System",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            return False

        # Safety timeout
        if time.time() - baseline_start > 10:
            break

    if len(baseline_values) < 8:

        print(
            "Could not establish face baseline."
        )

        return False

    baseline_ratio = float(
        np.median(baseline_values)
    )

    print(
        f"Baseline head ratio: "
        f"{baseline_ratio:.3f}"
    )

    # -----------------------------------------------------
    # MOVEMENT PHASE
    # -----------------------------------------------------

    print(
        "Now TURN YOUR HEAD TO THE RIGHT."
    )

    print(
        "Hold the position for a moment."
    )

    movement_start = time.time()

    max_movement = 0.0

    progress = 0

    while (
        progress < LIVENESS_CHECK_FRAMES
    ):

        ret, frame = cap.read()

        if not ret:
            continue

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        face_locations = face_recognition.face_locations(
            rgb_frame
        )

        if len(face_locations) != 1:

            cv2.putText(
                frame,
                "Face lost - look at camera",
                (30, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            cv2.imshow(
                "Smart Attendance System",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                return False

            continue

        face_location = face_locations[0]

        top, right, bottom, left = face_location

        face_width = right - left
        face_height = bottom - top

        if (
            face_width < MIN_FACE_SIZE
            or face_height < MIN_FACE_SIZE
        ):
            continue

        ratio = get_head_ratio(
            rgb_frame,
            face_location
        )

        if ratio is not None:

            difference = abs(
                ratio - baseline_ratio
            )

            if difference > max_movement:
                max_movement = difference

            movement_values.append(
                difference
            )

            progress += 1

        # -------------------------------------------------
        # Display
        # -------------------------------------------------

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "TURN YOUR HEAD RIGHT",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            (
                f"Movement: "
                f"{max_movement:.3f}/"
                f"{LIVENESS_MOVEMENT_THRESHOLD:.3f}"
            ),
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            (
                f"Frames: "
                f"{progress}/"
                f"{LIVENESS_CHECK_FRAMES}"
            ),
            (30, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Smart Attendance System",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            return False

        # -------------------------------------------------
        # SUCCESS
        # -------------------------------------------------

        if (
            len(movement_values) >= 8
            and max_movement >= LIVENESS_MOVEMENT_THRESHOLD
        ):

            print(
                "\nLiveness challenge PASSED."
            )

            print(
                f"Maximum movement: "
                f"{max_movement:.3f}"
            )

            return True

        # -------------------------------------------------
        # Timeout
        # -------------------------------------------------

        if time.time() - movement_start > 8:
            break

    print(
        "\nLiveness challenge FAILED."
    )

    print(
        f"Maximum movement detected: "
        f"{max_movement:.3f}"
    )

    return False


# =========================================================
# START NEW ATTENDANCE SESSION
# =========================================================

now = datetime.now()

date_str = now.strftime(
    "%Y-%m-%d"
)

time_str = now.strftime(
    "%H:%M:%S"
)

cursor.execute(
    """
    INSERT INTO attendance_sessions
    (date, start_time)
    VALUES (?, ?)
    """,
    (
        date_str,
        time_str
    )
)

session_id = cursor.lastrowid

conn.commit()


print("\n========================================")
print("SMART ATTENDANCE SESSION")
print("========================================")

print(
    f"Date       : {date_str}"
)

print(
    f"Start Time : {time_str}"
)

print(
    f"Session ID : {session_id}"
)

print("========================================")


# =========================================================
# GET REGISTERED STUDENTS
# =========================================================

cursor.execute(
    """
    SELECT id, name
    FROM students
    """
)

students = cursor.fetchall()


print("\nRegistered Students:")

for student_id, student_name in students:

    print(
        f"{student_id} - {student_name}"
    )


# =========================================================
# TRACK PRESENT STUDENTS
# =========================================================

marked_names = set()


# =========================================================
# START CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    1280
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    720
)


if not cap.isOpened():

    print(
        "\nERROR: Camera could not be opened."
    )

    conn.close()

    exit()


print("\nCamera started.")

print(
    "Press Q to finish attendance session.\n"
)


# =========================================================
# CAMERA LOOP
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print(
            "Camera frame could not be read."
        )

        break

    # -----------------------------------------------------
    # RGB
    # -----------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # -----------------------------------------------------
    # FACE DETECTION
    # -----------------------------------------------------

    face_locations = face_recognition.face_locations(
        rgb_frame
    )

    # -----------------------------------------------------
    # FACE ENCODINGS
    # -----------------------------------------------------

    face_encodings = face_recognition.face_encodings(
        rgb_frame,
        face_locations
    )

    # -----------------------------------------------------
    # PROCESS EACH FACE
    # -----------------------------------------------------

    for face_encoding, face_location in zip(
        face_encodings,
        face_locations
    ):

        top, right, bottom, left = face_location

        # =================================================
        # ANTI-SPOOF
        # =================================================

        spoof_result = anti_spoof_predict(
            frame,
            face_location
        )

        spoof_label = spoof_result[
            "label"
        ]

        real_score = spoof_result[
            "real_score"
        ]

        fake_score = spoof_result[
            "fake_score"
        ]

        # =================================================
        # FACE RECOGNITION
        # =================================================

        name = "Unknown"

        confidence_text = "No Match"

        best_distance = None

        recognition_confidence = None

        if len(known_encodings) > 0:

            face_distances = face_recognition.face_distance(
                known_encodings,
                face_encoding
            )

            best_match_index = np.argmin(
                face_distances
            )

            best_distance = face_distances[
                best_match_index
            ]

            if best_distance < FACE_MATCH_THRESHOLD:

                name = known_names[
                    best_match_index
                ]

                recognition_confidence = round(
                    (1 - best_distance) * 100,
                    2
                )

                confidence_text = (
                    f"{recognition_confidence}%"
                )

            else:

                confidence_text = (
                    f"Unknown "
                    f"({best_distance:.2f})"
                )

        # =================================================
        # ATTENDANCE DECISION
        # =================================================

        can_start_liveness = (
            name != "Unknown"
            and spoof_label == "Real"
            and name not in marked_names
        )

        # =================================================
        # LIVENESS
        # =================================================

        if can_start_liveness:

            liveness_passed = False

            for attempt in range(
                MAX_LIVENESS_ATTEMPTS
            ):

                liveness_passed = (
                    perform_liveness_challenge(
                        cap,
                        name
                    )
                )

                if liveness_passed:
                    break

                if attempt < (
                    MAX_LIVENESS_ATTEMPTS - 1
                ):

                    print(
                        "\nPlease try the "
                        "liveness challenge again."
                    )

                    time.sleep(1)

            # -------------------------------------------------
            # Mark attendance only after liveness passes
            # -------------------------------------------------

            if liveness_passed:

                cursor.execute(
                    """
                    SELECT id
                    FROM students
                    WHERE name = ?
                    """,
                    (name,)
                )

                student_result = cursor.fetchone()

                if student_result:

                    student_id = student_result[0]

                    current_time = datetime.now().strftime(
                        "%H:%M:%S"
                    )

                    # -----------------------------------------
                    # Duplicate check
                    # -----------------------------------------

                    cursor.execute(
                        """
                        SELECT id
                        FROM attendance
                        WHERE student_id = ?
                        AND session_id = ?
                        """,
                        (
                            student_id,
                            session_id
                        )
                    )

                    already_marked = cursor.fetchone()

                    if not already_marked:

                        anti_spoof_confidence = round(
                            real_score * 100,
                            2
                        )

                        cursor.execute(
                            """
                            INSERT INTO attendance
                            (
                                student_id,
                                date,
                                time,
                                status,
                                confidence,
                                session_id,
                                anti_spoof_confidence
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                student_id,
                                date_str,
                                current_time,
                                "Present",
                                recognition_confidence,
                                session_id,
                                anti_spoof_confidence
                            )
                        )

                        conn.commit()

                        marked_names.add(
                            name
                        )

                        print(
                            f"\n{name} marked PRESENT "
                            f"at {current_time}"
                        )

                        print(
                            f"Face: "
                            f"{recognition_confidence}%"
                        )

                        print(
                            f"Anti-Spoof: "
                            f"{anti_spoof_confidence}%"
                        )

                        print(
                            "Liveness: PASSED"
                        )

        # =================================================
        # DRAW FACE BOX
        # =================================================

        if spoof_label == "Real":

            box_color = (
                0,
                255,
                0
            )

        else:

            box_color = (
                0,
                0,
                255
            )

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            box_color,
            2
        )

        # =================================================
        # DISPLAY NAME
        # =================================================

        cv2.putText(
            frame,
            f"{name} | Face: {confidence_text}",
            (
                left,
                max(25, top - 35)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2
        )

        # =================================================
        # DISPLAY ANTI-SPOOF
        # =================================================

        cv2.putText(
            frame,
            (
                f"Spoof: {spoof_label} "
                f"({real_score * 100:.1f}%)"
            ),
            (
                left,
                max(50, top - 10)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2
        )

        # =================================================
        # ATTENDANCE STATUS
        # =================================================

        if spoof_label == "Fake":

            attendance_status = (
                "ATTENDANCE BLOCKED - SPOOF"
            )

        elif name == "Unknown":

            attendance_status = (
                "UNKNOWN FACE"
            )

        elif name in marked_names:

            attendance_status = (
                "ALREADY PRESENT"
            )

        else:

            attendance_status = (
                "LIVENESS REQUIRED"
            )

        cv2.putText(
            frame,
            attendance_status,
            (
                left,
                min(
                    frame.shape[0] - 10,
                    bottom + 25
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            2
        )

    # =====================================================
    # SESSION INFORMATION
    # =====================================================

    cv2.putText(
        frame,
        f"Session: {session_id}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Present: {len(marked_names)}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Press Q to finish",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # =====================================================
    # SHOW CAMERA
    # =====================================================

    cv2.imshow(
        "Smart Attendance System",
        frame
    )

    # =====================================================
    # QUIT
    # =====================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# =========================================================
# STOP CAMERA
# =========================================================

cap.release()

cv2.destroyAllWindows()


# =========================================================
# MARK ABSENT STUDENTS
# =========================================================

print("\n========================================")
print("MARKING ABSENT STUDENTS")
print("========================================")


for student_id, student_name in students:

    if student_name not in marked_names:

        cursor.execute(
            """
            SELECT id
            FROM attendance
            WHERE student_id = ?
            AND session_id = ?
            """,
            (
                student_id,
                session_id
            )
        )

        existing_record = cursor.fetchone()

        if not existing_record:

            cursor.execute(
                """
                INSERT INTO attendance
                (
                    student_id,
                    date,
                    time,
                    status,
                    confidence,
                    session_id,
                    anti_spoof_confidence
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_id,
                    date_str,
                    time_str,
                    "Absent",
                    None,
                    session_id,
                    None
                )
            )

            print(
                f"{student_name} marked ABSENT"
            )


# =========================================================
# SAVE DATABASE
# =========================================================

conn.commit()


# =========================================================
# SESSION SUMMARY
# =========================================================

print("\n========================================")
print("ATTENDANCE SESSION COMPLETED")
print("========================================")

print(
    f"Session ID : {session_id}"
)

print(
    f"Date       : {date_str}"
)

print(
    f"Present    : {len(marked_names)}"
)

print(
    f"Absent     : "
    f"{len(students) - len(marked_names)}"
)


print("\nPresent Students:")

for name in marked_names:

    print(
        f"✓ {name}"
    )


print("\nAbsent Students:")

for student_id, student_name in students:

    if student_name not in marked_names:

        print(
            f"✗ {student_name}"
        )


print("========================================")


# =========================================================
# CLOSE DATABASE
# =========================================================

conn.close()