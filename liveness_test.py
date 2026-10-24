import cv2
import mediapipe as mp
import math


# =========================================================
# MEDIAPIPE FACE MESH
# =========================================================

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils


# =========================================================
# EYE LANDMARKS
# =========================================================

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# =========================================================
# DISTANCE FUNCTION
# =========================================================

def distance(p1, p2):

    return math.sqrt(
        (p1.x - p2.x) ** 2 +
        (p1.y - p2.y) ** 2
    )


# =========================================================
# EYE ASPECT RATIO
# =========================================================

def eye_aspect_ratio(landmarks, eye):

    p1 = landmarks[eye[0]]
    p2 = landmarks[eye[1]]
    p3 = landmarks[eye[2]]
    p4 = landmarks[eye[3]]
    p5 = landmarks[eye[4]]
    p6 = landmarks[eye[5]]

    vertical_1 = distance(p2, p6)
    vertical_2 = distance(p3, p5)

    horizontal = distance(p1, p4)

    if horizontal == 0:
        return 0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# =========================================================
# LIVENESS VARIABLES
# =========================================================

blink_count = 0
eyes_closed = False

BLINK_THRESHOLD = 0.21


# =========================================================
# FACE MESH
# =========================================================

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    while True:

        ret, frame = cap.read()

        if not ret:

            print("Camera not working.")
            break


        # -------------------------------------------------
        # MIRROR IMAGE
        # -------------------------------------------------

        frame = cv2.flip(frame, 1)


        # -------------------------------------------------
        # BGR → RGB
        # -------------------------------------------------

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # -------------------------------------------------
        # FACE LANDMARK DETECTION
        # -------------------------------------------------

        results = face_mesh.process(rgb)


        status = "NO FACE"


        if results.multi_face_landmarks:

            face_landmarks = results.multi_face_landmarks[0]

            landmarks = face_landmarks.landmark


            # -------------------------------------------------
            # CALCULATE EAR
            # -------------------------------------------------

            left_ear = eye_aspect_ratio(
                landmarks,
                LEFT_EYE
            )

            right_ear = eye_aspect_ratio(
                landmarks,
                RIGHT_EYE
            )


            ear = (left_ear + right_ear) / 2


            # -------------------------------------------------
            # BLINK DETECTION
            # -------------------------------------------------

            if ear < BLINK_THRESHOLD:

                if not eyes_closed:

                    eyes_closed = True

            else:

                if eyes_closed:

                    blink_count += 1
                    eyes_closed = False


            status = "LIVE FACE"


            # -------------------------------------------------
            # DRAW LANDMARKS
            # -------------------------------------------------

            mp_drawing.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION
            )


            # -------------------------------------------------
            # INFORMATION
            # -------------------------------------------------

            cv2.putText(
                frame,
                f"EAR: {ear:.2f}",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Blinks: {blink_count}",
                (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                status,
                (30, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )


        else:

            cv2.putText(
                frame,
                status,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )


        # -------------------------------------------------
        # INSTRUCTION
        # -------------------------------------------------

        cv2.putText(
            frame,
            "Blink your eyes | Press Q to quit",
            (30, 680),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        # -------------------------------------------------
        # SHOW CAMERA
        # -------------------------------------------------

        cv2.imshow(
            "Anti-Spoofing - Liveness Test",
            frame
        )


        # -------------------------------------------------
        # QUIT
        # -------------------------------------------------

        if cv2.waitKey(1) & 0xFF == ord("q"):

            break


# =========================================================
# CLEANUP
# =========================================================

cap.release()
cv2.destroyAllWindows()

print()
print("========================================")
print("LIVENESS TEST COMPLETED")
print("Total blinks:", blink_count)
print("========================================")