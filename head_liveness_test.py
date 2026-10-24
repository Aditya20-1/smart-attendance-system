import cv2
import mediapipe as mp
import math


# =========================================================
# MEDIAPIPE
# =========================================================

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils


# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# =========================================================
# HEAD MOVEMENT SETTINGS
# =========================================================

LEFT_THRESHOLD = -0.08
RIGHT_THRESHOLD = 0.08

left_detected = False
right_detected = False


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

        # Mirror camera
        frame = cv2.flip(frame, 1)

        # Convert BGR → RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(rgb)

        status = "NO FACE"

        if results.multi_face_landmarks:

            face_landmarks = results.multi_face_landmarks[0]
            landmarks = face_landmarks.landmark

            # -------------------------------------------------
            # IMPORTANT FACE LANDMARKS
            # -------------------------------------------------

            nose = landmarks[1]
            left_face = landmarks[234]
            right_face = landmarks[454]

            # Face width
            face_width = abs(
                right_face.x - left_face.x
            )

            if face_width > 0:

                # Normalize nose position
                nose_position = (
                    nose.x - left_face.x
                ) / face_width

                # Center = approximately 0.5
                movement = nose_position - 0.5

                # -------------------------------------------------
                # HEAD LEFT
                # -------------------------------------------------

                if movement < LEFT_THRESHOLD:

                    left_detected = True

                # -------------------------------------------------
                # HEAD RIGHT
                # -------------------------------------------------

                if movement > RIGHT_THRESHOLD:

                    right_detected = True

                # -------------------------------------------------
                # STATUS
                # -------------------------------------------------

                if left_detected and right_detected:

                    status = "LIVENESS VERIFIED"

                elif left_detected:

                    status = "TURN RIGHT"

                elif right_detected:

                    status = "TURN LEFT"

                else:

                    status = "TURN LEFT"


                # -------------------------------------------------
                # DRAW FACE MESH
                # -------------------------------------------------

                mp_drawing.draw_landmarks(
                    frame,
                    face_landmarks,
                    mp_face_mesh.FACEMESH_TESSELATION
                )


                # -------------------------------------------------
                # DISPLAY MOVEMENT
                # -------------------------------------------------

                cv2.putText(
                    frame,
                    f"Movement: {movement:.2f}",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    status,
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Left: {left_detected}",
                    (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Right: {right_detected}",
                    (30, 165),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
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


        # =====================================================
        # INSTRUCTIONS
        # =====================================================

        cv2.putText(
            frame,
            "Turn LEFT then RIGHT | Press Q to quit",
            (30, 680),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        # =====================================================
        # DISPLAY
        # =====================================================

        cv2.imshow(
            "Head Movement Liveness Test",
            frame
        )


        # =====================================================
        # QUIT
        # =====================================================

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


# =========================================================
# CLEANUP
# =========================================================

cap.release()
cv2.destroyAllWindows()

print()
print("========================================")
print("HEAD LIVENESS TEST COMPLETED")
print("Left detected :", left_detected)
print("Right detected:", right_detected)
print("========================================")