import cv2
import face_recognition

cap = cv2.VideoCapture(0)

print("Camera started.")
print("Press S to save the 2.7x crop.")
print("Press Q to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera error")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faces = face_recognition.face_locations(
        rgb,
        model="hog"
    )

    for face_location in faces:

        top, right, bottom, left = face_location

        # Face box
        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        # ======================================
        # 2.7X CROP
        # ======================================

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

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        # Draw crop rectangle
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        cv2.putText(
            frame,
            "GREEN = FACE | BLUE = 2.7X CROP",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Crop: {crop.shape[1]}x{crop.shape[0]}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    cv2.imshow(
        "Camera 2.7X Crop Test",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s") and len(faces) > 0:

        cv2.imwrite(
            "camera_2.7x_crop.jpg",
            crop
        )

        print("Saved camera_2.7x_crop.jpg")
        print("Crop shape:", crop.shape)

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()