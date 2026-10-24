import cv2
import face_recognition
import pickle
import numpy as np

# Load trained model
with open("face_model.pkl", "rb") as f:
    data = pickle.load(f)

known_encodings = data["encodings"]
known_names = data["names"]

# Start camera
cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)

print("\n========================================")
print("FACE RECOGNITION TEST")
print("========================================")
print("Stand in front of the camera.")
print("This test DOES NOT save attendance.")
print("Press Q to quit.")
print("========================================\n")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera not working")
        break

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Detect faces
    face_locations = face_recognition.face_locations(
        rgb_frame
    )

    # Create face encodings
    face_encodings = face_recognition.face_encodings(
        rgb_frame,
        face_locations
    )

    for face_encoding, face_location in zip(
        face_encodings,
        face_locations
    ):

        top, right, bottom, left = face_location

        # Calculate distance from all known faces
        face_distances = face_recognition.face_distance(
            known_encodings,
            face_encoding
        )

        if len(face_distances) == 0:
            continue

        # Best match
        best_match_index = np.argmin(face_distances)

        best_distance = face_distances[
            best_match_index
        ]

        best_name = known_names[
            best_match_index
        ]

        # Sort matches by distance
        sorted_indices = np.argsort(
            face_distances
        )

        print("\n----------------------------------------")
        print("Recognition Test")
        print("----------------------------------------")

        # Show top 5 matches
        for i in sorted_indices[:5]:

            print(
                f"{known_names[i]:10s} "
                f"distance = {face_distances[i]:.4f}"
            )

        print("----------------------------------------")
        print(f"BEST MATCH   : {best_name}")
        print(f"BEST DISTANCE: {best_distance:.4f}")

        # Current threshold
        if best_distance < 0.45:
            result = best_name
        else:
            result = "Unknown"

        print(f"RESULT       : {result}")
        print("----------------------------------------")

        # Draw rectangle
        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        # Display result
        cv2.putText(
            frame,
            f"{result} | Distance: {best_distance:.3f}",
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Show camera
    cv2.imshow(
        "Face Recognition Test",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Cleanup
cap.release()
cv2.destroyAllWindows()

print("\nTest finished.")