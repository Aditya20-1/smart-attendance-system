import cv2
import os

# Ask student name
name = input("Enter student name: ")

# Create dataset folder
path = f"dataset/{name}"
os.makedirs(path, exist_ok=True)

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Start webcam
cap = cv2.VideoCapture(0)

count = 0

while True:

    ret, frame = cap.read()

    # If frame not captured properly
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        count += 1

        face = frame[y:y+h, x:x+w]

        file_name = f"{path}/{count}.jpg"

        cv2.imwrite(file_name, face)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("Dataset Creator", frame)

    # Stop if ESC pressed or 100 images captured
    if cv2.waitKey(1) == 27 or count >= 100:
        break

cap.release()
cv2.destroyAllWindows()

print("Dataset collection completed!")