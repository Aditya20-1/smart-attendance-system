import cv2
import os
import time
import face_recognition
import sqlite3

# Input student name
name = input("Enter student name: ")

# Database connection
conn = sqlite3.connect("attendance.db")
cursor = conn.cursor()

# Insert student into database
cursor.execute(
    "INSERT OR IGNORE INTO students (name) VALUES (?)",
    (name,)
)

conn.commit()
conn.close()

# Create dataset folder
path = f"dataset/{name}"

if not os.path.exists(path):
    os.makedirs(path)

# Open webcam
cam = cv2.VideoCapture(0)

count = 0
max_images = 100

print("Capturing face images...")

while count < max_images:

    ret, frame = cam.read()

    if not ret:
        break

    # Show webcam
    cv2.imshow("Register Student", frame)

    # Detect face locations
    face_locations = face_recognition.face_locations(frame)

    # Crop and save face images
    for top, right, bottom, left in face_locations:

        face = frame[top:bottom, left:right]

        img_name = f"{path}/{count}.jpg"

        cv2.imwrite(img_name, face)

        print("Saved:", img_name)

        count += 1

    time.sleep(0.4)

    # Press ESC to stop
    if cv2.waitKey(1) == 27:
        break

# Release webcam
cam.release()

# Close all windows
cv2.destroyAllWindows()

print("Student registration completed!")