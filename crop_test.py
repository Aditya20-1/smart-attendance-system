import cv2
import face_recognition


IMAGE_PATH = "dataset/Aditya/1.jpg"

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("ERROR: Image not found")
    exit()


rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

faces = face_recognition.face_locations(
    rgb,
    model="hog"
)

print("Faces detected:", len(faces))

if len(faces) == 0:
    print("NO FACE DETECTED")
    exit()


top, right, bottom, left = faces[0]

print("Original face box:")
print(top, right, bottom, left)


# ==========================================
# 2.7X CROP
# ==========================================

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


# Keep inside image

x1 = max(0, x1)
y1 = max(0, y1)

x2 = min(image.shape[1], x2)
y2 = min(image.shape[0], y2)


crop = image[y1:y2, x1:x2]


print("\n2.7X crop:")
print("x1:", x1)
print("y1:", y1)
print("x2:", x2)
print("y2:", y2)

print("Crop shape:", crop.shape)


if crop.size == 0:
    print("ERROR: Empty crop")
    exit()


# ==========================================
# SAVE
# ==========================================

cv2.imwrite(
    "aditya_2.7x_crop.jpg",
    crop
)

print("\nSaved:")
print("aditya_2.7x_crop.jpg")


# ==========================================
# SHOW
# ==========================================

cv2.imshow(
    "2.7X Face Crop",
    crop
)

print("\nPress any key to close.")

cv2.waitKey(0)

cv2.destroyAllWindows()