import os
import face_recognition

dataset_path = "dataset"

total = 0
valid = 0
invalid = 0

print("\nChecking dataset...\n")

for person_name in os.listdir(dataset_path):

    person_folder = os.path.join(dataset_path, person_name)

    if not os.path.isdir(person_folder):
        continue

    person_total = 0
    person_valid = 0
    person_invalid = 0

    for image_name in os.listdir(person_folder):

        if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        total += 1
        person_total += 1

        image_path = os.path.join(person_folder, image_name)

        try:
            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)

            if len(encodings) > 0:
                valid += 1
                person_valid += 1
            else:
                invalid += 1
                person_invalid += 1
                print(f"No face detected: {image_path}")

        except Exception as e:
            invalid += 1
            person_invalid += 1
            print(f"Error: {image_path} -> {e}")

    print(
        f"{person_name}: "
        f"{person_total} images | "
        f"{person_valid} valid | "
        f"{person_invalid} invalid"
    )

print("\n==============================")
print("DATASET SUMMARY")
print("==============================")
print(f"Total images : {total}")
print(f"Valid images : {valid}")
print(f"Invalid     : {invalid}")
print("==============================")