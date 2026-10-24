import face_recognition
import os
import pickle

dataset_path = "dataset"

known_faces = []
known_names = []

total_images = 0
valid_images = 0
invalid_images = 0
multiple_face_images = 0

print("\n========================================")
print("SMART ATTENDANCE - MODEL TRAINING")
print("========================================\n")


for person_name in os.listdir(dataset_path):

    person_folder = os.path.join(dataset_path, person_name)

    if not os.path.isdir(person_folder):
        continue

    print(f"Processing: {person_name}")

    person_valid = 0
    person_invalid = 0

    for image_name in os.listdir(person_folder):

        if not image_name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        total_images += 1

        image_path = os.path.join(
            person_folder,
            image_name
        )

        try:

            # Load image
            image = face_recognition.load_image_file(
                image_path
            )

            # Detect faces
            encodings = face_recognition.face_encodings(
                image
            )

            # No face
            if len(encodings) == 0:

                invalid_images += 1
                person_invalid += 1

                print(
                    f"  SKIPPED - No face: {image_name}"
                )

                continue


            # Multiple faces
            if len(encodings) > 1:

                multiple_face_images += 1

                print(
                    f"  WARNING - Multiple faces: "
                    f"{image_name}"
                )

                # Use first detected face
                encoding = encodings[0]

            else:

                encoding = encodings[0]


            # Store encoding
            known_faces.append(encoding)
            known_names.append(person_name)

            valid_images += 1
            person_valid += 1


        except Exception as e:

            invalid_images += 1
            person_invalid += 1

            print(
                f"  ERROR - {image_name}: {e}"
            )


    print(
        f"  Valid: {person_valid} | "
        f"Skipped: {person_invalid}\n"
    )


# ============================================================
# SAVE MODEL
# ============================================================

data = {
    "encodings": known_faces,
    "names": known_names
}


with open("face_model.pkl", "wb") as f:

    pickle.dump(
        data,
        f
    )


# ============================================================
# FINAL REPORT
# ============================================================

print("\n========================================")
print("TRAINING COMPLETED")
print("========================================")

print(f"Total images checked : {total_images}")
print(f"Valid face images    : {valid_images}")
print(f"Invalid images       : {invalid_images}")
print(
    f"Multiple-face images: "
    f"{multiple_face_images}"
)

print(
    f"\nTotal embeddings     : "
    f"{len(known_faces)}"
)

print("\nModel saved as:")
print("face_model.pkl")

print("========================================\n")