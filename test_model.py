import cv2
import numpy as np
import onnxruntime as ort


MODEL_PATH = "anti_spoof_model/minifasnet_v2.onnx"

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


# -----------------------------------------
# USE A FACE IMAGE
# -----------------------------------------

image_path = input("Enter face image path: ")

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Could not load image.")
    exit()

image = cv2.resize(image, (80, 80))


# -----------------------------------------
# TEST DIFFERENT PREPROCESSING
# -----------------------------------------

tests = {}


# 1. BGR, 0-1
x = image.astype(np.float32) / 255.0
x = np.transpose(x, (2, 0, 1))
tests["BGR 0-1"] = x


# 2. RGB, 0-1
x = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
x = x.astype(np.float32) / 255.0
x = np.transpose(x, (2, 0, 1))
tests["RGB 0-1"] = x


# 3. BGR, -1 to 1
x = image.astype(np.float32) / 127.5 - 1.0
x = np.transpose(x, (2, 0, 1))
tests["BGR -1 to 1"] = x


# 4. RGB, -1 to 1
x = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
x = x.astype(np.float32) / 127.5 - 1.0
x = np.transpose(x, (2, 0, 1))
tests["RGB -1 to 1"] = x


# -----------------------------------------
# RUN TESTS
# -----------------------------------------

for name, x in tests.items():

    x = np.expand_dims(x, axis=0)

    output = session.run(
        None,
        {input_name: x}
    )[0][0]

    probabilities = softmax(output)

    print("\n==============================")
    print(name)
    print("==============================")

    print("Raw:", output)
    print("Probabilities:", probabilities)
    print("Argmax:", np.argmax(probabilities))