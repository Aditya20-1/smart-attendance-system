import cv2
import onnxruntime as ort
import numpy as np

MODEL_PATH = "anti_spoof_model/minifasnet_v2.onnx"

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name


def softmax(x):
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def predict(img, name):

    img = cv2.resize(img, (80, 80))

    img = img.astype(np.float32) / 255.0

    img = np.transpose(img, (2, 0, 1))

    img = np.expand_dims(img, axis=0)

    output = session.run(
        [output_name],
        {input_name: img}
    )[0][0]

    prob = softmax(output)

    print("\n==============================")
    print(name)
    print("==============================")
    print("RAW:", output)
    print("PROB:", prob)
    print("ARGMAX:", np.argmax(prob))


# ------------------------------------------------
# 1. REAL IMAGE
# ------------------------------------------------

image = cv2.imread("dataset/Aditya/1.jpg")

if image is None:
    print("Image not found!")
    exit()

predict(image, "REAL DATASET IMAGE")


# ------------------------------------------------
# 2. COMPLETELY BLACK IMAGE
# ------------------------------------------------

black = np.zeros((80, 80, 3), dtype=np.uint8)

predict(black, "BLACK IMAGE")


# ------------------------------------------------
# 3. COMPLETELY WHITE IMAGE
# ------------------------------------------------

white = np.ones((80, 80, 3), dtype=np.uint8) * 255

predict(white, "WHITE IMAGE")


# ------------------------------------------------
# 4. RANDOM IMAGE
# ------------------------------------------------

random_image = np.random.randint(
    0,
    256,
    (80, 80, 3),
    dtype=np.uint8
)

predict(random_image, "RANDOM IMAGE")