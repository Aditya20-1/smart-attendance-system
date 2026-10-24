import cv2
import numpy as np
import onnxruntime as ort


MODEL_PATH = "anti_spoof_model/minifasnet_v2.onnx"


# ==========================================
# LOAD MODEL
# ==========================================

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("Input:", input_name)
print("Output:", output_name)


# ==========================================
# LOAD IMAGE
# ==========================================

image = cv2.imread("dataset/Aditya/1.jpg")

if image is None:
    print("ERROR: Image not found")
    exit()


# ==========================================
# RESIZE
# ==========================================

image = cv2.resize(image, (80, 80))


# ==========================================
# BGR / 255
# ==========================================

image = image.astype(np.float32)

image = image / 255.0


# ==========================================
# HWC -> CHW
# ==========================================

image = np.transpose(image, (2, 0, 1))


# ==========================================
# BATCH
# ==========================================

image = np.expand_dims(image, axis=0)


print("\nInput shape:", image.shape)
print("Input dtype:", image.dtype)
print("Input min:", image.min())
print("Input max:", image.max())
print("Input mean:", image.mean())


# ==========================================
# INFERENCE
# ==========================================

output = session.run(
    [output_name],
    {input_name: image}
)[0]


print("\n================================")
print("RAW OUTPUT")
print("================================")

print(output)

print("\nOutput shape:")
print(output.shape)


# ==========================================
# DIRECT OUTPUT
# ==========================================

scores = output[0]

print("\nScores:")
for i, value in enumerate(scores):
    print(f"Class {i}: {value}")


# ==========================================
# ARGMAX
# ==========================================

prediction = np.argmax(scores)

print("\n================================")
print("PREDICTION")
print("================================")

print("Predicted class:", prediction)


# ==========================================
# SOFTMAX
# ==========================================

exp_scores = np.exp(scores - np.max(scores))
probabilities = exp_scores / np.sum(exp_scores)

print("\nProbabilities:")

for i, p in enumerate(probabilities):
    print(f"Class {i}: {p * 100:.4f}%")