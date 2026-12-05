from io import BytesIO
from urllib import request
from pathlib import Path

import numpy as np
from PIL import Image
import onnxruntime as ort


def download_image(url):
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return np.transpose(array, (2, 0, 1))[None, ...]

sample_image_path = Path(__file__).parent / "sample.jpeg"
image = Image.open(sample_image_path).convert("RGB")

tensor = prepare_image(image)

first_red_value = tensor[0, 0, 0, 0]
print(round(float(first_red_value), 3))

image_url = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"

session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"],
)
output = session.run(
    ["output"],
    {"input": prepare_image(download_image(image_url))}
)[0]

print("Model output:", output)

