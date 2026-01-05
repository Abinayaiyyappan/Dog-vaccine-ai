import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D
import numpy as np

base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3))
x = GlobalAveragePooling2D()(base_model.output)
model = Model(inputs=base_model.input, outputs=x)

def extract_embedding(img_array):
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    embedding = model.predict(img_array)
    return embedding.flatten()
