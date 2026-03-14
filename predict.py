
import tensorflow as tf
import numpy as np
import cv2

model = tf.keras.models.load_model("model/model.h5")

classes = ["cat","dog"]

def predict_image(path):

    img = cv2.imread(path)
    img = cv2.resize(img,(128,128))
    img = img/255.0
    img = np.reshape(img,(1,128,128,3))

    prediction = model.predict(img)

    return classes[np.argmax(prediction)]
