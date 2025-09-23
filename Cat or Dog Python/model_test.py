import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array

model_name = 'model_training/trained_model/my_trained_model_date_20250923-185041_epochs_15_tf.h5'

model = tf.keras.models.load_model(model_name)

def predict_image(image_path):
    img = load_img(image_path, target_size=(150, 150))
    plt.imshow(img)

    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)

    result = model.predict(img)
    score = result[0][0]

    if result >= 0.5:
        plt.title(f'Dog ({score:.2%} confidence)')
    else :
        plt.title(f'Cat ({(1-score):.2%} confidence)')

    plt.show()

# predict_image('dog-vs-cat/Cat/4.jpg')
# predict_image('dog-vs-cat/Dog/4.jpg')

predict_image('model_test_images/dog2.jpg')
predict_image('model_test_images/cat2.jpg')