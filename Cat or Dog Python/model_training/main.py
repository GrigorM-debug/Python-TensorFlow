import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd
import numpy as np
import json

import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping

import matplotlib.image as mpimg 
from datetime import datetime
import model_training_exploration
import prepare_the_data

EPOUCHS = 15
CURENT_DATETIME = datetime.now().strftime("%Y%m%d-%H%M%S")

fig = plt.gcf()
fig.set_size_inches(16, 16)

# Prepare the data
prepare_the_data.data_preparation()

# Defining the model
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(16, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
]) 

model.compile(optimizer=RMSprop(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])

# Training the model
TRAINING_DIR = "/tmp/cats-v-dogs/training/"
train_datagen = ImageDataGenerator(rescale=1.0/255.)
train_generator = train_datagen.flow_from_directory(TRAINING_DIR,
                                                    batch_size=100,
                                                    class_mode='binary',
                                                    target_size=(150, 150))

VALIDATION_DIR = "/tmp/cats-v-dogs/testing/"
validation_datagen = ImageDataGenerator(rescale=1.0/255.)
validation_generator = validation_datagen.flow_from_directory(VALIDATION_DIR,
                                                              batch_size=100,
                                                              class_mode='binary',
                                                              target_size=(150, 150))
early_stopping_loss_callback = EarlyStopping(
        monitor='val_loss',
        patience=10,
        min_delta=0.001,
        mode='min',
        restore_best_weights=True
    )

# TensorBoard
log_dir = "logs/fit/" + datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)

history = model.fit(
        train_generator, 
        epochs=EPOUCHS, 
        verbose=1, 
        validation_data=validation_generator,
        callbacks=[early_stopping_loss_callback, tensorboard_callback]
    )

# Exploring how the model training goes
model_training_exploration.model_training_exploration(history)

# Saving the model
model_name = f'trained_model/my_trained_model_date_{CURENT_DATETIME}_epochs_{EPOUCHS}_tf.h5'
history_file_name = f'trained_model/training_history_{CURENT_DATETIME}_epochs-{EPOUCHS}.json'

model.save(model_name)

# # Save model training history as json
with open(history_file_name, 'w') as f:
    json.dump(history.history, f)

print("Model and training history successfully saved !")

