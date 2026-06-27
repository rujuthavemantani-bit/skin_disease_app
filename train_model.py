import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

IMG_SIZE    = (64, 64)
BATCH_SIZE  = 32
EPOCHS      = 10
DATASET     = "dataset/"
NUM_CLASSES = 7

gen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    horizontal_flip=True,
    zoom_range=0.2
)

train_data = gen.flow_from_directory(
    DATASET, target_size=IMG_SIZE,
    batch_size=BATCH_SIZE, subset="training"
)

val_data = gen.flow_from_directory(
    DATASET, target_size=IMG_SIZE,
    batch_size=BATCH_SIZE, subset="validation"
)

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
model.fit(train_data, validation_data=val_data, epochs=EPOCHS)

os.makedirs("model", exist_ok=True)
model.save("model/skin_model.h5")
print("✅ Model saved → model/skin_model.h5")