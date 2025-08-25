import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import json
import os

print("Starting model training process...")

#  Configuration 
IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32

EPOCHS = 20
DATA_DIR = 'data/Animals-10'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'validation')
MODEL_SAVE_PATH = 'animal_classifier_model.h5'
CLASSES_SAVE_PATH = 'animal_classes.json'

# 1. Prepare Data Generators 
print(f"Loading images from '{DATA_DIR}'...")
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
validation_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)
validation_generator = validation_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

num_classes = len(train_generator.class_indices)
print(f"Found {num_classes} classes: {list(train_generator.class_indices.keys())}")

# 2. Build the CNN Model 
print("Building the CNN model architecture...")
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

#  3. Train the Model 
print(f"\nStarting training for {EPOCHS} epochs... This will take some time on a CPU. 💪")
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // BATCH_SIZE
)

# 4. Save the Model and Class Indices 
print(f"\nTraining complete! Saving model to '{MODEL_SAVE_PATH}'...")
model.save(MODEL_SAVE_PATH)

class_indices = train_generator.class_indices
# Invert to map index to class name for easier use later
class_indices_inverted = {str(v): k for k, v in class_indices.items()}
with open(CLASSES_SAVE_PATH, 'w') as f:
    json.dump(class_indices_inverted, f)
print(f"Saved class names to '{CLASSES_SAVE_PATH}'.")

print("\nAll done! You are now ready to run the prediction app.")