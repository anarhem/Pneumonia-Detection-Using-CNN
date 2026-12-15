import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import cv2
import numpy as np
import random
import math
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

# Parameters
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
EPOCHS     = 10
MAX_SAMPLES_PER_CLASS = 1000

# Function to load images and masks
def load_class_data(class_dir, label):
    img_folder = os.path.join(class_dir, 'images')
    msk_folder = os.path.join(class_dir, 'masks')
    if not os.path.isdir(img_folder):
        img_folder = class_dir
    if not os.path.isdir(msk_folder):
        msk_folder = class_dir

    img_files = sorted([f for f in os.listdir(img_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    msk_files = sorted([f for f in os.listdir(msk_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    paired = list(zip(img_files, msk_files))
    random.shuffle(paired)
    paired = paired[:MAX_SAMPLES_PER_CLASS]

    images, masks, labels = [], [], []
    for img_name, msk_name in paired:
        img_path = os.path.join(img_folder, img_name)
        msk_path = os.path.join(msk_folder, msk_name)

        img = cv2.imread(img_path)
        msk = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None:
            continue

        img = cv2.resize(img, IMG_SIZE)
        msk = cv2.resize(msk, IMG_SIZE)
        img = img.astype(np.float16) / 255.0
        msk = msk.astype(np.float16) / 255.0

        images.append(img)
        masks.append(msk[..., np.newaxis])
        labels.append(label)

    print(f"Loaded {len(images)} pairs from {class_dir}")
    return images, masks, labels

# Main script
base_dir = input("Enter dataset base path: ").strip()

# Only COVID and Normal classes
classes = {0: 'COVID', 1: 'Normal'}
all_images, all_masks, all_labels = [], [], []
for label, cls_name in classes.items():
    cls_dir = os.path.join(base_dir, cls_name)
    imgs, msks, labs = load_class_data(cls_dir, label)
    all_images.extend(imgs)
    all_masks.extend(msks)
    all_labels.extend(labs)

images = np.array(all_images, dtype=np.float16)
masks  = np.array(all_masks, dtype=np.float16)
labels = to_categorical(all_labels, num_classes=len(classes))

print(f"Total images after sampling: {images.shape[0]}")
print(f"Total masks after sampling: {masks.shape[0]}")

# Split data
x_train, x_test, y_train, y_test, m_train, m_test = train_test_split(
    images, labels, masks, test_size=0.2, random_state=42
)

# Generators for training and validation
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)
validation_datagen = ImageDataGenerator()

train_generator = train_datagen.flow(x_train, y_train, batch_size=BATCH_SIZE, shuffle=True, seed=42)
validation_generator = validation_datagen.flow(x_test, y_test, batch_size=BATCH_SIZE, shuffle=False, seed=42)

# Build model
model = models.Sequential([
    layers.Input(shape=(*IMG_SIZE, 3)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Dropout(0.2),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Dropout(0.2),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Dropout(0.2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(len(classes), activation='softmax')
])

# Compile model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Calculate steps per epoch
steps_per_epoch = math.ceil(len(x_train) / BATCH_SIZE)
validation_steps = math.ceil(len(x_test) / BATCH_SIZE)

# Train model
history = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    validation_data=validation_generator,
    validation_steps=validation_steps,
    epochs=EPOCHS
)

# Evaluation
loss, acc = model.evaluate(validation_generator)
print(f"Validation Accuracy: {acc*100:.2f}%")

# Plot metrics
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.legend()
plt.tight_layout()
# show non-blocking plot
plt.show(block=False)

# Prediction function
def predict_image(model, image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, IMG_SIZE).astype(np.float16) / 255.0
    img = np.expand_dims(img, axis=0)
    preds = model.predict(img)
    class_idx = np.argmax(preds, axis=1)[0]
    prediction = classes[class_idx]
    print(f"The model predicts that the patient is: {prediction}")

if __name__ == '__main__':
    while True:
        choice = input("Enter '1' to test a single image (or 'q' to quit): ").strip()
        if choice == '1':
            test_img = input("Enter path to test image: ").strip()
            predict_image(model, test_img)
        elif choice == '2':
            test_base = input("Enter test dataset base path: ").strip()
            img_dir = os.path.join(test_base, 'images')
            if not os.path.isdir(img_dir):
                print(f"Images folder not found in {test_base}")
            else:
                for fname in sorted(os.listdir(img_dir)):
                    if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                        predict_image(model, os.path.join(img_dir, fname))
        elif choice.lower() in ('q', 'quit', 'exit'):
            print("Exiting. Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")
