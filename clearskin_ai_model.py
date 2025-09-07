# clearskin_ai_model.py
import os
import cv2
import numpy as np
from imgaug import augmenters as iaa
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report

# =============================
# CONFIG
# =============================
train_dir = r"C:\Users\ASUS\Documents\ICBT\Final_Project\Datasets\final_dataset\train"
valid_dir = r"C:\Users\ASUS\Documents\ICBT\Final_Project\Datasets\final_dataset\valid"
classes = ['none', 'mild', 'moderate', 'severe']

# =============================
# DATA LOADING
# =============================
def load_images(dir_path, classes, img_size=(224, 224)):
    images, labels = [], []
    for cls in classes:
        path = os.path.join(dir_path, cls)
        for img_file in os.listdir(path):
            img_path = os.path.join(path, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, img_size)
                images.append(img)
                labels.append(classes.index(cls))
    return np.array(images), np.array(labels)

# =============================
# AUGMENTATION
# =============================
seq = iaa.Sequential([
    iaa.Fliplr(0.5),                     # Horizontal flip
    iaa.Affine(rotate=(-25, 25)),        # Random rotation
    iaa.Multiply((0.8, 1.2))             # Brightness
])

def augment_images(images, labels, aug_count=2):
    aug_images, aug_labels = [], []
    for img, label in zip(images, labels):
        aug_images.append(img)  # original
        aug_labels.append(label)
        for _ in range(aug_count - 1):
            aug_img = seq.augment_image(img)
            aug_images.append(aug_img)
            aug_labels.append(label)
    return np.array(aug_images), np.array(aug_labels)

# =============================
# LOAD DATA
# =============================
X_train, y_train = load_images(train_dir, classes)
X_valid, y_valid = load_images(valid_dir, classes)

# Convert to uint8 for imgaug
X_train = X_train.astype(np.uint8)
X_valid = X_valid.astype(np.uint8)

# Augment train set
X_train_aug, y_train_aug = augment_images(X_train, y_train, aug_count=2)

# Normalize after augmentation
X_train_aug = X_train_aug.astype(np.float32) / 255.0
X_valid = X_valid.astype(np.float32) / 255.0

print(f"Augmented Train: {len(X_train_aug)}, Valid: {len(X_valid)}")

# =============================
# MODEL SETUP
# =============================
base_model = MobileNet(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
predictions = Dense(len(classes), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Freeze base layers
for layer in base_model.layers:
    layer.trainable = False

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# One-hot encode labels
y_train_cat = to_categorical(y_train_aug, len(classes))
y_valid_cat = to_categorical(y_valid, len(classes))

# =============================
# TRAIN PHASE 1 (frozen base)
# =============================
model.fit(X_train_aug, y_train_cat, epochs=10, batch_size=32,
          validation_data=(X_valid, y_valid_cat))

# =============================
# TRAIN PHASE 2 (fine-tune last layers)
# =============================
for layer in base_model.layers[-20:]:
    layer.trainable = True

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X_train_aug, y_train_cat, epochs=5, batch_size=32,
          validation_data=(X_valid, y_valid_cat))

# =============================
# EVALUATION
# =============================
loss, accuracy = model.evaluate(X_valid, y_valid_cat)
print(f"Validation Accuracy: {accuracy * 100:.2f}%")

y_pred = model.predict(X_valid)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_valid_cat, axis=1)

print(classification_report(y_true, y_pred_classes, target_names=classes))

# =============================
# SAVE MODEL
# =============================
model.save(r"C:\Users\ASUS\Documents\ICBT\Final_Project\Datasets\acne_model.h5")
print("Model saved successfully!")
