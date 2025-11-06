# Rock–Paper–Scissors Image Classifier (TensorFlow)

This repository contains a Convolutional Neural Network (CNN) model built with TensorFlow / Keras to classify hand gesture images into **Rock**, **Paper**, or **Scissors**.

The dataset used is the public rockpaperscissors dataset from Dicoding (released on GitHub). Data augmentation is applied to improve model generalization, and an early–stop custom callback is used to stop training once accuracy reaches 97%.

---

## Features

- CNN model built from scratch (no transfer learning)
- Data augmentation (rotation, shift, zoom, shear, flip)
- Validation split from training directory (40%)
- RMSProp optimizer
- Custom accuracy callback (auto stop at ±97%)
- Simple prediction script for uploaded images

---

## Model Architecture

Loss function: `sparse_categorical_crossentropy`  
Optimizer: `RMSProp(learning_rate=0.0001)`

---

## Training

```python
history = model.fit(
    train_generator,
    steps_per_epoch=25,
    epochs=100,
    validation_data=validation_generator,
    validation_steps=5,
    verbose=2,
    callbacks=[callbacks()]
)
```

Training automatically stops when accuracy ≥ 97%.

---

## Prediction (Single Image Upload)

```python
classes = model.predict(images, batch_size=10)
if classes[0, 0] == 1:
print('paper')
elif classes[0, 1] == 1:
print('rock')
elif classes[0, 2] == 1:
print('scissors')
```

Images are uploaded using Google Colab’s files.upload().

---

## Results

At the end of training, the script prints the final training accuracy:

```python
print("Model Accuracy:", history.history['accuracy'][-1] \* 100, "%")
```

Use the provided plotting code to view loss / accuracy curves.

## Author

This project was created by [Felix Jackquin Kwok Kenzi].

This project is my final project submission while completing the 'Belajar Machine Learning untuk Pemula' course from Dicoding.com.
