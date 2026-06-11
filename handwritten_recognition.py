import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Flatten
from sklearn.metrics import classification_report
import numpy as np

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print("Training Data Shape:", x_train.shape)
print("Testing Data Shape:", x_test.shape)

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# Build Model
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_split=0.1
)

# Evaluate
loss, accuracy = model.evaluate(x_test, y_test)

print("\n===== RESULTS =====")
print("Accuracy:", accuracy)

# Predictions
predictions = model.predict(x_test)
y_pred = np.argmax(predictions, axis=1)

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

# Save Model
model.save("handwritten_model.h5")

print("\nModel saved as handwritten_model.h5")