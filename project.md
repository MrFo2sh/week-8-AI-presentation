# Building an Image Classifier for Handwritten Digits Using MLP with Keras and TensorFlow

## Project Overview

This project serves as a capstone for AI deep-learning students, demonstrating foundational concepts in neural networks, data handling, model training, and evaluation. You'll build a Multi-Layer Perceptron (MLP) classifier to recognize handwritten digits (0-9) from the MNIST dataset. MNIST is a classic benchmark dataset consisting of 28×28 grayscale images, with 60,000 training examples and 10,000 test examples.

### Technologies Used

- **Jupyter Notebook**: For interactive coding and visualization
- **Keras**: A high-level API to define and train the model
- **TensorFlow**: As the backend for Keras (Keras is now integrated into TensorFlow as `tf.keras`)
- **MLP Architecture**: A feedforward neural network with multiple hidden layers, suitable for this flattened image classification task

### Prerequisites

- Basic Python knowledge
- Familiarity with NumPy
- Understanding of neural network basics (e.g., activation functions, loss, optimizers)

---

## Step 1: Set Up Your Environment

### 1.1 Install Necessary Libraries

**⚠️ INCOMPLETE CODE:**

```bash
!pip install tensorflow numpy matplotlib scikit-learn
```

**✅ COMPLETE CODE:**

```bash
# For terminal installation
pip install tensorflow numpy matplotlib scikit-learn

# For Jupyter Notebook cell
!pip install tensorflow numpy matplotlib scikit-learn
```

**Note:** TensorFlow includes Keras as `tf.keras`.

### 1.2 Launch Jupyter Notebook

```bash
jupyter notebook
```

Create a new notebook file (e.g., `MNIST_MLP_Classifier.ipynb`).

### 1.3 Import Required Modules

**⚠️ INCOMPLETE CODE:**

```python
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
import numpy as np
```

**✅ COMPLETE CODE:**

```python
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
```

**Explanation:** The original import statement was missing `matplotlib.pyplot` and `KFold` which are used later in the code.

---

## Step 2: Load and Preprocess the MNIST Dataset

### 2.1 Load the Dataset

```python
(X_train, y_train), (X_test, y_test) = mnist.load_data()
```

- `X_train` and `X_test` are image arrays (shape: `(samples, 28, 28)`)
- `y_train` and `y_test` are label arrays (0-9)

### 2.2 Visualize a Sample

```python
plt.imshow(X_train[0], cmap='gray')
plt.title(f'Label: {y_train[0]}')
plt.show()
```

### 2.3 Preprocess the Data

#### Normalize Pixel Values

Normalize pixel values (0-255) to 0-1 for better convergence:

```python
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
```

#### Flatten Images

Flatten the 28×28 images into 1D vectors (784 features) for MLP input:

**⚠️ INCOMPLETE CODE:**

```python
X_train = X_train.reshape((X_train.shape[0], -1))
```

**✅ COMPLETE CODE:**

```python
X_train = X_train.reshape((X_train.shape[0], -1))
X_test = X_test.reshape((X_test.shape[0], -1))
```

**Explanation:** The original code only reshaped `X_train` but forgot to reshape `X_test`, which is required for testing.

#### One-Hot Encode Labels

One-hot encode labels (e.g., 5 becomes `[0,0,0,0,0,1,0,0,0,0]`):

```python
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)
```

---

## Step 3: Build the MLP Model

### 3.1 Define the Model Architecture

Define the model architecture using Keras' Sequential API:

- **Input layer**: 784 neurons (flattened image)
- **Hidden layers**: Two dense layers with ReLU activation (128 and 64 neurons)
- **Output layer**: 10 neurons with softmax for multi-class classification

```python
def build_model():
    model = Sequential([
        Dense(128, activation='relu', input_shape=(784,)),  # Hidden layer 1
        Dense(64, activation='relu'),                        # Hidden layer 2
        Dense(10, activation='softmax')                      # Output layer
    ])
    return model
```

This creates a simple MLP. You can experiment with more layers or neurons.

### 3.2 Compile the Model

**⚠️ INCOMPLETE CODE:**

```python
model = build_model()
```

**✅ COMPLETE CODE:**

```python
model = build_model()
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])
```

**Explanation:** The original code showed the compile statement separately but didn't complete it properly. The compile step is essential before training.

- **Loss**: Categorical cross-entropy for multi-class
- **Optimizer**: Adam (adaptive learning rate)
- **Metrics**: Accuracy for evaluation

### 3.3 View the Model Summary

```python
model.summary()
```

This shows layers, parameters, and shapes—useful for debugging.

---

## Step 4: Train the Model (Initial Training)

### 4.1 Train on the Full Training Set

**⚠️ INCOMPLETE CODE:**

```python
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.
```

**✅ COMPLETE CODE:**

```python
history = model.fit(X_train, y_train,
                   epochs=10,
                   batch_size=32,
                   validation_split=0.2)
```

**Explanation:** The original code had an incomplete `validation_split` parameter (missing the value after the decimal point).

Parameters:

- `epochs=10`: Train for 10 passes over the data
- `batch_size=32`: Process 32 samples per update
- `validation_split=0.2`: Use 20% of training data for validation
- `history` stores training metrics for plotting

### 4.2 Plot Training History

```python
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
```

Look for convergence; if validation accuracy plateaus or drops, consider early stopping or regularization.

### 4.3 Evaluate on Test Set

```python
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f'Test Accuracy: {test_acc:.4f}')
```

Expect ~97-98% accuracy on MNIST with this setup.

---

## Step 5: Perform Cross-Validation Testing

To ensure the model's robustness and avoid overfitting to a single split, use k-fold cross-validation. This splits the data into k folds, trains on k-1, and validates on the remaining fold, repeating k times.

### 5.1 Combine Train and Test Sets (Optional)

```python
X = np.concatenate((X_train, X_test), axis=0)
y = np.concatenate((y_train, y_test), axis=0)
```

### 5.2 Set Up K-Fold

Set up k-fold (e.g., 5 folds):

```python
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
cv_accuracies = []
```

### 5.3 Train and Evaluate in a Loop

**⚠️ INCOMPLETE CODE:**

```python
for train_idx, val_idx in kfold.split(X):
    # Split data
    X_cv_train, X_cv_val = X[train_idx], X[val_idx]
    y_cv_train, y_cv_val = y[train_idx], y[val_idx]

    # Build and compile a new model for each fold
    model = build_model()
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accu

    # Train
    model.fit(X_cv_train, y_cv_train, epochs=10, batch_size=32, verbose=0)
```

**✅ COMPLETE CODE:**

```python
for train_idx, val_idx in kfold.split(X):
    # Split data
    X_cv_train, X_cv_val = X[train_idx], X[val_idx]
    y_cv_train, y_cv_val = y[train_idx], y[val_idx]

    # Build and compile a new model for each fold
    model = build_model()
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # Train
    model.fit(X_cv_train, y_cv_train,
              epochs=10,
              batch_size=32,
              verbose=0)

    # Evaluate
    _, acc = model.evaluate(X_cv_val, y_cv_val, verbose=0)
    cv_accuracies.append(acc)
    print(f'Fold Accuracy: {acc:.4f}')
```

**Explanation:** The original code had an incomplete `metrics` parameter and was missing the evaluation step after training.

### 5.4 Compute Average Performance

```python
avg_acc = np.mean(cv_accuracies)
std_acc = np.std(cv_accuracies)
print(f'Average CV Accuracy: {avg_acc:.4f} (±{std_acc:.4f})')
```

This gives a reliable estimate. Low standard deviation indicates consistency.

---

## Step 6: Make Predictions and Analyze Errors

### 6.1 Predict on Test Samples

```python
predictions = model.predict(X_test)
predicted_labels = np.argmax(predictions, axis=1)
true_labels = np.argmax(y_test, axis=1)
```

### 6.2 Visualize Misclassifications

```python
errors = np.where(predicted_labels != true_labels)[0]
if len(errors) > 0:
    idx = errors[0]
    plt.imshow(X_test[idx].reshape(28, 28), cmap='gray')
    plt.title(f'True: {true_labels[idx]}, Predicted: {predicted_labels[idx]}')
    plt.show()
```

Analyze why errors occur (e.g., ambiguous handwriting).

---

## Step 7: Extensions and Improvements (For Advanced Students)

1. **Add dropout layers** to prevent overfitting:

   ```python
   from tensorflow.keras.layers import Dropout

   model = Sequential([
       Dense(128, activation='relu', input_shape=(784,)),
       Dropout(0.2),
       Dense(64, activation='relu'),
       Dropout(0.2),
       Dense(10, activation='softmax')
   ])
   ```

2. **Experiment with hyperparameters** (e.g., learning rate, layers) using Keras Tuner

3. **Compare with CNNs** to see why convolutions outperform MLP on images

4. **Deploy the model**:

   ```python
   # Save model
   model.save('mnist_mlp.h5')

   # Load model for inference
   loaded_model = tf.keras.models.load_model('mnist_mlp.h5')
   ```

5. **Ethical considerations**: Discuss biases in handwriting recognition (e.g., cultural digit styles)

---

## Project Deliverables

1. **Jupyter Notebook** with code, explanations, plots, and results
2. **Report**: Summarize architecture, training process, CV results, and insights (e.g., 2-3 pages)
3. **Presentation**: Demo the notebook and discuss challenges

---

## Summary of Issues Found and Fixed

### 1. Missing Imports

- **Issue**: `matplotlib.pyplot` and `KFold` were used but not imported initially
- **Fixed**: Added complete import statements at the beginning

### 2. Incomplete Test Data Preprocessing

- **Issue**: Only `X_train` was reshaped, `X_test` was forgotten
- **Fixed**: Added `X_test` reshaping

### 3. Incomplete `validation_split` Parameter

- **Issue**: `validation_split=0.` was incomplete
- **Fixed**: Changed to `validation_split=0.2`

### 4. Incomplete `metrics` Parameter

- **Issue**: `metrics=['accu` was cut off in cross-validation loop
- **Fixed**: Completed to `metrics=['accuracy']`

### 5. Missing Model Compilation

- **Issue**: Model compilation was shown separately but not properly integrated
- **Fixed**: Added complete compilation code after model building

### 6. Missing Evaluation in Cross-Validation

- **Issue**: The cross-validation loop didn't include the evaluation step
- **Fixed**: Added complete evaluation code with accuracy tracking

---

## Expected Results

- **Test Accuracy**: ~97-98% on MNIST dataset
- **Cross-Validation Accuracy**: Similar performance with low standard deviation
- **Training Time**: Approximately 2-3 minutes on modern hardware
- **Model Size**: ~100K parameters

---

## Troubleshooting Tips

1. **Low Accuracy**: Check data preprocessing (normalization, reshaping)
2. **Overfitting**: Add dropout layers or reduce model complexity
3. **Memory Issues**: Reduce batch size or number of training samples
4. **Slow Training**: Use GPU acceleration with TensorFlow-GPU
5. **Import Errors**: Ensure all dependencies are installed correctly

---

## References

- [MNIST Database](http://yann.lecun.com/exdb/mnist/)
- [TensorFlow Keras Documentation](https://www.tensorflow.org/api_docs/python/tf/keras)
- [Scikit-learn KFold Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html)
