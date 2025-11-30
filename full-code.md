# MNIST Handwritten Digit Classifier — English-Only Full Code

```python
"""Complete end-to-end pipeline for the MNIST MLP project (English only)."""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

OUTPUT_DIR = pathlib.Path("artifacts")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def show_samples(X: np.ndarray, y: np.ndarray, n_samples: int = 9) -> None:
    """Save a grid of sample images for quick visual inspection."""

    indices = np.random.choice(len(X), size=n_samples, replace=False)
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    for ax, idx in zip(axes.flat, indices):
        ax.imshow(X[idx], cmap="gray")
        ax.set_title(f"Digit: {y[idx]}")
        ax.axis("off")
    fig.suptitle("MNIST Sample Grid", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mnist_samples.png", dpi=150)
    plt.close(fig)


def summarize_classes(y: np.ndarray) -> None:
    """Print a simple class distribution summary."""

    values, counts = np.unique(y, return_counts=True)
    print("Class distribution (training set):")
    for value, count in zip(values, counts):
        bar = "█" * (count // 500)
        print(f"  {value}: {count} | {bar}")


def preprocess_data(X_train: np.ndarray, X_test: np.ndarray,
                    y_train: np.ndarray, y_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize pixels, flatten images, and one-hot encode labels."""

    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    X_train = X_train.reshape((X_train.shape[0], -1))
    X_test = X_test.reshape((X_test.shape[0], -1))

    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    return X_train, X_test, y_train, y_test


def build_model(add_dropout: bool = False, dropout_rate: float = 0.2) -> Sequential:
    """Construct a simple MLP for MNIST classification."""

    model = Sequential(name="MNIST_MLP")
    model.add(Dense(128, activation="relu", input_shape=(784,), name="hidden_1"))
    if add_dropout:
        model.add(Dropout(dropout_rate, name="dropout_1"))
    model.add(Dense(64, activation="relu", name="hidden_2"))
    if add_dropout:
        model.add(Dropout(dropout_rate, name="dropout_2"))
    model.add(Dense(10, activation="softmax", name="output"))
    return model


def plot_training_history(history: tf.keras.callbacks.History) -> None:
    """Persist accuracy and loss curves to disk."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_history.png", dpi=150)
    plt.close(fig)


def visualize_predictions(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
                          title: str, filename: str, color: str) -> None:
    """Save a 3x3 grid highlighting correct or incorrect predictions."""

    indices = np.where(y_true == y_pred)[0] if "Correct" in title else np.where(y_true != y_pred)[0]
    if len(indices) == 0:
        print(f"No samples to visualize for {title.lower()}.")
        return

    indices = np.random.choice(indices, size=min(9, len(indices)), replace=False)
    fig, axes = plt.subplots(3, 3, figsize=(10, 8))
    for ax, idx in zip(axes.flat, indices):
        image = X[idx].reshape(28, 28)
        ax.imshow(image, cmap="gray")
        ax.set_title(f"True: {y_true[idx]} | Pred: {y_pred[idx]}", color=color)
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Persist a confusion matrix heatmap."""

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def cross_validate_model(X: np.ndarray, y: np.ndarray, folds: int = 3, epochs: int = 5) -> list[float]:
    """Run lightweight K-Fold cross-validation to gauge robustness."""

    scores: list[float] = []
    splitter = KFold(n_splits=folds, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(splitter.split(X), start=1):
        model = build_model(add_dropout=True)
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
        model.fit(
            X[train_idx], y[train_idx],
            epochs=epochs,
            batch_size=64,
            validation_data=(X[val_idx], y[val_idx]),
            verbose=0,
        )
        _, acc = model.evaluate(X[val_idx], y[val_idx], verbose=0)
        scores.append(acc)
        print(f"Fold {fold}/{folds} accuracy: {acc:.4f}")
    return scores


def plot_cv_scores(scores: list[float]) -> None:
    """Save a bar chart summarizing cross-validation scores."""

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(np.arange(1, len(scores) + 1), np.array(scores) * 100, color="#4c6ef5")
    ax.axhline(np.mean(scores) * 100, color="#fa5252", linestyle="--",
               label=f"Mean: {np.mean(scores) * 100:.2f}%")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Cross-Validation Accuracy")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cross_validation_results.png", dpi=150)
    plt.close(fig)


def interactive_probe(model: Sequential, X: np.ndarray, y: np.ndarray) -> None:
    """Score a random test sample and emit probability distribution."""

    idx = np.random.randint(0, len(X))
    sample = X[idx:idx + 1]
    probs = model.predict(sample, verbose=0)[0]
    top_pred = np.argmax(probs)
    true_label = y[idx]

    print("Random sample check:")
    print(f"  True label   : {true_label}")
    print(f"  Predicted    : {top_pred}")
    print(f"  Confidence   : {np.max(probs) * 100:.2f}%")
    print("  Top-5 probabilities:")
    for digit in np.argsort(probs)[::-1][:5]:
        print(f"    {digit}: {probs[digit] * 100:.2f}%")

    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    ax.imshow(sample.reshape(28, 28), cmap="gray")
    ax.set_title(f"True: {true_label} | Pred: {top_pred}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "interactive_sample.png", dpi=150)
    plt.close(fig)


def save_model_artifacts(model: Sequential, test_loss: float, test_acc: float,
                         cv_scores: list[float]) -> None:
    """Persist model, weights, and metadata."""

    model.save(OUTPUT_DIR / "mnist_mlp_model.h5")
    model.save_weights(OUTPUT_DIR / "mnist_mlp_weights.h5")

    metadata = {
        "architecture": "MLP",
        "layers": [784, 128, 64, 10],
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "cv_mean_accuracy": float(np.mean(cv_scores)) if cv_scores else None,
        "cv_std_accuracy": float(np.std(cv_scores)) if cv_scores else None,
        "total_parameters": int(model.count_params()),
    }

    with open(OUTPUT_DIR / "model_metadata.json", "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)


def print_final_report(test_loss: float, test_acc: float, cv_scores: list[float]) -> None:
    """Emit a concise project summary."""

    report = f"""
==============================
Final Report: MNIST MLP Project
==============================
Test accuracy : {test_acc * 100:.2f}%
Test loss     : {test_loss:.4f}
CV mean acc   : {np.mean(cv_scores) * 100:.2f}%
CV std dev    : {np.std(cv_scores) * 100:.2f}%
==============================
"""
    print(report)
    with open(OUTPUT_DIR / "final_report.txt", "w", encoding="utf-8") as fp:
        fp.write(report)


def main() -> None:
    print("Loading MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")

    show_samples(X_train, y_train)
    summarize_classes(y_train)

    X_train_proc, X_test_proc, y_train_proc, y_test_proc = preprocess_data(X_train, X_test, y_train, y_test)
    print("Data preprocessed: normalized, flattened, one-hot encoded.")

    model = build_model(add_dropout=False)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
    ]

    print("Training model (8 epochs, batch size 32)...")
    history = model.fit(
        X_train_proc,
        y_train_proc,
        epochs=8,
        batch_size=32,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1,
    )

    plot_training_history(history)

    print("Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test_proc, y_test_proc, verbose=0)
    print(f"Test accuracy: {test_acc * 100:.2f}% | Test loss: {test_loss:.4f}")

    predictions = model.predict(X_test_proc, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    y_true = np.argmax(y_test_proc, axis=1)

    visualize_predictions(X_test_proc, y_true, y_pred, "Incorrect Predictions", "incorrect_predictions.png", "red")
    visualize_predictions(X_test_proc, y_true, y_pred, "Correct Predictions", "correct_predictions.png", "green")
    save_confusion_matrix(y_true, y_pred)

    cv_scores = cross_validate_model(np.vstack([X_train_proc, X_test_proc]),
                                     np.vstack([y_train_proc, y_test_proc]),
                                     folds=3,
                                     epochs=5)
    plot_cv_scores(cv_scores)

    interactive_probe(model, X_test_proc, y_true)

    save_model_artifacts(model, test_loss, test_acc, cv_scores)
    print_final_report(test_loss, test_acc, cv_scores)

    print("Reloading saved model to verify serialization...")
    reloaded = load_model(OUTPUT_DIR / "mnist_mlp_model.h5")
    reloaded_loss, reloaded_acc = reloaded.evaluate(X_test_proc, y_test_proc, verbose=0)
    print(f"Reloaded model accuracy: {reloaded_acc * 100:.2f}% | loss: {reloaded_loss:.4f}")


if __name__ == "__main__":
    main()
```
