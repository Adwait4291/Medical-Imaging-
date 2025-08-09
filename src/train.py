import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.utils import class_weight

# Import our custom modules
from data_processing import get_datasets
from model import build_model, unfreeze_and_recompile

# =================================================================================
# --- CONFIGURATIONS & HYPERPARAMETERS ---
# =================================================================================

# --- Training Strategy ---
NUM_CLASSES = 4
INITIAL_EPOCHS = 20          # Epochs for the initial feature extraction stage
FINE_TUNE_EPOCHS = 20          # Max epochs for the fine-tuning stage

# --- Hyperparameters ---
LEARNING_RATE = 0.001        # Initial learning rate for Adam optimizer
FINE_TUNE_LR = 0.00001       # A very low learning rate for the fine-tuning stage

# --- Callbacks Configuration ---
EARLY_STOPPING_PATIENCE = 5  # Stop if val_loss doesn't improve for 5 epochs
LR_REDUCTION_PATIENCE = 2    # Reduce LR if val_loss doesn't improve for 2 epochs
LR_REDUCTION_FACTOR = 0.2    # Reduce LR by a factor of 0.2 (e.g., 0.001 -> 0.0002)

# --- Paths and Naming ---
MODEL_CHECKPOINT_PATH = "best_model.keras"
TRAINING_PLOT_PATH = "training_history.png"
TENSORBOARD_LOG_DIR = "logs"

# =================================================================================


def plot_history(history, fine_tune_history, initial_epochs):
    """Plots the training and validation accuracy and loss."""
    acc = history.history['accuracy'] + fine_tune_history.history['accuracy']
    val_acc = history.history['val_accuracy'] + fine_tune_history.history['val_accuracy']
    loss = history.history['loss'] + fine_tune_history.history['loss']
    val_loss = history.history['val_loss'] + fine_tune_history.history['val_loss']

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(acc, label='Training Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    plt.axvline(initial_epochs - 1, color='gray', linestyle='--', label='Start Fine-Tuning')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')

    plt.subplot(1, 2, 2)
    plt.plot(loss, label='Training Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.axvline(initial_epochs - 1, color='gray', linestyle='--', label='Start Fine-Tuning')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')

    plt.savefig(TRAINING_PLOT_PATH)
    print(f"Training history plot saved to {TRAINING_PLOT_PATH}")


def main():
    """Main function to orchestrate the entire training pipeline."""
    
    # 1. Load Data
    print("Loading data...")
    train_ds, val_ds, test_ds = get_datasets()
    
    # 2. Compute Class Weights
    print("Calculating class weights...")
    train_labels = np.concatenate([y for x, y in train_ds], axis=0)
    train_labels = np.argmax(train_labels, axis=1)
    
    class_weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weights_dict = dict(enumerate(class_weights))
    print("Class weights calculated:", class_weights_dict)

    # 3. Build the Model
    print("\nBuilding model...")
    # CORRECTED: Unpack the returned tuple into two separate variables
    model, base_model = build_model(num_classes=NUM_CLASSES, learning_rate=LEARNING_RATE)

    # 4. Define Advanced Callbacks
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(MODEL_CHECKPOINT_PATH, save_best_only=True, monitor="val_accuracy", mode='max')
    early_stopping_cb = tf.keras.callbacks.EarlyStopping(patience=EARLY_STOPPING_PATIENCE, monitor="val_loss", restore_best_weights=True)
    reduce_lr_cb = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=LR_REDUCTION_FACTOR, patience=LR_REDUCTION_PATIENCE, verbose=1)
    tensorboard_cb = tf.keras.callbacks.TensorBoard(log_dir=TENSORBOARD_LOG_DIR)
    
    callbacks = [checkpoint_cb, early_stopping_cb, reduce_lr_cb, tensorboard_cb]

    # --- STAGE 1: FEATURE EXTRACTION ---
    print(f"\n--- Starting Feature Extraction (Training for up to {INITIAL_EPOCHS} epochs) ---")
    history = model.fit(
        train_ds,
        epochs=INITIAL_EPOCHS,
        validation_data=val_ds,
        callbacks=callbacks,
        class_weight=class_weights_dict
    )

    # --- STAGE 2: FINE-TUNING ---
    print("\nUnfreezing model for fine-tuning...")
    # CORRECTED: Pass both the 'model' and the 'base_model' to the function
    model = unfreeze_and_recompile(model, base_model, learning_rate=FINE_TUNE_LR)

    print(f"\n--- Starting Fine-Tuning (Training for up to {FINE_TUNE_EPOCHS} more epochs) ---")
    total_epochs = INITIAL_EPOCHS + FINE_TUNE_EPOCHS
    history_fine_tune = model.fit(
        train_ds,
        epochs=total_epochs,
        initial_epoch=history.epoch[-1],
        validation_data=val_ds,
        callbacks=callbacks
    )

    # 5. Final Steps
    print("\n--- Training complete. Evaluating best model on test data ---")
    loss, accuracy = model.evaluate(test_ds)
    print(f"Final Test Accuracy: {accuracy*100:.2f}%")

    # 6. Save Artifacts
    plot_history(history, history_fine_tune, INITIAL_EPOCHS)
    print(f"Best model saved at: {MODEL_CHECKPOINT_PATH} ✅")

if __name__ == '__main__':
    main()