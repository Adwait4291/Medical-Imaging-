%%writefile train.py
# train.py
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import mlflow
from sklearn.metrics import classification_report, confusion_matrix

# Import your custom modules
from data_processing import get_datasets, analyze_class_distribution
from model import VisionModel

# =================================================================================
# --- CONFIGURATION ---
# UPDATE THESE VALUES with the best results from your `optimize.py` run.
# =================================================================================
CONFIG = {
    "NUM_CLASSES": 4,
    "IMAGE_SIZE": [224, 224],
    
    # --- Training Strategy ---
    "INITIAL_EPOCHS": 100, # Can be longer for the final run
    "FINE_TUNE_EPOCHS": 100,
    
    # --- Optimal Hyperparameters (from Optuna) ---
    "MODEL_VARIANT": "B1",
    "LEARNING_RATE": 0.0018,
    "FINE_TUNE_LR": 4.5e-05,
    "DROPOUT_RATE": 0.35,
    "FINE_TUNE_AT": 140,

    # --- Callbacks ---
    "EARLY_STOPPING_PATIENCE": 20,
    "LR_REDUCTION_PATIENCE": 7,
    "LR_REDUCTION_FACTOR": 0.2,
    
    # --- MLflow & Paths ---
    "MLFLOW_EXPERIMENT_NAME": "Chest_CT_Production_Training",
    "MLFLOW_RUN_NAME": "final_run_efficientnet_b1",
    "MODEL_CHECKPOINT_PATH": "best_chest_ct_model.keras",
    "TRAINING_PLOT_PATH": "final_training_history.png",
    "CONFUSION_MATRIX_PATH": "final_confusion_matrix.png",
}
# =================================================================================

def plot_and_save_history(history, fine_tune_history, initial_epochs, file_path):
    """Plots and saves the complete training and validation history."""
    acc = history.history['accuracy'] + fine_tune_history.history.get('accuracy', [])
    val_acc = history.history['val_accuracy'] + fine_tune_history.history.get('val_accuracy', [])
    loss = history.history['loss'] + fine_tune_history.history.get('loss', [])
    val_loss = history.history['val_loss'] + fine_tune_history.history.get('val_loss', [])

    plt.figure(figsize=(16, 8))
    plt.suptitle("Model Training History", fontsize=16)

    plt.subplot(1, 2, 1)
    plt.plot(acc, label='Training Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    plt.axvline(initial_epochs - 1, color='gray', linestyle='--', label='Start Fine-Tuning')
    plt.legend(loc='lower right'); plt.title('Accuracy'); plt.xlabel('Epoch')

    plt.subplot(1, 2, 2)
    plt.plot(loss, label='Training Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.axvline(initial_epochs - 1, color='gray', linestyle='--', label='Start Fine-Tuning')
    plt.legend(loc='upper right'); plt.title('Loss'); plt.xlabel('Epoch')

    plt.savefig(file_path)
    print(f"Training history plot saved to {file_path}")
    plt.close()

def evaluate_and_log_final_metrics(model, test_ds, class_names):
    """Evaluates the model on the test set and logs detailed metrics."""
    print("\n--- Evaluating Final Model on Unseen Test Data ---")
    
    y_pred_probs = model.predict(test_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    y_true = np.concatenate([y for x, y in test_ds], axis=0)
    y_true = np.argmax(y_true, axis=1)
    
    # 1. Log Classification Report to MLflow
    report_str = classification_report(y_true, y_pred, target_names=class_names)
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    print("Final Classification Report:\n", report_str)
    
    # Log overall metrics
    mlflow.log_metric("final_test_accuracy", report_dict["accuracy"])
    mlflow.log_metric("final_test_precision_weighted", report_dict["weighted avg"]["precision"])
    mlflow.log_metric("final_test_recall_weighted", report_dict["weighted avg"]["recall"])
    mlflow.log_metric("final_test_f1_weighted", report_dict["weighted avg"]["f1-score"])

    # 2. Create and Log Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Final Confusion Matrix'); plt.xlabel('Predicted Label'); plt.ylabel('True Label')
    plt.savefig(CONFIG["CONFUSION_MATRIX_PATH"])
    print(f"Confusion matrix saved to {CONFIG['CONFUSION_MATRIX_PATH']}")
    mlflow.log_artifact(CONFIG["CONFUSION_MATRIX_PATH"])
    plt.close()

def main():
    """Main function to orchestrate the final training pipeline."""
    # Disable the layout optimizer for compatibility
    tf.config.optimizer.set_experimental_options({'layout_optimizer': False})
    
    mlflow.set_experiment(CONFIG["MLFLOW_EXPERIMENT_NAME"])
    
    with mlflow.start_run(run_name=CONFIG["MLFLOW_RUN_NAME"]):
        mlflow.log_params(CONFIG)
        
        print("Loading data for final training run...")
        train_ds, val_ds, test_ds, class_names = get_datasets()
        class_weights = analyze_class_distribution(train_ds, class_names)
        
        vision_model = VisionModel(
            num_classes=CONFIG["NUM_CLASSES"],
            image_size=CONFIG["IMAGE_SIZE"],
            model_variant=CONFIG["MODEL_VARIANT"]
        )
        vision_model.build(dropout_rate=CONFIG["DROPOUT_RATE"])
        
        # --- STAGE 1: FEATURE EXTRACTION ---
        print("\n--- Starting Final Feature Extraction ---")
        vision_model.compile(learning_rate=CONFIG["LEARNING_RATE"])
        
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(CONFIG["MODEL_CHECKPOINT_PATH"], save_best_only=True, monitor="val_recall", mode='max', verbose=1),
            tf.keras.callbacks.EarlyStopping(patience=CONFIG["EARLY_STOPPING_PATIENCE"], monitor="val_loss", restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=CONFIG["LR_REDUCTION_FACTOR"], patience=CONFIG["LR_REDUCTION_PATIENCE"], verbose=1),
            tf.keras.callbacks.TensorBoard(log_dir=f"logs/{CONFIG['MLFLOW_RUN_NAME']}")
        ]
        
        history = vision_model.model.fit(
            train_ds, epochs=CONFIG["INITIAL_EPOCHS"], validation_data=val_ds, callbacks=callbacks, class_weight=class_weights
        )

        # --- STAGE 2: FINE-TUNING ---
        print("\n--- Starting Final Fine-Tuning ---")
        vision_model.unfreeze_for_finetuning(fine_tune_at=CONFIG["FINE_TUNE_AT"])
        vision_model.compile(learning_rate=CONFIG["FINE_TUNE_LR"])
        
        total_epochs = CONFIG["INITIAL_EPOCHS"] + CONFIG["FINE_TUNE_EPOCHS"]
        
        history_fine_tune = vision_model.model.fit(
            train_ds, epochs=total_epochs, initial_epoch=history.epoch[-1], validation_data=val_ds, callbacks=callbacks, class_weight=class_weights
        )

        # 5. Final Evaluation and Logging
        evaluate_and_log_final_metrics(vision_model.model, test_ds, class_names)

        # 6. Log training plots and final model artifact
        plot_and_save_history(history, history_fine_tune, len(history.epoch), CONFIG["TRAINING_PLOT_PATH"])
        mlflow.log_artifact(CONFIG["TRAINING_PLOT_PATH"])
        mlflow.keras.log_model(vision_model.model, "final_model")
        
        print(f"\n--- Final training complete. Best model and all artifacts logged to MLflow. --- ✅")

if __name__ == '__main__':
    main()
