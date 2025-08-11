%%writefile optimize.py

# optimize.py
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
import optuna
import mlflow

# Import our custom modules
from data_processing import get_datasets, analyze_class_distribution
from model import VisionModel
from metrics import F1Score 

# --- CONFIGURATION ---
tf.config.optimizer.set_experimental_options({'layout_optimizer': False})
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "Chest_CT_F1_Score_Search" 
N_TRIALS = 50
NUM_CLASSES = 4
INITIAL_EPOCHS = 40
FINE_TUNE_EPOCHS = 40
METRIC_TO_OPTIMIZE = "val_f1_score" 

def objective(trial, train_ds, val_ds, class_weights_dict):
    """The objective function for Optuna, now optimizing for F1 Score."""
    with mlflow.start_run(nested=True):
        params = {
            "model_variant": trial.suggest_categorical("model_variant", ["B0", "B1"]),
            "initial_lr": trial.suggest_float("initial_lr", 1e-4, 1e-2, log=True),
            "fine_tune_lr": trial.suggest_float("fine_tune_lr", 1e-6, 1e-4, log=True),
            "dropout_rate": trial.suggest_float("dropout_rate", 0.3, 0.6), 
            "fine_tune_at": trial.suggest_int("fine_tune_at", 100, 200, step=20)
        }
        mlflow.log_params(params)

        vision_model = VisionModel(num_classes=NUM_CLASSES, model_variant=params["model_variant"])
        vision_model.build(dropout_rate=params["dropout_rate"])
        
        metrics_to_use = ['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall'), F1Score()]
        vision_model.compile(learning_rate=params["initial_lr"], metrics=metrics_to_use)
        
        pruning_callback = optuna.integration.TFKerasPruningCallback(trial, f"{METRIC_TO_OPTIMIZE}")
        
        history = vision_model.model.fit(
            train_ds, epochs=INITIAL_EPOCHS, validation_data=val_ds, 
            class_weight=class_weights_dict, callbacks=[pruning_callback], verbose=0
        )

        vision_model.unfreeze_for_finetuning(fine_tune_at=params["fine_tune_at"])
        vision_model.compile(learning_rate=params["fine_tune_lr"], metrics=metrics_to_use)
        
        total_epochs = INITIAL_EPOCHS + FINE_TUNE_EPOCHS
        
        # --- CORRECTED: Start the next epoch count correctly ---
        # We add 1 to the last epoch to prevent reporting a duplicate step.
        initial_fine_tune_epoch = history.epoch[-1] + 1
        
        history_fine_tune = vision_model.model.fit(
            train_ds, epochs=total_epochs, 
            initial_epoch=initial_fine_tune_epoch, # Use the corrected start epoch
            validation_data=val_ds, class_weight=class_weights_dict, 
            callbacks=[pruning_callback], verbose=0
        )
        # --------------------------------------------------------
        
        best_metric_value = max(history_fine_tune.history.get(METRIC_TO_OPTIMIZE, [0]))
        mlflow.log_metric(f"best_{METRIC_TO_OPTIMIZE}", best_metric_value)
        mlflow.keras.log_model(vision_model.model, f"model_trial_{trial.number}")
        
        return best_metric_value

if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    print("Loading datasets for F1 Score optimization...")
    train_ds, val_ds, _, class_names = get_datasets(augment_intensity='moderate')
    class_weights = analyze_class_distribution(train_ds, class_names)
    
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=7)
    study = optuna.create_study(direction="maximize", pruner=pruner)
    
    objective_fn = lambda trial: objective(trial, train_ds, val_ds, class_weights)
    
    with mlflow.start_run(run_name="Optuna_F1_Score_Search"):
        mlflow.log_param("n_trials", N_TRIALS)
        study.optimize(objective_fn, n_trials=N_TRIALS, timeout=7200)

    print("\n--- Optimization Finished ---")
    best_trial = study.best_trial
    print("Best trial found:")
    print(f"  Value ({METRIC_TO_OPTIMIZE}): {best_trial.value:.4f}")
    print("  Best Parameters: ")
    for key, value in best_trial.params.items():
        print(f"    {key}: {value}")
