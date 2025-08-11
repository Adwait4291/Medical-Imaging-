# data_processing.py
import tensorflow as tf
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.applications.efficientnet import preprocess_input

# --- CONFIGURATION ---
# CORRECTED: Changed "data" to "Data" to match your folder name.
DATASET_PATH = "Data" 

def _get_augmentation_pipeline(medical_mode: bool, augment_intensity: str) -> tf.keras.Sequential:
    """
    Selects and returns the appropriate data augmentation pipeline.
    """
    print(f"Using {augment_intensity} augmentation for {'medical' if medical_mode else 'general'} imaging.")
    
    if medical_mode:
        if augment_intensity == 'conservative':
            return tf.keras.Sequential([
                tf.keras.layers.RandomRotation(0.05),
                tf.keras.layers.RandomZoom(0.05),
                tf.keras.layers.RandomContrast(0.1),
            ], name="conservative_medical_augmentation")
        elif augment_intensity == 'moderate':
            return tf.keras.Sequential([
                tf.keras.layers.RandomRotation(0.1),
                tf.keras.layers.RandomZoom(0.1),
                tf.keras.layers.RandomContrast(0.15),
                tf.keras.layers.RandomBrightness(0.1),
            ], name="moderate_medical_augmentation")
        else:  # aggressive
            return tf.keras.Sequential([
                tf.keras.layers.RandomRotation(0.15),
                tf.keras.layers.RandomZoom(0.15),
                tf.keras.layers.RandomContrast(0.2),
                tf.keras.layers.RandomBrightness(0.15),
            ], name="aggressive_medical_augmentation")
    else: # General (non-medical) augmentation
        return tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomZoom(0.2),
        ], name="general_augmentation")

def get_datasets(dataset_base_path: str = DATASET_PATH, image_size: tuple = (224, 224), batch_size: int = 8, validation_split_ratio: float = 0.2, medical_mode: bool = True, augment_intensity: str = 'conservative'):
    """
    Loads, preprocesses, and optimizes training, validation, and test datasets.
    If a 'validation' directory is not found, it automatically splits the training data.
    """
    # CORRECTED: Changed 'train', 'validation', and 'test' to match your folder names.
    train_dir = os.path.join(dataset_base_path, 'Train')
    val_dir = os.path.join(dataset_base_path, 'Validation') # Capitalized for consistency
    test_dir = os.path.join(dataset_base_path, 'Test')

    # Train and test directories are mandatory
    for path in [train_dir, test_dir]:
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Mandatory directory not found: '{path}'. Please check your folder names and the DATASET_PATH variable.")
            
    # --- Load Datasets ---
    if os.path.isdir(val_dir):
        print(f"Found dedicated validation directory: '{val_dir}'")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir, label_mode='categorical', image_size=image_size, batch_size=batch_size, shuffle=True
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir, label_mode='categorical', image_size=image_size, batch_size=batch_size, shuffle=False
        )
    else:
        print(f"No validation directory found. Splitting training data with ratio: {validation_split_ratio}")
        train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=validation_split_ratio,
            subset="both",
            seed=123,
            label_mode='categorical',
            image_size=image_size,
            batch_size=batch_size,
            shuffle=True
        )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, label_mode='categorical', image_size=image_size, batch_size=batch_size, shuffle=False
    )
    
    class_names = train_ds.class_names
    
    # --- Augmentation and Preprocessing ---
    augmentation_pipeline = _get_augmentation_pipeline(medical_mode, augment_intensity)

    def apply_augmentation_and_preprocessing(image, label):
        image = augmentation_pipeline(image, training=True)
        image = preprocess_input(image)
        return image, label

    def preprocess_for_eval(image, label):
        return preprocess_input(image), label

    # --- Configure Datasets for Performance ---
    AUTOTUNE = tf.data.AUTOTUNE
    
    train_ds = train_ds.map(apply_augmentation_and_preprocessing, num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.map(preprocess_for_eval, num_parallel_calls=AUTOTUNE)
    test_ds = test_ds.map(preprocess_for_eval, num_parallel_calls=AUTOTUNE)

    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

    print(f"Found {len(class_names)} classes: {class_names}")
    print("High-performance tf.data datasets created successfully. ✅")
    
    return train_ds, val_ds, test_ds, class_names

def analyze_class_distribution(train_ds, class_names):
    """Calculates and prints class distribution and returns weights for imbalanced datasets."""
    print("\n--- Analyzing Class Distribution & Calculating Weights ---")
    
    class_counts = np.zeros(len(class_names))
    for _, labels in train_ds:
        class_indices = tf.argmax(labels, axis=1)
        for i in range(len(class_names)):
            class_counts[i] += tf.reduce_sum(tf.cast(tf.equal(class_indices, i), tf.int32)).numpy()

    total_samples = np.sum(class_counts)
    
    print("Training set class distribution:")
    for i, count in enumerate(class_counts):
        percentage = (count / total_samples) * 100 if total_samples > 0 else 0
        print(f"  {class_names[i]}: {int(count)} samples ({percentage:.1f}%)")
        
    class_weights = total_samples / (len(class_names) * class_counts + 1e-6)
    class_weights_dict = {i: weight for i, weight in enumerate(class_weights)}
    
    print("\nCalculated class weights:")
    for i, weight in class_weights_dict.items():
        print(f"  Class '{class_names[i]}': {weight:.3f}")
        
    return class_weights_dict

def visualize_augmented_batch(train_ds):
    """Visualizes a batch of augmented images."""
    for images, labels in train_ds.take(1):
        plt.figure(figsize=(12, 12))
        for i in range(min(9, len(images))):
            ax = plt.subplot(3, 3, i + 1)
            img_display = (images[i].numpy() + 1) / 2.0
            plt.imshow(img_display)
            plt.axis("off")
        plt.suptitle("Data Augmentation Examples")
        plt.show()
        break

if __name__ == '__main__':
    print("--- Testing the Medical Imaging Data Processing Pipeline ---")
    try:
        train_data, val_data, test_data, classes = get_datasets(
            medical_mode=True, augment_intensity='conservative'
        )
        
        class_weights = analyze_class_distribution(train_data, classes)
        
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("Please update the 'DATASET_PATH' variable at the top of this script.")
