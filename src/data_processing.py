import tensorflow as tf

# --- Constants ---
IMAGE_SIZE = (224, 224)
TRAIN_DIR = 'data/train/'
TEST_DIR = 'data/test/'
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE # A special value that tells tf.data to optimize performance dynamically

def get_datasets():
    """
    Creates and returns high-performance tf.data.Dataset objects for training, validation, and testing.
    """
    
    # --- Load the datasets from directories ---
    # This function automatically infers labels from the directory structure and creates a tf.data.Dataset
    print("Loading training and validation data...")
    train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=0.2,
        subset="both",
        seed=123, # Use a seed for reproducibility
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )
    
    print("Loading test data...")
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical',
        shuffle=False # No need to shuffle the test set
    )

    # --- Create a data augmentation layer ---
    # This is more efficient as it can run on the GPU
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ])

    # --- Preprocessing function ---
    def preprocess(image, label):
        # Rescale pixel values to [0, 1]
        return (image / 255.0, label)

    # --- Configure the datasets for performance ---
    
    # Apply preprocessing to all datasets
    train_ds = train_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    test_ds = test_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    
    # Apply augmentation ONLY to the training dataset
    train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)

    # Configure prefetching to load the next batch of data while the current one is being processed
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    print("High-performance tf.data datasets created successfully. ✅")
    
    return train_ds, val_ds, test_ds

if __name__ == '__main__':
    # This code will only run when the script is executed directly
    # It allows us to test the data pipeline independently
    print("Testing the data preprocessing pipeline...")
    train_data, val_data, test_data = get_datasets()
    
    # Let's check a batch of data to make sure it's working
    print("\n--- Sample Batch Info ---")
    for image_batch, label_batch in train_data.take(1):
        print("Image batch shape:", image_batch.shape)
        print("Label batch shape:", label_batch.shape)
        print("--------------------------\n")