import tensorflow as tf

# --- Constants ---
IMAGE_SIZE = [224, 224]

def build_model(num_classes, learning_rate=0.001):
    """
    Builds a model for transfer learning.
    Returns both the final compiled model and a reference to the base model.
    """
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=IMAGE_SIZE + [3],
        weights='imagenet', # This will attempt to download weights if not cached
        include_top=False
    )
    base_model.trainable = False

    inputs = base_model.input
    x = tf.keras.layers.GlobalAveragePooling2D(name="avg_pool")(base_model.output)
    x = tf.keras.layers.Dropout(0.3, name="dropout_out")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="pred")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✅ Model built and compiled for initial feature extraction.")
    
    # Return both the full model and the base_model handle
    return model, base_model

def unfreeze_and_recompile(model, base_model, learning_rate=0.0001):
    """
    Unfreezes the base model for fine-tuning.
    Accepts the full model and a direct reference to the base model.
    """
    # Use the direct reference to the base model
    base_model.trainable = True
    
    # Fine-tune from this layer onwards
    fine_tune_at = 200 

    # Freeze all the layers before the `fine_tune_at` layer
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # Re-compile the entire model with the updated trainable status
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✅ Model has been unfrozen and re-compiled for fine-tuning.")
    return model


# The test block is now updated to reflect the new function signatures
if __name__ == '__main__':
    print("--- Testing Model Building ---")
    # Capture both returned objects
    test_model, test_base_model = build_model(num_classes=4, learning_rate=0.001)
    test_model.summary()
    
    print("\n\n--- Testing Model Fine-Tuning ---")
    # Pass both objects to the fine-tuning function
    unfreeze_and_recompile(test_model, test_base_model, learning_rate=0.0001)
    test_model.summary()
    
    print("\n✅ Model script test complete.")