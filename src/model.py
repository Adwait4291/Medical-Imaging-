%%writefile model.py

# model.py
import tensorflow as tf
import os

# Suppress TensorFlow informational messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

class VisionModel:
    """
    A class to build, compile, and manage a computer vision model
    based on a specified EfficientNet variant for transfer learning.
    This class is designed for robustness and reusability in a production workflow.
    """
    def __init__(self, num_classes: int, image_size: list = [224, 224], model_variant: str = "B0"):
        """
        Initializes the VisionModel.

        Args:
            num_classes (int): The number of output classes for the classifier.
            image_size (list): The input image dimensions [height, width].
            model_variant (str): The EfficientNet variant to use (e.g., "B0", "B4").
        """
        if not hasattr(tf.keras.applications, f"EfficientNet{model_variant}"):
            raise ValueError(f"EfficientNet variant 'B{model_variant}' not found in tf.keras.applications.")
            
        self.num_classes = num_classes
        self.image_size = image_size
        self.input_shape = image_size + [3]
        self.model_variant = model_variant
        self.base_model = None
        self.model = None

    def _get_base_model(self):
        """Dynamically gets the specified EfficientNet base model."""
        model_class = getattr(tf.keras.applications, f"EfficientNet{self.model_variant}")
        return model_class(
            input_shape=self.input_shape,
            weights='imagenet',
            include_top=False
        )

    def build(self, dropout_rate: float = 0.3) -> None:
        """
        Builds the complete model architecture.
        The base model is initially frozen for feature extraction.
        NOTE: Data augmentation is now handled in data_processing.py and is removed from this build step.
        """
        if self.model:
            print("Model has already been built.")
            return

        print(f"Building model with EfficientNet{self.model_variant} base...")
        inputs = tf.keras.layers.Input(shape=self.input_shape, name="input_layer")
        
        # The data augmentation step is now removed from the model itself.
        # The input to the base model will be the preprocessed and augmented data from the tf.data pipeline.
        
        # 1. Base Model (Feature Extractor)
        self.base_model = self._get_base_model()
        self.base_model.trainable = False
        x = self.base_model(inputs, training=False) # Pass the inputs directly

        # 2. Custom Classification Head
        x = tf.keras.layers.GlobalAveragePooling2D(name="avg_pool")(x)
        x = tf.keras.layers.BatchNormalization()(x) # Add BN for stability
        x = tf.keras.layers.Dropout(dropout_rate, name="dropout_out")(x)
        outputs = tf.keras.layers.Dense(self.num_classes, activation="softmax", name="predictions")(x)

        self.model = tf.keras.Model(inputs=inputs, outputs=outputs)
        print("Model built successfully. Base model is FROZEN.")

    def compile(self, learning_rate: float, metrics: list = None) -> None:
        """
        Compiles the model with the Adam optimizer and specified metrics.
        For medical tasks, precision and recall are highly recommended.
        """
        if not self.model:
            raise ValueError("Model must be built before compiling. Call .build() first.")
        
        if metrics is None:
            metrics = [
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        
        print(f"Compiling model with learning rate: {learning_rate}")
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=metrics
        )

    def unfreeze_for_finetuning(self, fine_tune_at: int) -> None:
        """
        Unfreezes the top layers of the base model for fine-tuning.

        Args:
            fine_tune_at (int): The layer index from which to start unfreezing.
        """
        if not self.base_model:
            raise ValueError("Base model not found. Call .build() first.")
            
        self.base_model.trainable = True
        print(f"\nUnfreezing base model from layer {fine_tune_at} onwards.")
        
        for layer in self.base_model.layers[:fine_tune_at]:
            layer.trainable = False

    def summary(self):
        """Prints the model summary."""
        if self.model:
            self.model.summary()
        else:
            print("Model has not been built yet. Call .build() first.")


if __name__ == '__main__':
    """
    This execution block serves as a quick test to ensure the VisionModel class
    can be instantiated, built, and configured correctly.
    """
    print("--- Running a standalone test of the VisionModel class ---")
    
    test_model = VisionModel(num_classes=4, model_variant="B0")
    test_model.build(dropout_rate=0.4)
    test_model.compile(learning_rate=0.001)
    
    print("\n--- Model Summary (Feature Extraction Phase) ---")
    test_model.summary()
    
    test_model.unfreeze_for_finetuning(fine_tune_at=150)
    test_model.compile(learning_rate=0.0001)
    
    print("\n--- Model Summary (Fine-Tuning Phase) ---")
    test_model.summary()
    
    print("\nVisionModel class test completed successfully. ✅")
