
# src/metrics.py
import tensorflow as tf
from tensorflow.keras import backend as K

# This is a stateful metric class for F1 Score, which is necessary for Keras.
class F1Score(tf.keras.metrics.Metric):
    """
    A custom Keras metric to compute the F1 score for multi-class classification.
    """
    def __init__(self, name='f1_score', **kwargs):
        super().__init__(name=name, **kwargs)
        # Initialize Precision and Recall metrics
        self.precision = tf.keras.metrics.Precision()
        self.recall = tf.keras.metrics.Recall()

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Update the state of the precision and recall metrics
        self.precision.update_state(y_true, y_pred, sample_weight)
        self.recall.update_state(y_true, y_pred, sample_weight)

    def reset_state(self):
        # Reset the states of the precision and recall metrics
        self.precision.reset_state()
        self.recall.reset_state()

    def result(self):
        # Calculate the F1 score using the results from precision and recall
        p = self.precision.result()
        r = self.recall.result()
        # Use K.epsilon() to avoid division by zero
        return 2 * ((p * r) / (p + r + K.epsilon()))
