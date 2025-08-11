# =================================================================================
# --- Project Configuration File ---
# =================================================================================
# This file centralizes the core configurations for the project
# to ensure consistency across all scripts.

import os
import random
import numpy as np
import tensorflow as tf

# --- Dataset & Image Config ---
NUM_CLASSES = 4
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
TRAIN_DIR = 'data/train/'
TEST_DIR = 'data/test/'

# --- Reproducibility ---
SEED = 42

def set_seeds(seed=SEED):
    """Sets the random seeds for all relevant libraries for reproducibility."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"🌱 All random seeds set to {seed} for reproducibility.")