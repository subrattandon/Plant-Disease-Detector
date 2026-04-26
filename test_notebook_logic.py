import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import traceback

try:
    print("Loading model...")
    cnn = tf.keras.models.load_model('plant_disease_model.keras')
    print("Loading test_set...")
    test_set = tf.keras.utils.image_dataset_from_directory(
        'valid',
        labels="inferred",
        label_mode="categorical",
        class_names=None,
        color_mode="rgb",
        batch_size=32,
        image_size=(128, 128),
        shuffle=False)

    print("Predicting...")
    y_pred = cnn.predict(test_set)
    predicted_categories = tf.argmax(y_pred, axis=1)
    
    print("Getting Ground Truth...")
    true_categories = tf.concat([y for x, y in test_set], axis=0)
    Y_true = tf.argmax(true_categories, axis=1)
    print("Computing metrics...")
    cm = confusion_matrix(Y_true, predicted_categories)
    print("Success without errors!")
except Exception as e:
    print(traceback.format_exc())
