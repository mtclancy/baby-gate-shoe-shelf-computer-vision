import os
from pathlib import Path
from ultralytics import YOLO
import numpy as np
import tensorflow as tf

dirname = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(dirname, '..'))

yolo_model_path = os.path.join(parent_dir, "shoe_shelf/yolo_models/best.pt")
yolo_model = YOLO(yolo_model_path)

shoe_distance_model_path = os.path.join(parent_dir, "shoe_shelf/tensorflow_models/shoe_distance")
shoe_distance_model = tf.keras.models.load_model(shoe_distance_model_path)

shoe_turn_model_path = os.path.join(parent_dir, "shoe_shelf/tensorflow_models/shoe_turn_model")
shoe_turn_model = tf.keras.models.load_model(shoe_turn_model_path)

shoe_test_base_path = os.path.join(parent_dir, "shoe_shelf/shoe_test_imgs")

def predict_shoe_turn(predictions):
    turned_shoes = []
    for i in predictions:
            input_array = np.array([i])
            turn_results = shoe_turn_model.predict(input_array)
            for r in turn_results:
                if r[0] > 0.5:
                    turned_shoes.append(r[0])
    return turned_shoes

def predict_shoe_spacing(predictions, classes):
    index = np.where(classes == 2)[0]
    shoe_spacing_issues = []
    if len(index) == 2:
        shoe_pair = tf.constant([predictions[index[0]], predictions[index[1]]])
        shoe_pair = tf.reshape(shoe_pair, [8,])
        input_array = np.array([shoe_pair])
        distance_results = shoe_distance_model.predict(input_array)
        for r in distance_results:
            if r[0] > 0.5:
                shoe_spacing_issues.append(r[0])
    return shoe_spacing_issues

def print_message(spacing_errors, turn_errors):
    
    if spacing_errors == 0 and turn_errors == 0:
        return "Shoe shelf looks good!"
    elif spacing_errors == 1 and turn_errors == 0:
        return "One pair of shoes is not spaced properly."
    elif spacing_errors == 0 and turn_errors == 1:
        return "One shoe is turned incorrectly"
    elif spacing_errors == 0 and turn_errors > 1:
        return "Multiple shoes are turned incorrectly"
    elif spacing_errors == 1 and turn_errors == 1:
        return "A pair of shoes is not spaced properly and one shoe is turned."
    else:
        return "Multiple shoes are spaced incorrectly, and multiple shoes are turned.  Get it together!"


def analyze_shoe_shelf(file_path):
    results = yolo_model.predict(file_path)
    messages = []
    for result in results:
        image_predictions = result.boxes.numpy().xyxyn
        image_classes = result.boxes.numpy().cls
        index = np.where(result.boxes.numpy().cls == 0)
    
        if len(index[0]) > 0:
            image_predictions = np.delete(image_predictions, index[0], 0)
            image_classes = np.delete(image_classes, index[0], 0)
        turned_shoes = predict_shoe_turn(image_predictions)
        shoe_spacing_issues = predict_shoe_spacing(image_predictions, image_classes)
        
        messages.append(print_message(len(shoe_spacing_issues), len(turned_shoes)))
    print(messages)

# analyze_shoe_shelf(f"{shoe_test_base_path}/shoe_disorganized_1.jpg")
# analyze_shoe_shelf(f"{shoe_test_base_path}/shoe_disorganized_4.jpg")
# analyze_shoe_shelf(f"{shoe_test_base_path}/shoe_disorganized_6.jpg")
# analyze_shoe_shelf(f"{shoe_test_base_path}/shoe_disorganized_16.jpg")
analyze_shoe_shelf(f"{shoe_test_base_path}/shoe_organized_0.jpg")
# analyze_shoe_shelf(f"{shoe_test_base_path}/shoe_organized_8.jpg")