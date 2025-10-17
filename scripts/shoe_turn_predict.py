import os
from pathlib import Path
from ultralytics import YOLO
import numpy as np
import tensorflow as tf

dirname = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(dirname, '..'))
model_path = os.path.join(parent_dir, "shoe_shelf/yolo_models/best.pt")
model = YOLO(model_path)

# Path to the folder containing images
# folder_path = os.path.join(parent_dir, "shoe_shelf/shoe_spacing_training/shoe_organized")
folder_path = os.path.join(parent_dir, "shoe_shelf/shoe_turn_validation")

# Loop through all the images in the folder
tensor_list = []
for img_path in Path(folder_path).rglob('*.jpg'):
        # Make prediction
    results = model.predict(img_path, save=True, save_txt=True)
    for result in results:
        base_name = os.path.basename(result.path)
        tensor = result.boxes.numpy().xyxyn
        index = np.where(result.boxes.numpy().cls == 0)
        if len(index[0]) > 0:
            tensor = np.delete(tensor, index[0], 0)
        for t in tensor:
            tensor_with_label = np.array(t)
            if(base_name.startswith("shoe_organized")):
                organized_array = np.array([0,0,0,0])
                tensor_with_label = np.vstack((tensor_with_label, organized_array))
            else:
                disorganized_array = np.array([1,0,0,0])
                tensor_with_label = np.vstack((tensor_with_label, disorganized_array))
            tensor_list.append(tensor_with_label)

parent_tensor = tf.stack(tensor_list)
print(parent_tensor.shape)
np.save('shoe_turn_validation.npy', parent_tensor.numpy())