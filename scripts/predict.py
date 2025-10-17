import os
from pathlib import Path
from ultralytics import YOLO
import numpy as np
import tensorflow as tf

dirname = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(dirname, '..'))
model_path = os.path.join(parent_dir, "shoe_shelf/yolo_models/best.pt")
model = YOLO(model_path)  # Replace 'path/to/your/best.pt' with your model's path

# Path to the folder containing images
# folder_path = os.path.join(parent_dir, "shoe_shelf/shoe_spacing_training/shoe_organized")
folder_path = os.path.join(parent_dir, "shoe_shelf/shoe_spacing_training")

# Loop through all the images in the folder
tensor_list = []

for img_path in Path(folder_path).rglob('*.jpg'):  # Assuming images are .jpg, adjust the extension if needed
        # Make prediction
    results = model.predict(img_path, save=True, save_txt=True)
    
    for result in results:
        base_name = os.path.basename(result.path)
        tensor = result.boxes.numpy().xyxyn
        index = np.where(result.boxes.numpy().cls == 0)
        if len(index[0]) > 0:
            tensor = np.delete(tensor, index[0], 0)
        if(base_name.startswith("shoe_organized")):
            organized_array = np.array([0,0,0,0])
            tensor = np.vstack((tensor, organized_array))
        else:
            disorganized_array = np.array([1,0,0,0])
            tensor = np.vstack((tensor, disorganized_array))
        tensor_list.append(tensor)
        np.savetxt(file, result.boxes.numpy().xyxyn, delimiter=',', fmt='%d')

parent_tensor = tf.stack(tensor_list)
print(parent_tensor.shape)
np.save('shoe_tensor.npy', parent_tensor.numpy())