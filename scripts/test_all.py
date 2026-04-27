import os
import numpy as np
import tensorflow as tf
from PIL import Image

class_names = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
               'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 
               'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 
               'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 
               'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 
               'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
               'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 
               'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 
               'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 
               'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 
               'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 
               'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 
               'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
               'Tomato___healthy']

# Load model
model = tf.keras.models.load_model('plant_disease_model.keras')

test_dir = 'test'
correct = 0
total = 0

for img_name in sorted(os.listdir(test_dir)):
    if not img_name.endswith('.JPG'):
        continue
    img_path = os.path.join(test_dir, img_name)
    image = Image.open(img_path).convert("RGB")
    image = image.resize((128, 128))
    
    # DO NOT NORMALIZE
    input_arr = np.array(image)
    input_arr = np.expand_dims(input_arr, axis=0)
    
    pred = model.predict(input_arr, verbose=0)
    
    top_class_id = np.argmax(pred)
    top_pred = class_names[top_class_id]
    top_conf = np.max(pred) * 100
    
    print(f"File: {img_name:<30} -> Pred: {top_pred:<35} Conf: {top_conf:.2f}%")
