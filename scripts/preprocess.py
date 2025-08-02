# scripts/preprocess.py
import os
import json
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input

def preprocess_images(image_dir, max_images=5000):
    """
    Preprocess the images: resize and convert to feature vectors.
    """
    image_features = []
    for i, img_name in enumerate(os.listdir(image_dir)):
        if i >= max_images: break
        img_path = os.path.join(image_dir, img_name)
        img = load_img(img_path, target_size=(224, 224))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)  # Preprocess for VGG16
        image_features.append(img_array)
    
    return np.array(image_features)

def preprocess_captions(captions_file):
    """
    Preprocess the captions by tokenizing and encoding them.
    """
    with open(captions_file, 'r') as f:
        captions = json.load(f)
    
    # Implement tokenization and padding if necessary
    # For example, you can use the Tokenizer class from Keras to tokenize the captions
    
    return captions  # Return processed captions

# Example usage
image_features = preprocess_images('data/train2014')  # Image folder
captions = preprocess_captions('data/annotations/captions_train2014.json')
