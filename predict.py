# import numpy as np
from PIL import Image
# import torch

from utils.utils import Feature_extractor
# ---------------------------

if __name__ == "__main__":
    config = {
        "model_path" : r"model_data\best_epoch_weights.pt", # 112, 96
        "img_h": 112,
        "img_w": 96
    }
    
    feature_extractor = Feature_extractor(**config)

    while True:
        image_1 = input('Input image_1 filename:')
        try:
            image_1 = Image.open(image_1)
        except:
            print('Image_1 Open Error! Try again!')
            continue
        out_put = feature_extractor(image_1)
        print(f"out_put:{out_put}")

