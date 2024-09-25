# import numpy as np
from PIL import Image
# import torch
import os, yaml 

import os, yaml, json, sys, pathlib
# __dir__ = pathlib.Path(os.path.abspath(__file__))
# sys.path.append("models")

from utils.utils import Feature_extractor
# ---------------------------

if __name__ == "__main__":
    with open('config/config.yaml', 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    
    feature_extractor = Feature_extractor(**config)

    while True:
        image_1_path = input('Input image_1 filename:')
        try:
            image_1 = Image.open(image_1_path)
            txt_path = os.path.splitext(image_1_path)[0] + '.txt'
            print(f'txt_path:{txt_path}')
            with open(txt_path, 'r', encoding='utf-8') as reader:
                text1 = reader.readline()
        except:
            print('Image_1 Open Error! Try again!')
            continue
        out_put = feature_extractor(image_1,text1)
        print(f"out_put:{out_put}")
        print(f"out_put.shape:{out_put.shape}")

