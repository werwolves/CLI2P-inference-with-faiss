
from utils.info_search import CLI2P_search
from PIL import Image
import numpy as np
import os, yaml, json, sys, pathlib
__dir__ = pathlib.Path(os.path.abspath(__file__))
sys.path.append("models")
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


if __name__ == "__main__":
    
    
    with open('config/config.yaml', 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    
    file_name_list_path = r'./img_name_list.json'
    if os.path.exists(file_name_list_path):
        with open(file_name_list_path, 'r', encoding='utf-8') as f:
            img_db_img_l = json.load(f)
        
    searcher = CLI2P_search(**config)
    img_path = r'/usr/projects/explore/CLI2P-inference-with-faiss/utils/testdatasets_9_25/test_img/30031336.jpg'
    text_path = r'/usr/projects/explore/CLI2P-inference-with-faiss/utils/testdatasets_9_25/test_img/30031336.text'
    pil_img = Image.open(img_path)
    with open(text_path, 'r', encoding='utf-8') as reader:
        text = reader.readline().strip()
    img_f = searcher.feature_extractor(pil_img, text)
  
    distances, indexes = searcher.similar_search(vector_query=np.array([img_f]), top_k=int(len(img_db_img_l)*(1-0.95)))

    print(f'distances:{distances}')
    print(f'indexes:{indexes}')
    
    
 
        
    
    
    
    
    

