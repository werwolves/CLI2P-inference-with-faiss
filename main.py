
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
    
    with open('./img_name_list.json', 'r', encoding='utf-8') as f:
        img_db_img_l = json.load(f)
        
    searcher = CLI2P_search(**config)
    img_path = r'E:\RFID\image-2\1725283432.673936.jpg'
    # img_path = r'D:\projects\RFID\datasets\book_loc\premark_dataset_2024_11_7_all\Images_rgb_2024_8_7_sj_cut\80000600.jpg'
    # img_path = r'./test3/003T190029452.jpg-0enhance-0.jpg'
    pil_img = Image.open(img_path)
    img_f = searcher.feature_extractor(pil_img)
    print(img_f)
    print(img_f.shape)
    distances, indexes = searcher.similar_search(vector_query=np.array([img_f]), top_k=int(len(img_db_img_l)*(1-0.95)))
    # indexes = searcher.similar_search(vector_query=np.array([img_f]), top_k=9)
    # searcher.update_index_db()  # 可以更新 向量数据库
    
    
    # 可以按照这种格式一次性寻找多个图像 对应的相似度图像
    # distances, indexes = searcher.similar_search(vector_query=np.array([img_f,img_f]), top_k=2)  
    print(f'distances:{distances}')
    print(f'indexes:{indexes}')
    
    
    src_dir = config["data_dir"]
    assert os.path.exists(src_dir)
    
    dst_dir = 'find_imgs_corpus'
    import shutil
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir)
    
    for i in indexes[0]:
        src_path = os.path.join(src_dir,i)
        # dst_path = os.path.join(dst_dir,i)
        shutil.copy(src_path, dst_dir)
        
    
    
    
    
    

