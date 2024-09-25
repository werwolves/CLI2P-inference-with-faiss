
from utils.info_search import CLI2P_search
from PIL import Image
import numpy as np
import os, yaml, json
from tqdm import tqdm

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


if __name__ == "__main__":
    
    # 读取配置文件
    with open('config/config.yaml', 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    
    # 读取图像向量库中图像名称（与图像向量是一一对应关系）
    with open('./img_name_list.json', 'r', encoding='utf-8') as f:
        img_db_img_l = json.load(f)
    # print(f'img_db_img_l:{img_db_img_l}')
    
    searcher = CLI2P_search(**config)


    test_img_dir = r"utils/testdatasets_9_25/test_img"
    acc_collect = []
    for i in os.listdir(test_img_dir):
        if i.endswith(('.jpg','.png','.JPG')):
            img_path = os.path.join(test_img_dir, i)
            pil_img = Image.open(img_path)
            text_path = os.path.splitext(img_path)[0] + '.txt'
            with open(text_path, 'r', encoding='utf-8') as reader:
                text = reader.readline().strip()
            
            
            img_f = searcher.feature_extractor(pil_img,text)

            distances, indexes = searcher.similar_search(vector_query=np.array([img_f]), top_k=len(img_db_img_l))

            # print(f'distances:{distances}')
            # print(f'indexes:{indexes}')
            find_img_no = indexes[0].tolist().index(i)
            # print(f'find_img:{find_img}')
            this_img_acc = 1 - find_img_no/len(img_db_img_l)
            acc_collect.append(this_img_acc)
            ave_acc = sum(acc_collect) / len(acc_collect)
            print(find_img_no, ave_acc)
        # break
    

"""
# ------------------------------ 960 个测试集 ------------------------------------- #
best_epoch_weights-small-add-unsimilar-datasets-9-2.pt  0.9939246961805562
best_epoch_weights-small-ignore-is-similar-datasets-9-2.pt 0.9942719184027786
# ------------------------------ 2076 个测试集 ------------------------------------- #
best_epoch_weights-small-add-unsimilar-datasets-9-2.pt  0.9934121866194463
best_epoch_weights-small-ignore-is-similar-datasets-9-2.pt 0.9961234644213551
"""
        
        
        

        
    
    
    
    
    

