from utils.info_search import Img_search, Img_search_native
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
    
    searcher = Img_search_native(**config)


    index = searcher.feature_extractor.mostSim([Image.open('./test_4/30030025_1.jpg'), Image.open('./test_4/30030127.jpg')], 
                                               ["./test_4/30030025_1.jpg的ocr结果", "./test_4/30030127.jpg的ocr结果"], 
                                                Image.open('./test_4/30030025.jpg'))
    print(f'index:{index}')


    # test_img_dir = r"./utils/testdatasets_9_2_1/test_img"
    # acc_collect = []
    # for i in os.listdir(test_img_dir):
    #     img_path = os.path.join(test_img_dir, i)
    #     pil_img = Image.open(img_path)
    #     img_f = searcher.feature_extractor(pil_img)

    #     distances, indexes = searcher.similar_search(vector_query=np.array([img_f]), top_k=len(img_db_img_l))

    #     # print(f'distances:{distances}')
    #     # print(f'indexes:{indexes}')
    #     find_img_no = indexes[0].tolist().index(i)
    #     # print(f'find_img:{find_img}')
    #     this_img_acc = 1 - find_img_no/len(img_db_img_l)
    #     acc_collect.append(this_img_acc)
    #     ave_acc = sum(acc_collect) / len(acc_collect)
    #     print(find_img_no, ave_acc)
        # break
    