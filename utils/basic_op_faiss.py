import faiss, os, json
import numpy as np
import cv2
from PIL import Image
from abc import ABC, abstractmethod
from tqdm import tqdm





class Basic_OP_FAISS(ABC):
    
    def __init__(self, vector_dim=64, index_type='Flat', 
                 data_dir = None,
                 metric_type=faiss.METRIC_L2, **kwargs): 
        """_summary_
        Args:
            vector_dim:  
            metric_type: 
            index_type:  index 类型
                         'Flat': 暴力精确检索，全局最优，适合数十万级。
            
            data_dir:    图像对应文件夹的路径
            metric_type: 读来不过
        """
        self.vector_dim = vector_dim  # 向量维度
        self.index_type = index_type  # 向量度量类型
        self.metric_type = metric_type # 相似度-度量方式(eg: 内积；欧式距离；曼哈顿距离等)
        # self.test_mode = test_mode
        # self.test_model = test_mode
        self.vector_db = None
        self.vector_query = None
        # self.data_vector_func = data_vector_func # 该函数需要外部写好后，传入此处
        self.data_dir = data_dir # 要求该文件夹下直接存放 图像文件
        self.support_img_format = [".jpg", ".png"]
        # print(f'test_mode:{test_mode}')
        self.img_name_list_path = kwargs["img_name_list_path"]
        self.save_index_db_path = kwargs["save_index_db_path"]
        
        assert self.img_name_list_path.endswith('.json')
        
        if kwargs["rebuild_index_db"]:
            self.update_index_db()
            # print(5*'-','正在重新建立向量数据库','-'*5)
            # self.create_real_vector_db() 
            # self.build_vector_db_index()
            # self.save_index(self.save_index_db_path)
            
        else:
            print(5*'-','加载现有的 向量数据库','-'*5)
            self.load_index(kwargs["save_index_db_path"]) 
            
            with open(self.img_name_list_path,'r',encoding='utf-8') as f:

                self.name_l = json.load(f)
            
            
    def update_index_db(self):
        print(5*'-','正在重新建立向量数据库','-'*5)
        self.create_real_vector_db() 
        self.build_vector_db_index()
        self.save_index(self.save_index_db_path)    
    
    @abstractmethod
    def data_vector_func(self):
        pass
    
    
    def create_real_vector_db(self):   
        """
        1. 将图像转换为 特征向量
        2. 保存图像名称
        summary: 将图像名称和图像特征向量一一对应起来
        """
        # step1： ------------------ 建立基础的 向量数据库   self.vector_db
        model = self.data_vector_func()
        feat_l = []
        self.name_l = []
        # label_d = {}

        img_paths_l = os.listdir(self.data_dir)
        # labels = [os.path.basename(i) for i in img_paths_l]   # 标签暂时 存放图像的名字
        
        for img_no, i in enumerate(tqdm(img_paths_l)):
            if i.endswith(('.jpg','.png')):
                img_path = os.path.join(self.data_dir, i)
                pil_img = Image.open(img_path)
                with open(os.path.splitext(img_path)[0] + '.txt', 'r', encoding='utf-8') as reader:
                    text = reader.readline().strip()
                # label_d[i] = labels[img_no]
                self.name_l.append(i)
                feat =  model(pil_img,text)  # 假定 feat为 1024维的numpy数组
                # print("-="*10)
                # print(f"feat.shape:{feat.shape}")
                feat_l.append(feat)     
        self.vector_db = np.stack(feat_l)     # self.vector_db.shape = (图像个数, 1024)
        
        # step2： ------------------- 将图像的名字按顺序保存起来
        with open(self.img_name_list_path,'w', encoding='utf-8') as f:
            json.dump(self.name_l, f, ensure_ascii=False, indent=4)

        
        
    def build_vector_db_index(self):
        """
        构建向量库索引
        """
        self.index = faiss.index_factory(self.vector_dim,  # 向量维度
                                         self.index_type,  # 索引类型，用于指定索引的存储和搜索方式。例如，Flat 表示平面索引，IVF 表示倒排文件索引等。
                                         self.metric_type) # 度量类型，用于指定索引中使用的相似度度量方式。例如，faiss.METRIC_INNER_PRODUCT 表示使用内积作为度量，而 faiss.METRIC_L2 表示使用欧氏距离。
        print('index.is_trained=',self.index.is_trained) 
        """
        self.index.is_trained 的含义解释
        该属性用于表示索引是否已经经过训练（trained）。这个属性是一个布尔值，返回 True 或 False。
        ---True：表示索引已经训练完成。对于某些类型的索引，如基于聚类的索引（例如倒排文件索引 IVF），训练步骤是必要的，因为它们需要学习数据的聚类结构。
        ---False：False：表示索引尚未训练。对于不需要训练的索引，如平面索引（Flat），这个属性默认为 True，因为它们不需要额外的训练步骤，只需直接添加向量即可。
        ======================
        训练的目的：
        --训练索引的目的主要是为了优化搜索性能和准确性。对于需要训练的索引类型：
        1. 学习数据结构：训练过程中，索引会学习数据的分布特征，例如通过聚类算法找到数据的中心点。
        2. 构建辅助数据结构：训练可以构建一些辅助数据结构，如量化码本（用于量化索引）或划分边界（用于倒排文件索引）。
        3. 提高搜索效率：经过训练的索引在搜索时能够更快地定位到可能的匹配项，从而提高搜索速度。
        """
        if self.vector_db is not None:
            if not self.index.is_trained:
                self.index.train(self.vector_db)
            self.index.add(self.vector_db)
            print(f'index-num:{self.index.ntotal}') # 应该就是向量数据库中的向量个数
            return 
        print(f'create a new and null index......')
        
    def similar_search(self, vector_query, top_k):
        """
        最关键的步骤，相似向量查询
        top_k: 要寻找相似度的前 k 名
        return:
                distance_l: 为每个待检索query最相似TopK的索引list
                top_k_index_l: 为其对应的距离
        """

        distance_l, top_k_index_l= self.index.search(vector_query, top_k)
        # self.name_l
        
        # [  for top_k in top_k_index_l ]
        rebuild_top_k_l = np.zeros_like(top_k_index_l).tolist()
        batch_size_num, top_k_num = top_k_index_l.shape
        
        for i in range(batch_size_num):
            for j in range(top_k_num):
                rebuild_top_k_l[i][j] =  self.name_l[top_k_index_l[i,j]]   # 
        
        
        # return rebuild_top_k_l
        return distance_l, np.array(rebuild_top_k_l,dtype=object)
    
    def add(self, np_vector):
        """
        增加索引向量
        """
        # xa = np.random.random((10000, d)).astype('float32')
        # xa[:, 0] += np.arange(len(xa)) / 1000.                
        # faiss.normalize_L2(xa)
        # index.add(xa)
        if np_vector.shape[-1] !=self.vector_dim:
            print(f'索引向量的维度不满足要求!!!')
            return
        self.index.add(np_vector)
        
    
    def rm(self, idx):
        """
        删除索引向量
        """
        # index.remove_ids(np.arange(1000,1111))
        self.index.remove_ids(idx)
    
    def get_index_info(self):
        # 索引中的向量总数
        index_num = self.index.ntotal 
        # 索引中的维度
        vector_dim = self.index.d
        # 索引类型
        # index_type = self.index.index_type
        # 索引是否已经训练
        index_is_trained = self.index.is_trained
        # 索引辅助数据
        if isinstance(self.index, faiss.IndexIVF):
            print("聚类中心:", self.index.cluster_centers)
        print(f"index-num:{index_num}")
        # print(f"index-type:{index_type}")
        print(f'index-dim:{vector_dim}')
        print(f"index_is_trained:{index_is_trained}")
        
    
    def load_index(self, saved_index_path='image_vector.index'):
        """
        从文件中加载出index
        Args:
            saved_index_path (str, optional): _description_. Defaults to 'image_vector.index'.
        """
        self.index = faiss.read_index(saved_index_path)

    
    def save_index(self,save_index_path='image_vector.index'):
        """
        保存index索引保存起来
        """
        faiss.write_index(self.index, save_index_path)