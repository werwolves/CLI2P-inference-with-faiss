from .basic_op_faiss import Basic_OP_FAISS
from .utils import Feature_extractor


class CLI2P_search(Basic_OP_FAISS):
    def __init__(self, **kwargs):
        # super(my_faiss, self).__init__(**kwargs)
        
        self.feature_extractor = Feature_extractor(**kwargs)
        """
        图像对应的向量: feature_extractor(pil_img)
        """
        super().__init__(**kwargs)
        
    def data_vector_func(self): 
        return self.feature_extractor 
 
class Img_search_native:
    def __init__(self, **kwargs):
        # super(my_faiss, self).__init__(**kwargs)
        
        self.feature_extractor = Feature_extractor(**kwargs)
        """
        图像对应的向量: feature_extractor(pil_img)
        """
        # super().__init__(**kwargs)
        
    def data_vector_func(self): 
        return self.feature_extractor 