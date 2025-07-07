# from app.rapidocr_onnxruntime import RapidOCR
# from app.unet.unet import Unet_onnx
# from app.seg.spine_loc import SpinLoc_onnx
# from app.PictureSimilarity.utils.img_search import Img_search
# from similarities import BertSimilarity
# from ultralytics import YOLO
# import app.det_processs.utility as utility
# from app.det_processs import BookSpineDetector
# from app.bert_inference_with_faiss.utils.info_search import CLI2P_search
import yaml
from app import server_utils
from app.models.model_factory import ModelFactory

class Models:
    def __init__(self):
        """
        初始化模型管理器
        Args:
            model_config_dict: 模型配置字典
        """
        if server_utils.idDocker():
            with open('./app/config.yaml', 'r', encoding='utf-8') as configFile:
                configDict = yaml.load(configFile, Loader=yaml.Loader)
        else:
            with open('./app/config-dev.yaml', 'r', encoding='utf-8') as configFile:
                configDict = yaml.load(configFile, Loader=yaml.Loader)
        model_config_dict = configDict['model']
        # 验证模型列表
        ModelFactory.validate_models(model_config_dict["model_list"])
        
        # 初始化模型字典
        self.models = {}
        for model_name in model_config_dict["model_list"]:
            # model_config = model_config_dict.get(model_name, {})
            self.models[model_name] = ModelFactory.create_model(model_name, model_config_dict)
    
    def get_model(self, model_name):
        """获取指定模型实例"""
        return self.models.get(model_name)


models = Models()
