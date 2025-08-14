from typing import Any, Dict

import cv2
import logging
import numpy as np
from app.models.BaseModel import BaseModel, InputType, OutputType
import requests
import base64
class XfeatModel(BaseModel[Dict, Dict]):
    def init(self):
        """初始化模型"""
        pass
    
    def preprocess(self, raw_data: Any) -> Dict:
        """
        预处理输入数据
        Args:
            raw_data: 输入图像数据
        Returns:
            处理后的数据字典
        """
        assert len(raw_data) == 2, "输入数据必须是2张图片"
        image_list = []
        for image in raw_data:
            # image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 将图像数据转换为PNG格式（你也可以选择JPEG等其他格式）
            image_rgb = image
            _, buffer = cv2.imencode('.png', image_rgb)
            image_base64 = base64.b64encode(buffer).decode('utf-8')
            image_list.append(image_base64)
        return {
            "data": {
                "image": image_list
            }
        }
    
    
    def postprocess(self, model_output: Dict) -> list:
        """
        处理返回结果
        Args:
            model_output: 服务器返回的JSON数据
            {"model_name":"xfeat","predictions":[{"line":[[2050,42],[2072,2104]]}],"metadata":{"model_type":"detection","num_detections":1}}
        Returns:
            处理后的结果，每个元素是一个numpy数组
        """
  
        logging.info(model_output)
        assert len(model_output["predictions"]) == 1, "预测结果必须是1个"
        box =  model_output["predictions"][0]['box']
        matrix = model_output["predictions"][0]['matrix']
        angle = model_output["predictions"][0]['angle']
        return {
            "box": box,
            "matrix": matrix,
            "angle": angle
        }