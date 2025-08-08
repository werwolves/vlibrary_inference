from typing import Any, Dict
from app.models.BaseModel import BaseModel, InputType, OutputType
import requests
import base64
import cv2
import numpy as np
class ShelfLocYoloModel(BaseModel[Dict, Dict]):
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
        # 将图像转换为RGB格式（如果需要）
        # ----------------- 原来的写法 ------------
        # image_rgb = cv2.cvtColor(raw_data, cv2.COLOR_BGR2RGB)
        # # 将图像数据转换为PNG格式（你也可以选择JPEG等其他格式）
        image_rgb = raw_data
        _, buffer = cv2.imencode('.png', image_rgb)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        # ----------------- 新的写法 ------------
        # _, buffer = cv2.imencode('.png', raw_data)
        # image_base64 = base64.b64encode(raw_data).decode('utf-8')

        
        
        
        return {
        "data": {
            "image": image_base64
        }
    }
    
    
    def postprocess(self, model_output: Dict) -> list:
        """
        处理返回结果
        Args:
            model_output: 服务器返回的JSON数据
        Returns:
            处理后的结果
        """
        box_list = []
        for item in model_output["predictions"]:
            points = item.get("box", [])
            box_list.append(points)
        box_list = sorted(box_list, key=lambda x: x[0])
        box_list = [np.array(box, dtype=np.int32) for box in box_list]
        return box_list
    