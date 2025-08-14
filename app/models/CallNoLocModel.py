from typing import Any, Dict
from app.models.BaseModel import BaseModel, InputType, OutputType
import requests
import base64
import cv2
import numpy as np

class CallNoLocModel(BaseModel[Dict, Dict]):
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
        # image_rgb = cv2.cvtColor(raw_data, cv2.COLOR_BGR2RGB)
        image_rgb = raw_data

        # 将图像数据转换为PNG格式（你也可以选择JPEG等其他格式）
        _, buffer = cv2.imencode('.png', image_rgb)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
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
            处理后的结果，每个元素是一个numpy数组，形状为(N, 2)，其中N是点的数量
        """
        box_list = []   
        for item in model_output["predictions"]:
            box = item.get("box", [])
            if not box:  # 跳过空的box
                continue
            # 确保box是一个numpy数组，形状为(N, 2)
            box = np.array(box, dtype=np.int32)
            if box.size == 0:  # 跳过空的数组
                continue
            # 确保box至少有一个点
            if len(box) < 1:
                continue
            # 确保每个点都有x和y坐标
            if box.shape[1] != 2:
                continue
            box_list.append(box)
        return box_list 