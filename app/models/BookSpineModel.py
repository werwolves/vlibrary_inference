from typing import Any, Dict

import cv2
import logging
import numpy as np
from sklearn.cluster import KMeans
from app.models.BaseModel import BaseModel, InputType, OutputType
import requests
import base64
class BookSpineModel(BaseModel[Dict, Dict]):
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
        # 将图像数据转换为PNG格式（你也可以选择JPEG等其他格式）
        image_rgb = raw_data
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
            处理后的结果，每个元素是一个numpy数组
        """
        box_list = []   
        logging.info(model_output["predictions"])
        for item in model_output["predictions"]:
            box_list.append(item.get("box", []))
        # box_list = sorted(box_list, key=lambda x: x[0])
        box_list = [np.array(box, dtype=np.int32) for box in box_list]
        # box_list = self.result_filter(box_list)
        return box_list 
    
    def result_filter(self, box_list: list) -> list:
        """
        过滤结果
        1. 判断数量，如果小于5则不执行筛选
        2. 求所有框高度
        3. 对高度进行聚类，筛选保留值较大的那一批
        """
        if len(box_list) < 5:
            return box_list
        
        # 将box_list转换为NumPy数组以便处理
        box_array = np.array(box_list)
        
        # 计算高度
        height_list = box_array[:, 3] - box_array[:, 1]
        
        # 将高度转换为列表以便排序
        height_list = height_list.tolist()
        height_list = sorted(height_list)
        
        # 对高度进行聚类，筛选保留值较大的那一批
        # 使用KMeans进行聚类
        kmeans = KMeans(n_clusters=2, random_state=42)
        # 将高度列表转换为二维数组以便KMeans处理
        height_array = np.array(height_list).reshape(-1, 1)
        kmeans.fit(height_array)
        
        # 获取聚类中心
        cluster_centers = kmeans.cluster_centers_
        
        # 根据聚类中心判断保留哪一批
        if cluster_centers[0] > cluster_centers[1]:
            return box_list
        else:
            return box_list
