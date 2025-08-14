import re
from typing import Any, Dict

import numpy as np
from app.models.BaseModel import BaseModel, InputType, OutputType
import requests
import base64
import cv2
from sklearn.cluster import KMeans
class OCRModel(BaseModel[Dict, Dict]):
    def init(self):
        """初始化模型"""
        pass
    
    def smart_resize(self, cv_image):
        # 判断图像面积是否小于100*100
        if cv_image.shape[0] * cv_image.shape[1] < 10000:
            # 如果宽大于高，将图像逆时针旋转90度
            if cv_image.shape[0] > cv_image.shape[1]:
                cv_image = cv2.rotate(cv_image, cv2.ROTATE_90_COUNTERCLOCKWISE)
            return cv_image
        max_height = 90
        max_width = 1800
        cv_image = cv2.rotate(cv_image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        grey_image = np.zeros((max_height, max_width, 3), dtype=np.uint8)
        grey_image[:] = (125, 125, 125)
        new_height = max_height if max_height < cv_image.shape[1] else cv_image.shape[1]
        new_width = max_width if max_width < cv_image.shape[1] else cv_image.shape[1]
        new_image = cv2.resize(cv_image, (new_width, new_height))
        # roi = grey_image[0:new_height, 0:new_width]
        grey_image[0:new_height, 0:new_width] = new_image
        return grey_image
    
    def smart_resize_list(self, cv_image_list):
        processed = []
        max_height = 90
        max_width = 1800
        for cvImage in cv_image_list:
            # 逆时针旋转90度
            cvImage = cv2.rotate(cvImage, cv2.ROTATE_90_COUNTERCLOCKWISE)
            grey_image = np.zeros((max_height, max_width, 3), dtype=np.uint8)
            grey_image[:] = (125, 125, 125)
            new_height = max_height if max_height < cvImage.shape[1] else cvImage.shape[1]
            new_width = max_width if max_width < cvImage.shape[1] else cvImage.shape[1]
            new_image = cv2.resize(cvImage, (new_width, new_height))
            # roi = grey_image[0:new_height, 0:new_width]
            grey_image[0:new_height, 0:new_width] = new_image
            processed.append(grey_image)
        return processed

    def preprocess(self, raw_data: Any) -> Dict:
        """
        预处理OCR输入数据
        Args:
            raw_data: 输入图像数据
        Returns:
            处理后的数据字典
        """
        # 将图像转换为RGB格式（如果需要）
        # resized_image = self.smart_resize(raw_data)
        resized_image = cv2.rotate(raw_data, cv2.ROTATE_90_COUNTERCLOCKWISE)
        # image_rgb = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
        image_rgb = resized_image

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
        处理OCR返回结果
        Args:
            model_output: 服务器返回的JSON数据
        Returns:
            处理后的OCR结果
        """
        text_result = ""
        # for item in model_output["predictions"]:
        #     text_result += item.get("text", "")
        boxes = []
        texts = []
        for item in model_output["predictions"]:
            if "box" in item and "text" in item:
                boxes.append(item["box"])
                texts.append(item["text"])

        if not boxes:
            return

        # 计算中心点并聚类
        centers = np.array([np.mean(np.int32(box), axis=0) for box in boxes])
        if len(centers) >= 2:
            kmeans = KMeans(n_clusters=2, init='k-means++', random_state=42).fit(centers[:, 0].reshape(-1, 1))
            right_cluster = np.argmax([np.mean(centers[kmeans.labels_ == i, 0]) for i in range(2)])
        else:
            kmeans = None

        # 绘制框和文字
        for i, (box, text) in enumerate(zip(boxes, texts)):
            box_array = np.int32(box)
            if kmeans is not None and kmeans.labels_[i] == right_cluster:
                pass
            else:
                text_result += text
        return re.sub('[^\u4e00-\u9fa5]+', '', text_result)
    
    