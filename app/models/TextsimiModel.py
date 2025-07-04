from typing import Dict

import numpy as np

from app.models.BaseModel import BaseModel


class TextsimiModel(BaseModel[tuple[str, list[str]], str]):
    def init(self):
        """初始化模型"""
        pass

    def preprocess(self, raw_data: tuple[str, list[str]]) -> Dict:
        """
        预处理输入数据
        Args:
            raw_data: 输入图像数据
        Returns:
            处理后的数据字典
        """
        return {"data": {"target": raw_data[0], "source": raw_data[1]}}

    def postprocess(self, model_output: Dict) -> str:
        """
        处理返回结果
        Args:
            model_output: 服务器返回的JSON数据
        Returns:
            处理后的结果
        """
        sim_data = model_output.get("predictions", [])
        max_index = np.argmax(sim_data)
        return max_index
