from typing import Any, Dict, List

from app.models.BaseModel import BaseModel


class FaissModel(BaseModel[Dict[str, List[str]], List[float]]):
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
        return {"data": raw_data}

    def postprocess(self, model_output: Dict) -> list:
        """
        处理返回结果
        Args:
            model_output: 服务器返回的JSON数据
        Returns:
            处理后的结果
        """
        # return model_output
        bookname_dict = {}
        barcode_dict = {}
        callno_dict = {}
        for index, item in enumerate(model_output.get("predictions", [])[0]):
            info_list = item.split("$")
            bookname_dict[str(index)] = info_list[0]
            barcode_dict[str(index)] = info_list[1]
            callno_dict[str(index)] = info_list[2]
        return {
            "bookname_dict": bookname_dict,
            "barcode_dict": barcode_dict,
            "callno_dict": callno_dict,
        }
