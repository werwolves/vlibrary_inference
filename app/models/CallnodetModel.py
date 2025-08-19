import base64
import logging
import re
from typing import Any, Dict

import cv2

from app.models.BaseModel import BaseModel

logger = logging.getLogger("uvicorn")


class CallnodetModel(BaseModel[Dict, Dict]):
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
        # 逆时针转90度
        raw_data = cv2.rotate(raw_data, cv2.ROTATE_90_COUNTERCLOCKWISE)
        # image_rgb = cv2.cvtColor(raw_data, cv2.COLOR_BGR2RGB)
        image_rgb = raw_data

        # 将图像数据转换为PNG格式（你也可以选择JPEG等其他格式）
        _, buffer = cv2.imencode(".png", image_rgb)
        image_base64 = base64.b64encode(buffer).decode("utf-8")
        return {"data": {"image": image_base64}}

    def postprocess(self, model_output: Dict) -> list:
        """
        处理返回结果
        Args:
            model_output: 服务器返回的JSON数据
        Returns:
            处理后的结果，每个元素是一个numpy数组
        """
        infer_res = model_output["predictions"]
        title_str = ""
        callno_str = ""
        author_str = ""
        public_str = ""
        lib_name_str = ""
        other_str = ""
        tmp_callno_info_list = []
        tmp_callno_str_list = []
        # return infer_res
        logger.info(f"infer_res:{infer_res}")
        for infer_item in infer_res:
            # try:
            #     infer_item["pred"]
            # except:
            #     continue

        
            
            
            if infer_item["pred"] == "TITLE":
                title_str += infer_item["transcription"]
            # elif infer_item["pred"] == "CALL_NO":
            #     if infer_item["transcription"] == "2024":
            #         other_str += infer_item["transcription"]
            #     else:
            #         callno_str += infer_item["transcription"]
            elif infer_item["pred"] == "CALL_NO":
                tmp_callno_info_list.append(infer_item)
            elif infer_item["pred"] == "AUTHOR":
                author_str += infer_item["transcription"]
            elif infer_item["pred"] == "PUBLIC":
                public_str += infer_item["transcription"]
            elif infer_item["pred"] == "LIB_NAME":
                lib_name_str += infer_item["transcription"]
            elif infer_item["pred"] == "OTHER":
                other_str += infer_item["transcription"]
        if len(tmp_callno_info_list) > 0:
            # 根据points的中心点的y，从小到大排序
            tmp_callno_info_list.sort(key=lambda x: x["points"][0][1])
            for callno_item in tmp_callno_info_list:
                if re.match(r"^(19|20)\d{2}$", callno_item["transcription"]):
                    continue
                else:
                    tmp_callno_str_list.append(callno_item["transcription"])
            callno_str = "/".join(tmp_callno_str_list)
            if callno_str.startswith("1"):
                callno_str = 'I' + callno_str[1:]
        return {
            "title": title_str,
            "callno": callno_str,
            "author": author_str,
            "public": public_str,
            "lib_name": lib_name_str,
            "other": other_str,
        }
