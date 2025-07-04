from typing import Dict, List

import numpy as np
from pydantic import BaseModel


class Picture(BaseModel):
    """
    图片PO
    """

    # 图片长度
    Length: int
    # 图片宽度
    Width: int
    # 图片名称
    Name: str
    # 图片序号
    Index: int
    # 图片数据
    CvData: np.ndarray


class DataPackPO(BaseModel):
    """
    数据包PO
    """

    # 图片列表
    Pictures: List[Picture]
    # 列表长度
    ListLength: int
    # 书架区域字典
    ShelfLocAreaDict: Dict[str, List[int]]
    # 书架图片字典
    ShelfLocPicDict: Dict[str, np.ndarray]
    # 矩阵字典
    MatrixDict: Dict[str, List[int]]
