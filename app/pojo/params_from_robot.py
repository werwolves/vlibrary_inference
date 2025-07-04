from pydantic import BaseModel
from typing import List


class PictureVOFromRobot(BaseModel):
    layerorder: int
    url: str

class ParamsFromRobot(BaseModel):
    pictureVOs: list[PictureVOFromRobot]
    shelfCode: str
    layer: int
    uniqueId: str


class DecodeResultVO(BaseModel):
    shelfCode: str
    layer: int
    bookUids: List[str]

