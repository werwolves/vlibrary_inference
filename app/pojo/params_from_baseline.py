from pydantic import BaseModel, validator


class PictureVO(BaseModel):
    data: str
    shelflayer: str
    layer: int
    layerorder: int


class ParamsFromBaseline(BaseModel):
    taskid: str
    group: str
    pictures: list[PictureVO]
    layer: int
    shelfCode: str
    recogtype: str


class ModelForTest(BaseModel):
    picture: str


