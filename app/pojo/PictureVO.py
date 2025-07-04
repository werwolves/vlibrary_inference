from pydantic import BaseModel


class PictureVO(BaseModel):
    data: str
    shelflayer: str
    layer: int
    layerorder: int
