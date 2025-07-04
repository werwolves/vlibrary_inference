from pydantic import BaseModel


class TestModel(BaseModel):
    image_path: str
