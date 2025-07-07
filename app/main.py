# -*- coding: utf-8 -*-
import base64
import os
import re
import time
import logging

import cv2
import numpy as np
import requests
import yaml
from PIL import Image
from fastapi import FastAPI
from tabulate import tabulate

from app import global_var
# from app import model_init
from app import oss_init
from app import redis_init
from app import server_utils
from app.pojo.params_from_baseline import ParamsFromBaseline, ModelForTest
# from similarities import BertSimilarity
# from routers.inference import TextSimilarity_model
from app.routers import inference
# from app.tools import common
from app.server_utils import print_config
from app.model_init import models

logging.getLogger("uvicorn").setLevel(logging.INFO)
logging.getLogger("fastapi").setLevel(logging.INFO)

app = FastAPI()
app.include_router(inference.router)

if server_utils.idDocker():
    with open('./app/config.yaml', 'r', encoding='utf-8') as configFile:
        configDict = yaml.load(configFile, Loader=yaml.Loader)
else:
    with open('./app/config-dev.yaml', 'r', encoding='utf-8') as configFile:
        configDict = yaml.load(configFile, Loader=yaml.Loader)

# 先打印格式化的配置
print_config(configDict)

# 然后进行其他初始化
global_var.init(configDict['global_var'])
oss_init.init(configDict['oss'])
redis_init.init(configDict['redis'])

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/get_model_list")
def get_model_list():
    return list(models.models.keys())

@app.get("/test_faiss")
def test_faiss():
    model = models.get_model("Faiss")
    res = model({
        "text": "B80-49",
        "type": "callno"
    })
    return res

@app.post("/test_faiss")
def test_faiss_post(params: dict):
    model = models.get_model("Faiss")
    res = model(params)
    return res

@app.get("/test_ocr")
def test_ocr():
    model = models.get_model("OCR")
    # image = cv2.imread("/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic_res/croped_book_spine_0.png")
    image = cv2.imread("/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic_res/callno_image_2.png")
    res = model(image)
    return res

@app.get("/test_shelf_loc")
def test_shelf_loc():
    model = models.get_model("ShelfLocYolo")
    image = cv2.imread("/Users/songtao/Downloads/04-24-2025-10-50-43_files_list/011701001-01-01.jpg")
    res = model(image)
    return res

@app.get("/test_book_spine")
def test_book_spine():
    model = models.get_model("BookSpine")
    image = cv2.imread("/Users/songtao/Downloads/pictures3/pictures/n0601001-01-01.jpg")
    res = model(image)
    return_list = []
    for box in res:
        return_list.append(box.tolist())
    cv2.polylines(image, np.int32(return_list), True, (0, 255, 0), 3)
    cv2.imwrite("/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic_res/n1102004-06-01_book_spine.jpg", image)
    return return_list

@app.get("/test_xfeat")
def test_xfeat():
    model = models.get_model("Xfeat")
    image1 = cv2.imread('/Users/songtao/Downloads/pictures3/pictures/n0101001-04-01.jpg')
    image2 = cv2.imread('/Users/songtao/Downloads/pictures3/pictures/n0101001-04-02.jpg')
    res = model([image1, image2])
    return res

@app.get("/test_callnodet")
def test_callnodet():
    model = models.get_model("Callnodet")
    image = cv2.imread('/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic_res/croped_book_spine_0.png')
    image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    res = model(image)
    return res
