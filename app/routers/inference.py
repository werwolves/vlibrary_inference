import asyncio
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List

import zxingcpp

from app import global_var
import cv2
from fastapi import APIRouter, Form, UploadFile, BackgroundTasks
from app.pojo.params_from_robot import ParamsFromRobot, ParamsFromVideostream
from app.server_utils import base64_to_image
from app.model_init import models
from app import oss_init
from app import redis_init
from .algorithm import parallel_decode, assemble_result, main_process
from app.worker.celery_app import celery_app
from app.worker.algorithm_ocr import interface_ocr

router = APIRouter(
    prefix="/inference",
    tags=["inference"],
    responses={404: {"description": "Not found"}},
)
logger = logging.getLogger("uvicorn")
task_shelfCodes = ["wz0101001", "wz0101002"]

threadPoolExecutor = ThreadPoolExecutor(max_workers=10)
loop = asyncio.get_event_loop()
@router.post("/test")
def test_router():
    return {"message": "test success"}


@router.post("/layer_infer")
async def layer_infer(paramsFromRobot: ParamsFromRobot):
    start_time = time.time()
    taskList = []
    for pictureVO in paramsFromRobot.pictureVOs:
        cv_image = oss_init.oss.get_picture_from_oss(pictureVO.url)
        taskList.append(asyncio.create_task(parallel_decode(cv_image), name=pictureVO.url))

    done, pending = await asyncio.wait(taskList, timeout=None)
    decode_result = []
    for done_task in done:
        decode_result.append(done_task.result())
    end_time = time.time()
    total_time = end_time - start_time
    return {
        "code": 200,
        "message": "success",
        "params": paramsFromRobot,
        "result": decode_result,
        "cost_time": total_time
    }

@router.post("/infer_from_file")
async def infer_from_file(paramsFromRobot: ParamsFromRobot, background_tasks: BackgroundTasks):
    # res = asyncio.create_task(main_process(paramsFromRobot))
    # loop.run_in_executor(threadPoolExecutor, main_process, paramsFromRobot)
    # background_tasks.add_task(main_process, paramsFromRobot)
    task_name = "app.worker.celery_worker.main_process"
    task = celery_app.send_task(task_name, args=[paramsFromRobot])
    logger.info(task)
    return {
        "code": 200,
        "message": "successq",
        "params": paramsFromRobot,
        # "result": final_result,
        # "cost_time": total_time
    }

@router.post("/infer_from_img_cuts")
async def infer_from_img_cuts(paramsFromRobotvs: ParamsFromVideostream, background_tasks: BackgroundTasks):
    # res = asyncio.create_task(main_process(paramsFromRobot))
    # loop.run_in_executor(threadPoolExecutor, main_process, paramsFromRobot)
    # background_tasks.add_task(main_process, paramsFromRobot)
    task_name = "app.worker.celery_worker.main_process_ocr_vstream"
    task = celery_app.send_task(task_name, args=[paramsFromRobotvs])
    logger.info(task)
    return {
        "code": 200,
        "message": "successq",
        "params": paramsFromRobotvs,
        # "result": final_result,
        # "cost_time": total_time
    }









@router.post("/infer_from_file_ocr")
async def infer_from_file_ocr(paramsFromRobot: ParamsFromRobot):
    start_time = time.time()    
    task_name = "app.worker.celery_worker.main_process_ocr"
    task = celery_app.send_task(task_name, args=[paramsFromRobot])
    logger.info(task)
    end_time = time.time()
    total_time = end_time - start_time
    return {
        "code": 200,
        "message": "successq",
        "params": paramsFromRobot,
        # "result": final_result,
        # "cost_time": total_time
    }

@router.post("/ocr_test")
async def ocr_test(paramsFromRobot: ParamsFromRobot):
    # 遍历test_pic文件夹读取test_pic下的三张图片
    # image_list = []
    # for file in os.listdir("/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic"):
    #     if file.endswith(".jpg"):
    #         print(file)
    #         cv_image = cv2.imread("/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic/" + file)
    #         image_list.append(cv_image)
    # return main_process_ocr(image_list)
    logger.info(f"Decoding shelf code: {paramsFromRobot.shelfCode}, layer: {paramsFromRobot.layer}")
    resultlist = interface_ocr(paramsFromRobot, isMock=True)
    params = {
        "shelfcode": paramsFromRobot.shelfCode,
        "layer": paramsFromRobot.layer,
        "result": resultlist
    }
    return params

@router.post("/get_model_list")
async def get_model_list():
    return list(models.models.keys())