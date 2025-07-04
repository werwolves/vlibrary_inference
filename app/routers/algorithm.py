import asyncio
import re
import time

import cv2
import numpy as np
import requests
import zxingcpp
from app import global_var
import os
from app import oss_init

def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)
        print(f"文件 {filename} 删除成功！")
    else:
        print(f"文件 {filename} 不存在。")


async def main_process(paramsFromRobot):
    shelfCode = paramsFromRobot.shelfCode
    layer = paramsFromRobot.layer
    uniqueId = paramsFromRobot.uniqueId
    start_time = time.time()
    taskList = []
    for pictureVO in paramsFromRobot.pictureVOs:
        cv_image_raw = oss_init.oss.get_picture_from_oss(pictureVO.url)
        cv_image_raw = cv2.rotate(cv_image_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
        # cv_image_raw = cv2.flip(cv_image_raw, -1)
        cut_height = global_var.globalVar.getCutHeight(layer)
        if cut_height != cv_image_raw.shape[0]:
            cv_image_raw[cut_height:2160, 0:3840] = (0, 0, 0)
        to_scan_qrcode = cv2.cvtColor(cv_image_raw, cv2.COLOR_BGR2GRAY)
        to_scan_qrcode = cv2.adaptiveThreshold(to_scan_qrcode, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                               99, 2)
        decoderesults = zxingcpp.read_barcodes(to_scan_qrcode,
                                               formats=zxingcpp.BarcodeFormat.QRCode,
                                               try_rotate=True,
                                               text_mode=zxingcpp.TextMode.Plain)
        if len(decoderesults) != 0:
            for DecodeResult in decoderesults:
                qrcode_x = DecodeResult.position.top_left.x
                print(qrcode_x)
                if qrcode_x < 0:
                    qrcode_x = 0
                if qrcode_x >= cv_image_raw.shape[0] / 2:
                    cv_image_raw[0:2160, qrcode_x:3840] = (0, 0, 0)
                else:
                    cv_image_raw[0:2160, 0:qrcode_x] = (0, 0, 0)
        cv_image = cv_image_raw
        cv2.imwrite(
            "./images/" + paramsFromRobot.shelfCode + "-0" +str(paramsFromRobot.layer) + "-0" + str(pictureVO.layerorder) + ".jpg",
            cv_image)
        taskList.append(asyncio.create_task(parallel_decode(cv_image), name=pictureVO.url))
    done, pending = await asyncio.wait(taskList, timeout=None)
    decode_result = []
    for done_task in done:
        decode_result.append(done_task.result())
    final_result = assemble_result(decode_result)

    end_time = time.time()
    total_time = end_time - start_time
    # print(final_result)
    # print(total_time)
    # decode_result = DecodeResultVO(bookUids=final_result, layer=layer, shelfCode=shelfCode)
    params = {
        "shelfCode": shelfCode,
        "layer": layer,
        "bookUids": final_result,
        "uniqueId": uniqueId
    }
    print(params)
    resp = requests.post("http://baseline:8080/robot/upload_robot_decode_result", json=params)
    print(resp.text)
    for item in paramsFromRobot.pictureVOs:
        # delete_file(item.url)
        pass

def assemble_result(decode_result_list):
    for_return_list = []
    for decode_result in decode_result_list:
        for item in decode_result:
            if item not in for_return_list:
                # 广州大学校验逻辑
                # if re.match('^H000[0-3][0-9]{2}$', item):
                if re.match('^A\d{7}$', item):
                    for_return_list.append(item)
    if len(for_return_list) > 0:
        return for_return_list
    else:
        return []


async def parallel_decode(image_to_decode):
    # await asyncio.sleep(10)
    image_to_decode = cv2.cvtColor(image_to_decode, cv2.COLOR_BGR2GRAY)
    resultList = []
    resultList_Text = []
    angle_range = global_var.globalVar.getAngleRange()
    for Angle in range(-angle_range, angle_range, 1):
        RotatedImage = rotate_image(image_to_decode, Angle)
        DecodeResults = zxingcpp.read_barcodes(RotatedImage,
                                               formats=zxingcpp.BarcodeFormat.Code128,
                                               try_rotate=True,
                                               text_mode=zxingcpp.TextMode.Plain)

        RotatedImage_Threshold = cv2.adaptiveThreshold(RotatedImage,
                                                       255,
                                                       cv2.ADAPTIVE_THRESH_MEAN_C,
                                                       cv2.THRESH_BINARY,
                                                       99,
                                                       2)
        DecodeResults.extend(zxingcpp.read_barcodes(RotatedImage_Threshold,
                                                    formats=zxingcpp.BarcodeFormat.Code128,
                                                    try_rotate=True,
                                                    text_mode=zxingcpp.TextMode.Plain))
        for DecodeResult in DecodeResults:
            BarcodeText = DecodeResult.text
            BarcodePosition_TopLeft = DecodeResult.position.top_left
            # BarcodePosition_TopRight = DecodeResult.position.top_right
            # BarcodePosition_BottomLeft = DecodeResult.position.bottom_left
            # BarcodePosition_BottomRight = DecodeResult.position.bottom_right
            if BarcodeText not in resultList_Text:
                resultList_Text.append(BarcodeText)
                origin_dot_x, origin_dot_y = find_origin_dot(BarcodePosition_TopLeft, Angle)
                resultList.append([
                    BarcodeText,
                    origin_dot_x,
                    origin_dot_y
                ])
    ImageDecodeResult = sort_result_by_point_x(resultList)
    return ImageDecodeResult


def rotate_image(image, angle):
    params = global_var.globalVar.getParameters(angle)

    return cv2.warpAffine(image,
                          params["RotateMatrix"],
                          (params["New_Width"], params["New_Height"]),
                          borderValue=(0, 0, 0))


def find_origin_dot(point, angle):
    params = global_var.globalVar.getParameters(angle)
    origin_dot = np.dot(params["InvertRotateMatrix"],
                        np.array([[point.x], [point.y], [1]]))
    origin_dot_x = int(origin_dot[0])
    origin_dot_y = int(origin_dot[1])
    return origin_dot_x, origin_dot_y


def sort_result_by_point_x(ResultList):
    # 坐标X轴集合
    XList = []
    # 创建排序结果存储位置
    SortedList = []
    # 将所有X轴坐标取出
    for Result in ResultList:
        XList.append(Result[1])
    # 对X轴坐标进行从小到大排序
    XList.sort()
    # 通过X轴坐标反向查找对应条码号
    for i in range(0, len(XList)):
        for j in range(0, len(XList)):
            if XList[i] == ResultList[j][1]:
                SortedList.append(ResultList[j][0])
    return SortedList
