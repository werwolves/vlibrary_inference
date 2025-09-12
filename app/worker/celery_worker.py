import os
import re
import time

import cv2
import numpy as np
import requests
import zxingcpp
from celery import current_task

from app import global_var, oss_init
from app.worker.algorithm_ocr import interface_ocr,interface_ocr_vs

# from .celery_app import celery_app
from app.worker.celery_app import celery_app
from app.server_utils import tint_line_side, QR_reser, SplitLayer


is_ceiling_camera_collectdata = global_var.globalVar.get_use_ceiling_camera()
if is_ceiling_camera_collectdata:
    model_path = global_var.globalVar.get_ceiling_camera_model_path()
    SplitLayer_ = SplitLayer(model_path=model_path)




@celery_app.task(acks_late=True)
def main_process_ocr(paramsFromRobot):
    interface_ocr(paramsFromRobot)

# 视频流相关的方案
@celery_app.task(acks_late=True)
def main_process_ocr_vstream(paramsFromRobotvs):
    interface_ocr_vs(paramsFromRobotvs)



# 条码识别
@celery_app.task(acks_late=True)
def main_process(paramsFromRobot):
    shelfCode = paramsFromRobot.shelfCode
    layer = paramsFromRobot.layer
    uniqueId = paramsFromRobot.uniqueId
    global is_ceiling_camera_collectdata
    start_time = time.time()
    taskList = []
    decode_result = []
    for index, pictureVO in enumerate(paramsFromRobot.pictureVOs):
        cv_image_raw = oss_init.oss.get_picture_from_oss(pictureVO.url)
        cut_height = global_var.globalVar.getCutHeight(layer)
        img_width, img_height = global_var.globalVar.get_img_size()
        # -------------------新增天花板摄像头方案------------------------
        

        # if is_ceiling_camera_collectdata:
        img_name = os.path.basename(pictureVO.url)
        shelfcode_only, layer_no, _ = img_name.split("-")
        shelf_layer_code = shelfcode_only +"-" + layer_no
        # -------------------------------------------------------------
        if cut_height != cv_image_raw.shape[0]:
            cv_image_raw[cut_height:img_height, 0:img_width] = (0, 0, 0)
            # cv_image_raw[cut_height:2160, 0:3840] = (0, 0, 0)  #  这是基于机器人拍照的图像大小为3840*2160
            # cv_image_raw[cut_height:1440, 0:2560] = (0, 0, 0) # 这是基于天花板 摄像头 拍照的图像大小为2560*1440

        # ------------- 天花板摄像头方案的代码 --------------- begin
        if is_ceiling_camera_collectdata:
            results = QR_reser.comprehensive_rec(cv_image_raw)   
            cv_image_raw = QR_reser.mask_useless_zone(results,shelf_layer_code,cv_image_raw,layer_no, SplitLayer_,yolo_draw_line=False,fill_color=(0,0,0),alpha=1)        
        # -------------- 机器人拍照的代码 ------------------  begin
        else:
            # 识别/定位 二维码
            to_scan_qrcode = cv2.cvtColor(cv_image_raw, cv2.COLOR_BGR2GRAY)
            to_scan_qrcode = cv2.adaptiveThreshold(
                to_scan_qrcode,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                99,
                2,
            )
            decoderesults = zxingcpp.read_barcodes(
                to_scan_qrcode,
                formats=zxingcpp.BarcodeFormat.QRCode,
                try_rotate=True,
                text_mode=zxingcpp.TextMode.Plain,
            )
            if len(decoderesults) != 0:
                print(f"发现二维码。。。。")
                for DecodeResult in decoderesults:
                    qrcode_x = DecodeResult.position.top_left.x
                    print(qrcode_x)
                    if qrcode_x < 0:
                        qrcode_x = 0
                    if qrcode_x >= cv_image_raw.shape[0] / 2:
                        print(f"发现二维码。。。。1")
                        # cv_image_raw[0:1440, qrcode_x:2560] = (0, 0, 0)
                        cv_image_raw[0:2160, qrcode_x:3840] = (0, 0, 0)
                    else:
                        print(f"发现二维码。。。。2")
                        cv_image_raw[0:2160, 0:qrcode_x] = (0, 0, 0) 
            
            
            
            
        # ------------- 天花板摄像头方案的代码 --------------- end
        cv_image = cv_image_raw
        decode_result.append(parallel_decode(cv_image,shelf_layer_code))
        current_task.update_state(state="PROGRESS", meta={"current": (index + 1)})
    final_result = assemble_result(decode_result)

    end_time = time.time()
    total_time = end_time - start_time
    # print(final_result)
    # print(total_time)
    # decode_result = DecodeResultVO(bookUids=final_result, layer=layer, shelfCode=shelfCode)
    if is_ceiling_camera_collectdata:
        params = {
            "shelfCode": shelfCode,
            "layer": layer,
            "bookUids": final_result,
            "uniqueId": uniqueId,
            "group": "pd"  # 因为在某些版本上，我并不能收到baseline传过来的该参数，只能暂时写死
        }
    else:
        params = {
            "shelfCode": shelfCode,
            "layer": layer,
            "bookUids": final_result,
            "uniqueId": uniqueId,
        }

    print(params)
    resp = requests.post(
        f"{global_var.globalVar.get_baseline_url()}{global_var.globalVar.get_upload_result_url()}",
        json=params,
    )
    print(resp.text)
    # for item in paramsFromRobot.pictureVOs:
    #     # delete_file(item.url)
    #     pass


def assemble_result(decode_result_list):
    for_return_list = []
    for decode_result in decode_result_list:
        for item in decode_result:
            if item not in for_return_list:
                # 广州大学校验逻辑
                # if re.match('^H000[0-3][0-9]{2}$', item):
                # if re.match("^A\d{7}$", item): # 广州大学的条码规则,其他地方暂时屏蔽
                    for_return_list.append(item)
    if len(for_return_list) > 0:
        return for_return_list
    else:
        return []


def parallel_decode(image_to_decode,shelf_layer_code):
    # await asyncio.sleep(10)
    image_to_decode = cv2.cvtColor(image_to_decode, cv2.COLOR_BGR2GRAY)
    resultList = []
    resultList_Text = []
    angle_range = global_var.globalVar.getAngleRange()
    for Angle in range(-angle_range, angle_range, 1):
        RotatedImage = rotate_image(image_to_decode, Angle)
        DecodeResults = zxingcpp.read_barcodes(
            RotatedImage,
            formats=zxingcpp.BarcodeFormat.Code128,
            try_rotate=True,
            text_mode=zxingcpp.TextMode.Plain,
        )

        RotatedImage_Threshold = cv2.adaptiveThreshold(
            RotatedImage, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 99, 2
        )
        DecodeResults.extend(
            zxingcpp.read_barcodes(
                RotatedImage_Threshold,
                formats=zxingcpp.BarcodeFormat.Code128,
                try_rotate=True,
                text_mode=zxingcpp.TextMode.Plain,
            )
        )
        for DecodeResult in DecodeResults:
            BarcodeText = DecodeResult.text
            BarcodePosition_TopLeft = DecodeResult.position.top_left
            # BarcodePosition_TopRight = DecodeResult.position.top_right
            # BarcodePosition_BottomLeft = DecodeResult.position.bottom_left
            # BarcodePosition_BottomRight = DecodeResult.position.bottom_right
            if BarcodeText not in resultList_Text:
                resultList_Text.append(BarcodeText)
                origin_dot_x, origin_dot_y = find_origin_dot(
                    BarcodePosition_TopLeft, Angle
                )
                resultList.append([BarcodeText, origin_dot_x, origin_dot_y])
    # ImageDecodeResult = sort_result_by_point_x(resultList)
    ImageDecodeResult = sort_result_by_point_x_pro(resultList,shelf_layer_code)
    return ImageDecodeResult


def rotate_image(image, angle):
    params = global_var.globalVar.getParameters(angle)

    return cv2.warpAffine(
        image,
        params["RotateMatrix"],
        (params["New_Width"], params["New_Height"]),
        borderValue=(0, 0, 0),
    )


def find_origin_dot(point, angle):
    params = global_var.globalVar.getParameters(angle)
    origin_dot = np.dot(
        params["InvertRotateMatrix"], np.array([[point.x], [point.y], [1]])
    )
    origin_dot_x = int(origin_dot[0])
    origin_dot_y = int(origin_dot[1])
    return origin_dot_x, origin_dot_y

def sort_result_by_point_x_pro(ResultList, shelf_layer_code): # ResultList:['条码内容'，'条码的x坐标'， '条码的y坐标']
    """
    ResultList: [ ['条码内容','条码的x坐标', '条码的y坐标'], ['条码内容','条码的x坐标','条码的y坐标'], ... ]
    shelf_layer_code: 'wz0902001-04'
    """
    print(f"before-ResultList:{ResultList}")
    ######### 增加根据 架层右侧柱子上的条形码， 将该层架的分割条形码右侧的  书脊条形码过滤掉
    shelfbound_x_l = [ barcode[1] for barcode in ResultList if barcode[0] == shelf_layer_code]
    print(f"right-shelfbound_x_l:{shelfbound_x_l}")
    if len(shelfbound_x_l)>0 :
        shelfbound_x = shelfbound_x_l[0]
        ResultList = [barcode for barcode in ResultList if int(barcode[1])<int(shelfbound_x)]
    ######### 将左侧架层的分割条形码的 左侧 的书脊条形码过滤掉
    shelf_code, layer_code = shelf_layer_code.split('-')   
    new_tail = f"{int(shelf_code[-3:]) - 1:03d}"
    shelf_code = shelf_code[:-3] + new_tail
    left_shelf_layer_code = shelf_code + "-" + layer_code
    
    
    
    shelfbound_x_l = [ barcode[1] for barcode in ResultList if barcode[0] == left_shelf_layer_code]
    # print(f"left_shelf_layer_code:{left_shelf_layer_code}")
    print(f"left-shelfbound_x_l:{shelfbound_x_l}")
    if len(shelfbound_x_l)>0 :
        shelfbound_x = shelfbound_x_l[0]
        ResultList = [barcode for barcode in ResultList if int(barcode[1])> int(shelfbound_x)]
    print(f"after-ResultList:{ResultList}")
    
    
    
    
    
    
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


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)
        print(f"文件 {filename} 删除成功！")
    else:
        print(f"文件 {filename} 不存在。")
