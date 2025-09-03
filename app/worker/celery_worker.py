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
from app.server_utils import tint_line_side, QR_reser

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
    start_time = time.time()
    taskList = []
    decode_result = []
    for index, pictureVO in enumerate(paramsFromRobot.pictureVOs):
        cv_image_raw = oss_init.oss.get_picture_from_oss(pictureVO.url)
        # cv_image_raw = cv2.rotate(cv_image_raw, cv2.ROTATE_90_COUNTERCLOCKWISE) # 适应机器人拍照为正向图像，无需再做旋转 2025-7-16
        # cv_image_raw = cv2.rotate(cv_image_raw, cv2.ROTATE_90_CLOCKWISE)
        # cv_image_raw = cv2.flip(cv_image_raw, -1)
        cut_height = global_var.globalVar.getCutHeight(layer)
        img_width, img_height = global_var.globalVar.get_img_size()
        
        
        
        if cut_height != cv_image_raw.shape[0]:
            cv_image_raw[cut_height:img_height, 0:img_width] = (0, 0, 0)
            # cv_image_raw[cut_height:2160, 0:3840] = (0, 0, 0)  #  这是基于机器人拍照的图像大小为3840*2160
            # cv_image_raw[cut_height:1440, 0:2560] = (0, 0, 0) # 这是基于天花板 摄像头 拍照的图像大小为2560*1440
        # ------------- 原代码 ------------
        # to_scan_qrcode = cv2.cvtColor(cv_image_raw, cv2.COLOR_BGR2GRAY)
        # to_scan_qrcode = cv2.adaptiveThreshold(
        #     to_scan_qrcode,
        #     255,
        #     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        #     cv2.THRESH_BINARY,
        #     99,
        #     2,
        # )
        # decoderesults = zxingcpp.read_barcodes(
        #     to_scan_qrcode,
        #     formats=zxingcpp.BarcodeFormat.QRCode,
        #     try_rotate=True,
        #     text_mode=zxingcpp.TextMode.Plain,
        # )
        
        # if len(decoderesults) != 0:
        #     for DecodeResult in decoderesults:
        #         qrcode_x = DecodeResult.position.top_left.x
        #         print(qrcode_x)
        #         if qrcode_x < 0:
        #             qrcode_x = 0
        #         if qrcode_x >= cv_image_raw.shape[0] / 2:
        #             cv_image_raw[0:img_height, qrcode_x:img_width] = (0, 0, 0)
        #         else:
        #             cv_image_raw[0:img_height, 0:qrcode_x] = (0, 0, 0)
        # ------------- 天花板摄像头方案的代码 --------------- begin
        
        # QR_reser = QR_RESER()
        results = QR_reser.comprehensive_rec(cv_image_raw)
        if len(results) != 0:
            # 利用二维码，将无效区域涂色 的相关设置
            fill_color = (255,255,255) # 颜色
            alpha = 1 # 0.35  # 透明程度 1：完全不透明， 0：完全透明
            for result in results:
                top_left,top_right,bottom_right, bottom_left = result["pos"]
                
                text = result["text"]         
                qr_height = int(np.linalg.norm(np.array(list(top_left)) - np.array(list(bottom_left))))
                
                # cv2.line(cv_image_raw, tuple(map(int,bottom_left)), tuple(map(int,bottom_right)), (255, 0, 255), 3)
                # cv2.line(cv_image_raw, tuple(map(int,top_right)), tuple(map(int,bottom_right)), (255, 255, 0), 3)           
                # center_x = int((top_left[0] + bottom_right[0]) / 2)
                # center_y = int((top_left[1] + bottom_right[1]) / 2)
                
                
                # print("=="*10)
                qrcode_left_x = top_left[0]
                # print(f"qrcode_left_x:{qrcode_left_x}")
                # print(f"qr_text:{text}")
                

                QR_shelfcode, QR_layer= text.split("-")

                # ---------------- 图像名称信息 ---------------
                # 书架号, 层号
                shelfcode_raw, layer_raw = shelfCode, layer# shelfCode.split("-")
                layer_raw = "%02d" % int(layer_raw)
                if qrcode_left_x < 0:
                    qrcode_left_x = 0
                # step1 ===> 同架 且 同层  
                shelf_layer_code = shelfcode_raw + "-" + layer_raw
                if shelf_layer_code == text:  # 架 + 层 全部对应上
                    # print("-="*10)
                    print(f"find shelf_layer_code:{shelf_layer_code} in qrcode text:{text}")

                    if qrcode_left_x >= cv_image_raw.shape[1] / 2:
                        # 将 二维码下边沿处（在加上二维码的高度处）， 涂上颜色
                        cv_image_raw = tint_line_side(cv_image_raw, (bottom_left[0],bottom_left[1]+qr_height), (bottom_right[0],bottom_right[1]+qr_height), color_bgr=fill_color, alpha=alpha)
                        cv_image_raw = tint_line_side(cv_image_raw, top_right, bottom_right, color_bgr=fill_color, alpha=alpha,side="right")
                # step2 ===> 同架 但 不同层        
                elif  shelfcode_raw == QR_shelfcode: # 只有架对应上,的上层或下层             
                    cv_image_raw = tint_line_side(cv_image_raw, top_right, bottom_right, color_bgr=fill_color, alpha=alpha,side="right")
                    if int(QR_layer)+1 ==  int(layer_raw):
                        "扫到了同架-->上一层的二维码"
                        cv_image_raw = tint_line_side(cv_image_raw, bottom_left, bottom_right, color_bgr=fill_color, alpha=alpha,side="above")
                        
                    elif int(QR_layer) ==  int(layer_raw)+1:
                        "扫到了同架-->下一层的二维码"
                        cv_image_raw = tint_line_side(cv_image_raw, top_left, top_right, color_bgr=fill_color, alpha=alpha,side="below")
                # step3 ===> 不同架
                elif  int(shelfcode_raw[-3:])  == int(QR_shelfcode[-3:]) + 1: # 如果二维码为右架
                    if QR_layer == layer_raw: # 右架 同层
                        cv_image_raw = tint_line_side(cv_image_raw, top_left, bottom_left, color_bgr=fill_color, alpha=alpha, side="left")
                        cv_image_raw = tint_line_side(cv_image_raw, (bottom_left[0],bottom_left[1]+qr_height), (bottom_right[0],bottom_right[1]+qr_height), color_bgr=fill_color, alpha=alpha)
                    else:
                        cv_image_raw = tint_line_side(cv_image_raw, top_left, bottom_left, color_bgr=fill_color, alpha=alpha,side="left")


        
        # ------------- 天花板摄像头方案的代码 --------------- end
        cv_image = cv_image_raw
        decode_result.append(parallel_decode(cv_image))
        current_task.update_state(state="PROGRESS", meta={"current": (index + 1)})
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


def parallel_decode(image_to_decode):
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
    ImageDecodeResult = sort_result_by_point_x(resultList)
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
