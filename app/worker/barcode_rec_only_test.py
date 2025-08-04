import cv2,time,os,sys
import numpy as np  
import zxingcpp
import requests
import pathlib
####################
__dir__ = pathlib.Path(os.path.abspath(__file__))
sys.path.append(str(__dir__))
sys.path.append(str(__dir__.parent.parent.parent))

# print(f"sys.path:{sys.path}")
####################


from app import global_var
from celery_worker import parallel_decode



def fill_below_line(img, pt1, pt2, color=(0, 255, 0), inplace=False):
    """
    将 img 中直线 pt1->pt2 的下方区域全部涂成 color。
    :param img:      ndarray, shape (H, W, 3) 或 (H, W), dtype uint8
    :param pt1:      (x1, y1) 线段起点
    :param pt2:      (x2, y2) 线段终点
    :param color:    (B, G, R) 或 (Gray,) 目标颜色
    :param inplace:  是否原地修改；False 返回新图
    :return:         处理后的图像
    """
    if not inplace:
        img = img.copy()

    # 1. 统一为三通道
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]

    # 2. 计算直线一般式 Ax+By+C=0
    (x1, y1), (x2, y2) = pt1, pt2
    A = y2 - y1
    B = x1 - x2
    C = x2 * y1 - x1 * y2

    # 3. 构建网格坐标
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    # 符号函数：sign = A*x + B*y + C
    sign = A * xs + B * ys + C

    # 4. 判定“下方”
    # 如果直线从左到右，下方是 sign < 0
    # 为了确保方向一致性，我们让 (x2-x1) 为正时，下方为 sign < 0
    if x2 > x1:
        mask = sign < 0
    else:
        mask = sign > 0

    # 5. 涂色
    img[mask] = color
    return img


import cv2
import numpy as np

def tint_below_line(img, pt1, pt2, color_bgr, alpha=0.4):
    """
    在线段 pt1->pt2 的下方区域，叠加上半透明颜色 color_bgr，
    不破坏原图像素内容。
    :param img:      ndarray (H, W, 3) uint8
    :param pt1:      (x1, y1)
    :param pt2:      (x2, y2)
    :param color_bgr: (B, G, R) 0-255
    :param alpha:    0~1 透明度，越小越透明
    :return:         与原图同尺寸的新图
    """
    img = img.astype(np.float32)  # 方便计算
    h, w = img.shape[:2]

    # 1. 直线一般式
    (x1, y1), (x2, y2) = pt1, pt2
    A = y2 - y1
    B = x1 - x2
    C = x2 * y1 - x1 * y2

    # 2. 网格坐标
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    sign = A * xs + B * ys + C
    mask = sign < 0 if x2 > x1 else sign > 0  # 下方区域

    # 3. 创建纯色图层
    overlay = np.full_like(img, color_bgr, dtype=np.float32)

    # 4. alpha 混合
    blended = img.copy()
    blended[mask] = alpha * overlay[mask] + (1 - alpha) * img[mask]

    return blended.astype(np.uint8)

import cv2
import numpy as np

def tint_line_side(img, pt1, pt2, color_bgr, alpha=0.4, side='below'):
    """
    在线段 pt1->pt2 的指定侧区域叠加半透明颜色，不破坏原图内容。
    :param img:      ndarray (H, W, 3) uint8
    :param pt1:      (x1, y1)
    :param pt2:      (x2, y2)
    :param color_bgr:(B, G, R) 0-255
    :param alpha:    0~1 透明度
    :param side:     'left' | 'right' | 'above' | 'below'
    :return:         与原图同尺寸的新图
    """
    assert side in {'left', 'right', 'above', 'below'}, "side must be one of ['left','right','above','below']"

    img = img.astype(np.float32)
    h, w = img.shape[:2]
    (x1, y1), (x2, y2) = pt1, pt2

    # 网格坐标
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))

    if side in {'left', 'right'}:
        # 法向量 (dx, dy) = (y2-y1, -(x2-x1))，点积判断左右
        dx = y2 - y1
        dy = -(x2 - x1)
        sign = dx * (xs - x1) + dy * (ys - y1)
        mask = sign > 0 if side == 'right' else sign < 0

    else:  # 'above' or 'below'
        # 直线一般式 Ax+By+C=0
        A = y2 - y1
        B = x1 - x2
        C = x2 * y1 - x1 * y2
        sign = A * xs + B * ys + C
        # 线段方向：x2>x1 时下方为 sign<0；统一判断
        if x2 != x1:
            mask = sign < 0 if side == 'below' else sign > 0
        else:  # 垂直线，用 y 判断
            mask = ys > max(y1, y2) if side == 'below' else ys < min(y1, y2)

    # 叠加颜色
    overlay = np.full_like(img, color_bgr, dtype=np.float32)
    blended = img.copy()
    blended[mask] = alpha * overlay[mask] + (1 - alpha) * img[mask]

    return blended.astype(np.uint8)



# def main_process(paramsFromRobot):
def main_process():
    # shelfCode = paramsFromRobot.shelfCode
    # layer = paramsFromRobot.layer
    # uniqueId = paramsFromRobot.uniqueId
    layer = 1
    
    start_time = time.time()
    taskList = []
    decode_result = []
    test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250801"
    # test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\test"
    
    result_dir = r'result/'
    if os.path.exists(result_dir):
        import shutil
        shutil.rmtree(result_dir)
    os.makedirs(result_dir)
    
    for i in os.listdir(test_img_dir):
        
        print(f"-----------------------------------------------------------i:{i}")
        
        im_no = i.split("-")[-1].replace(".jpg.jpg", "")
        # if im_no != "15":
        #     continue
        shelfcode = i.split("-")[0] +"-" + i.split("-")[1] 
        print(f"----------------shelfcode:{shelfcode}")
        
    # for index, pictureVO in enumerate(paramsFromRobot.pictureVOs):
        # cv_image_raw = oss_init.oss.get_picture_from_oss(pictureVO.url)
        # cv_image_raw = cv2.rotate(cv_image_raw, cv2.ROTATE_90_COUNTERCLOCKWISE) # 适应机器人拍照为正向图像，无需再做旋转 2025-7-16
        # cv_image_raw = cv2.rotate(cv_image_raw, cv2.ROTATE_90_CLOCKWISE)
        # cv_image_raw = cv2.flip(cv_image_raw, -1)
        img_path = os.path.join(test_img_dir, i)
        cv_image_raw = cv2.imread(img_path)
        
        
        cut_height = global_var.globalVar.getCutHeight(layer)
        
        img_width, img_height = global_var.globalVar.get_img_size()
        
        # img_width = global_var.GlobalVar.img_width # 机器人/天花板摄像头拍照的图像的 宽度 
        # img_height = global_var.GlobalVar.img_height # 机器人/天花板摄像头拍照的图像的 高度
        
        
        if cut_height != cv_image_raw.shape[0]:
            cv_image_raw[cut_height:img_height, 0:img_width] = (0, 0, 0)
            # cv_image_raw[cut_height:2160, 0:3840] = (0, 0, 0)  #  这是基于机器人拍照的图像大小为3840*2160
            # cv_image_raw[cut_height:1440, 0:2560] = (0, 0, 0) # 这是基于天花板 摄像头 拍照的图像大小为2560*1440
        to_scan_qrcode = cv2.cvtColor(cv_image_raw, cv2.COLOR_BGR2GRAY)
        # to_scan_qrcode_ = to_scan_qrcode.copy()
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
            # try_invert=True,
            text_mode=zxingcpp.TextMode.Plain,
        )
        
        
        
        
        print(f"-=========================decoderesults:{decoderesults}")
        if len(decoderesults) != 0:
            for DecodeResult in decoderesults:
                # qrcode_left_x = DecodeResult.position.top_left.x
                # qrcode_left_y = DecodeResult.position.top_left.y
                
                # qrcode_right_x = DecodeResult.position.bottom_right.x
                # qrcode_right_y = DecodeResult.position.bottom_right.y
                
                
                top_left = DecodeResult.position.top_left.x, DecodeResult.position.top_left.y
                top_right = DecodeResult.position.top_right.x, DecodeResult.position.top_right.y 
                
                bottom_left = DecodeResult.position.bottom_left.x, DecodeResult.position.bottom_left.y
                bottom_right = DecodeResult.position.bottom_right.x, DecodeResult.position.bottom_right.y
                
                
                qr_height = int(np.linalg.norm(np.array(list(top_left)) - np.array(list(bottom_left))))
                
                
                
                cv2.line(cv_image_raw, bottom_left, bottom_right, (255, 0, 255), 3)
                # cv2.line(cv_image_raw, (bottom_left[0],min(bottom_left[1]+qr_height, img_height)), (bottom_right[0],min(bottom_right[1]+qr_height, img_height)), (255, 0, 255), 3)
                
                
                # cv_image_raw = tint_line_side(cv_image_raw, (bottom_left[0],bottom_left[1]+qr_height), (bottom_right[0],bottom_right[1]+qr_height), color_bgr=(0, 0, 255), alpha=0.35)
                # cv_image_raw = tint_line_side(cv_image_raw, top_right, bottom_right, color_bgr=(0, 0, 255), alpha=0.35,side="right")
                
                cv2.line(cv_image_raw, top_right, bottom_right, (255, 255, 0), 3)
                
                center_x = int((top_left[0] + bottom_right[0]) / 2)
                center_y = int((top_left[1] + bottom_right[1]) / 2)
                
                
                print("=="*10)
                qrcode_left_x = top_left[0]
                print(f"qrcode_x:{qrcode_left_x}")
                print(f"qr_text:{DecodeResult.text}")
                
                # --------------- 二维码文本信息 ---------------
                QR_code = DecodeResult.text
                QR_shelfcode, QR_layer= QR_code.split("-")
                
                
                # ---------------- 图像信息 ---------------
                # 书架号, 层号
                shelfcode_raw, layer_raw = shelfcode.split("-")
        
                if qrcode_left_x < 0:
                    qrcode_left_x = 0
                    
                if shelfcode == DecodeResult.text:  # 架 + 层 全部对应上
                    print("-="*10)
                    print(f"find shelfcode:{shelfcode} in qrcode text:{DecodeResult.text}")
                
 
                    if qrcode_left_x >= cv_image_raw.shape[1] / 2:
                        # print("hahahah===================")
                        
                        cv_image_raw = tint_line_side(cv_image_raw, (bottom_left[0],bottom_left[1]+qr_height), (bottom_right[0],bottom_right[1]+qr_height), color_bgr=(0, 0, 255), alpha=0.35)
                        cv_image_raw = tint_line_side(cv_image_raw, top_right, bottom_right, color_bgr=(0, 0, 255), alpha=0.35,side="right")
                        
                        # cv_image_raw[0:img_height, center_x:img_width] = (0, 0, 0)
                        # cv_image_raw[center_y:img_height, 0:img_width] = (0, 0, 0)
                        cv2.rectangle(cv_image_raw, (center_x, 0), (img_width, img_height), (255, 0, 0), 2)
                        cv2.line(cv_image_raw, (center_x, 0), (img_width, img_height), (255, 0, 0), 2)
                        cv2.line(cv_image_raw, (center_x, img_height), (img_width, 0), (255, 0, 0), 2)
                        
                        cv2.rectangle(cv_image_raw, (0, center_y), (img_width, img_height), (255, 0, 0), 2)
                        cv2.line(cv_image_raw, (0, center_y), (img_width, img_height), (255, 0, 0), 2)
                        cv2.line(cv_image_raw, (0, img_height), (img_width, center_y), (255, 0, 0), 2)
                        
                elif  shelfcode_raw == QR_shelfcode: # 只有架对应上
                    # cv_image_raw[0:img_height, center_x:img_width] = (0, 0, 0)
                    cv_image_raw = tint_line_side(cv_image_raw, top_right, bottom_right, color_bgr=(0, 0, 255), alpha=0.35,side="right")
                    cv2.rectangle(cv_image_raw, (center_x, 0), (img_width, img_height), (0, 255, 0), 2)
                    cv2.line(cv_image_raw, (center_x, 0), (img_width, img_height), (255, 0, 0), 2)
                    cv2.line(cv_image_raw, (center_x, img_height), (img_width, 0), (255, 0, 0), 2)
                        
                elif  int(shelfcode_raw[-3:])  == int(QR_shelfcode[-3:]) + 1: # 如果二维码为右架
                    if QR_layer == layer_raw: # 右架 同层

                        cv_image_raw = tint_line_side(cv_image_raw, top_left, bottom_left, color_bgr=(0, 0, 255), alpha=0.35,side="left")
                        cv_image_raw = tint_line_side(cv_image_raw, (bottom_left[0],bottom_left[1]+qr_height), (bottom_right[0],bottom_right[1]+qr_height), color_bgr=(0, 0, 255), alpha=0.35)
                    else:
                        cv_image_raw = tint_line_side(cv_image_raw, top_left, bottom_left, color_bgr=(0, 0, 255), alpha=0.35,side="left")
                        
                        
                        
                        
                    # else:
                    #     cv_image_raw[0:img_height, 0:center_x] = (0, 0, 0)
                print(f"qrcode_left_x:{qrcode_left_x},relu:{cv_image_raw.shape[1] / 2}")
                # window_name = 'Image Window'  
                # cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # 使用NORMAL标志允许调整窗口大小  
                # cv2.resizeWindow(window_name, 2000, 1080)  # 设置窗口的初始宽度和高度 
                # cv2.imshow(window_name, cv_image_raw)
                # cv2.waitKey(0)
                # cv2.destroyAllWindows()
        save_img = os.path.join(result_dir, i)  
        cv2.imwrite(save_img, cv_image_raw)     

                
        cv_image = cv_image_raw
        # decode_result.append(parallel_decode(cv_image))  # 临时屏蔽
        print(f"decode_result:{decode_result}")
        
        
        
    #     current_task.update_state(state="PROGRESS", meta={"current": (index + 1)})
    # final_result = assemble_result(decode_result)

    # end_time = time.time()
    # total_time = end_time - start_time
    # # print(final_result)
    # # print(total_time)
    # # decode_result = DecodeResultVO(bookUids=final_result, layer=layer, shelfCode=shelfCode)
    # params = {
    #     "shelfCode": shelfCode,
    #     "layer": layer,
    #     "bookUids": final_result,
    #     "uniqueId": uniqueId,
    # }
    # print(params)
    # resp = requests.post(
    #     f"{global_var.globalVar.get_baseline_url()}{global_var.globalVar.get_upload_result_url()}",
    #     json=params,
    # )
    # print(resp.text)
if __name__ == "__main__":
    main_process()
