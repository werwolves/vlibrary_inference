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
from app.server_utils import tint_line_side

def main_process():
    layer = 1
    
    start_time = time.time()
    taskList = []
    decode_result = []
    # test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250801"
    test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\9"
    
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
        

        img_path = os.path.join(test_img_dir, i)
        cv_image_raw = cv2.imread(img_path)
        
        
        cut_height = global_var.globalVar.getCutHeight(layer)
        
        img_width, img_height = global_var.globalVar.get_img_size()
        
        
        
        if cut_height != cv_image_raw.shape[0]:
            cv_image_raw[cut_height:img_height, 0:img_width] = (0, 0, 0)
            # cv_image_raw[cut_height:2160, 0:3840] = (0, 0, 0)  #  这是基于机器人拍照的图像大小为3840*2160
            # cv_image_raw[cut_height:1440, 0:2560] = (0, 0, 0) # 这是基于天花板 摄像头 拍照的图像大小为2560*1440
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
            # try_invert=True,
            text_mode=zxingcpp.TextMode.Plain,
        )
        
        
        
        
        print(f"-=========================decoderesults:{decoderesults}")
        if len(decoderesults) != 0:
            # 利用二维码，将无效区域涂色 的相关设置
            # fill_color = (255,255,255) # 颜色
            # alpha = 1 # 0.35  # 透明程度
            fill_color = (0,0,255) # 颜色
            alpha = 0.35 # 0.35  # 透明程度
            for DecodeResult in decoderesults:
                top_left = DecodeResult.position.top_left.x, DecodeResult.position.top_left.y
                top_right = DecodeResult.position.top_right.x, DecodeResult.position.top_right.y 
                
                bottom_left = DecodeResult.position.bottom_left.x, DecodeResult.position.bottom_left.y
                bottom_right = DecodeResult.position.bottom_right.x, DecodeResult.position.bottom_right.y
                
                
                qr_height = int(np.linalg.norm(np.array(list(top_left)) - np.array(list(bottom_left))))
                
                cv2.line(cv_image_raw, bottom_left, bottom_right, (255, 0, 255), 3)
                cv2.line(cv_image_raw, top_right, bottom_right, (255, 255, 0), 3)
                
                center_x = int((top_left[0] + bottom_right[0]) / 2)
                center_y = int((top_left[1] + bottom_right[1]) / 2)
                
                
                print("=="*10)
                qrcode_left_x = top_left[0]
                print(f"qrcode_left_x:{qrcode_left_x}")
                print(f"qr_text:{DecodeResult.text}")
                
                # --------------- 二维码文本信息 ---------------
                QR_code = DecodeResult.text
                QR_shelfcode, QR_layer= QR_code.split("-")

                # ---------------- 图像名称信息 ---------------
                # 书架号, 层号
                shelfcode_raw, layer_raw = shelfcode.split("-")
        
                if qrcode_left_x < 0:
                    qrcode_left_x = 0
                    
                if shelfcode == DecodeResult.text:  # 架 + 层 全部对应上
                    print("-="*10)
                    print(f"find shelfcode:{shelfcode} in qrcode text:{DecodeResult.text}")

                    if qrcode_left_x >= cv_image_raw.shape[1] / 2:
                        # 将 二维码下边沿处（在加上二维码的高度处）， 涂上颜色
                        cv_image_raw = tint_line_side(cv_image_raw, (bottom_left[0],bottom_left[1]+qr_height), (bottom_right[0],bottom_right[1]+qr_height), color_bgr=fill_color, alpha=alpha)
                        cv_image_raw = tint_line_side(cv_image_raw, top_right, bottom_right, color_bgr=fill_color, alpha=alpha,side="right")
                        
                elif  shelfcode_raw == QR_shelfcode: # 只有架对应上
                    cv_image_raw = tint_line_side(cv_image_raw, top_right, bottom_right, color_bgr=fill_color, alpha=alpha,side="right")
                        
                elif  int(shelfcode_raw[-3:])  == int(QR_shelfcode[-3:]) + 1: # 如果二维码为右架
                    if QR_layer == layer_raw: # 右架 同层
                        cv_image_raw = tint_line_side(cv_image_raw, top_left, bottom_left, color_bgr=fill_color, alpha=alpha, side="left")
                        cv_image_raw = tint_line_side(cv_image_raw, (bottom_left[0],bottom_left[1]+qr_height), (bottom_right[0],bottom_right[1]+qr_height), color_bgr=fill_color, alpha=alpha)
                    else:
                        cv_image_raw = tint_line_side(cv_image_raw, top_left, bottom_left, color_bgr=fill_color, alpha=alpha,side="left")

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
        

if __name__ == "__main__":
    main_process()
