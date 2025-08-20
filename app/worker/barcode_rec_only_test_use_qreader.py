import cv2,time,os,sys
import numpy as np  
import zxingcpp,math
import requests
import pathlib
from qreader import QReader
qr = QReader()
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
    test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\test"
    
    result_dir = r'result_qreader_test/'

    if os.path.exists(result_dir):
        import shutil
        shutil.rmtree(result_dir)
    os.makedirs(result_dir)
    
    for i in os.listdir(test_img_dir):
        if i != "FL0101003-05-14.jpg.jpg":
            continue
        #     print(f'-----------------i:{i}')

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

        
        detections = qr.detect(cv_image_raw) 
        
        
        print(f"-=========================decoderesults:{detections}")
        if len(detections) != 0:
            # 利用二维码，将无效区域涂色 的相关设置
            # fill_color = (255,255,255) # 颜色
            # alpha = 1 # 0.35  # 透明程度
            fill_color = (0,0,255) # 颜色
            alpha = 0.35 # 0.35  # 透明程度
            for DecodeResult in detections:

                text = qr.decode(cv_image_raw, DecodeResult)
                if text is None:
                    continue

                try:
                    corrd = DecodeResult['quad_xy'] # .astype(np.int32).tolist()
                except:
                    print(f"DecodeResult.position:{DecodeResult}")
                    exit()
                # ----------------- 对二维码的位置信息进行排序， 从左到右， 从上到下

                cx, cy = corrd.mean(axis=0)
                # 以中心为基准，按象限排序：左上→右上→右下→左下
                def angle(p):
                    return math.atan2(p[1] - cy, p[0] - cx)

                # 3. 按极角升序（逆时针）排序
                sorted_pts = sorted(corrd, key=angle)

                # 4. 极角排序后第一个点并不一定是左上，
                #    再做一次“距离原点最近”微调，把左上真正放到第 0 位
                #    计算左上角：最小 x+y
                idx0 = np.argmin([p[0] + p[1] for p in sorted_pts])
                ordered = np.roll(sorted_pts, -idx0, axis=0)     # 左上 -> 0
                # 此时顺序：左上、左下、右下、右上，再交换 1 ↔ 3 得到 [TL,TR,BR,BL]
                ordered[[1, 3]] = ordered[[3, 1]]

                corrd = ordered

                corrd = corrd.astype(np.int32).tolist()
                # cv2.polylines(cv_image_raw, [np.array(corrd)], True, (0, 255, 255), 1)

                top_left = corrd[0]
                top_right = corrd[1]
                bottom_right = corrd[2]
                bottom_left = corrd[3]

                
                
                qr_height = int(np.linalg.norm(np.array(list(top_left)) - np.array(list(bottom_left))))
                
                cv2.line(cv_image_raw, bottom_left, bottom_right, (255, 0, 255), 3)
                cv2.line(cv_image_raw, top_right, bottom_right, (255, 255, 0), 3)
                
                center_x = int((top_left[0] + bottom_right[0]) / 2)
                center_y = int((top_left[1] + bottom_right[1]) / 2)
                
                
                print("=="*10)
                qrcode_left_x = top_left[0]
                print(f"qrcode_left_x:{qrcode_left_x}")
                print(f"qr_text:{text}")
                
                # --------------- 二维码文本信息 ---------------
                QR_code = text
                if QR_code is None:
                    continue

                QR_shelfcode, QR_layer= QR_code.split("-")

                # ---------------- 图像名称信息 ---------------
                # 书架号, 层号
                shelfcode_raw, layer_raw = shelfcode.split("-")
        
                if qrcode_left_x < 0:
                    qrcode_left_x = 0
                # step1 ===> 同架 且 同层   
                if shelfcode == text:  # 架 + 层 全部对应上
                    print("-="*10)
                    print(f"find shelfcode:{shelfcode} in qrcode text:{text}")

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
