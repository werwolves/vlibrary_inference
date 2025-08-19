import cv2,time,os,sys
import numpy as np  
import zxingcpp,math
import requests
import pathlib
from pyzbar.pyzbar import decode as pybar_decode
####################
__dir__ = pathlib.Path(os.path.abspath(__file__))
sys.path.append(str(__dir__))
sys.path.append(str(__dir__.parent.parent.parent))
# print(f"sys.path:{sys.path}")
####################


from app import global_var
from celery_worker import parallel_decode
from app.server_utils import tint_line_side


class QR_reser:
    @staticmethod
    def order_points(pts):
        """
        将 4 个点按 左上、右上、右下、左下 排序
        pts: list of (x, y)
        return: np.array shape=(4,2)
        """
        pts = np.array(pts, dtype="float32")
        # 按 y 升序，前两个是上边，后两个是下边
        pts = pts[np.argsort(pts[:, 1])]
        top2 = pts[:2]
        bottom2 = pts[2:]
        # 上边两个点按 x 升序：左上、右上
        top2 = top2[np.argsort(top2[:, 0])]
        # 下边两个点按 x 降序：右下、左下
        bottom2 = bottom2[np.argsort(bottom2[:, 0])[::-1]]
        return np.array([top2[0], top2[1], bottom2[0], bottom2[1]])
    @staticmethod
    def zxingcpp_rec(cv_img):
        to_scan_qrcode = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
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
        result = []
        for DecodeResult in decoderesults:
            top_left = DecodeResult.position.top_left.x, DecodeResult.position.top_left.y
            top_right = DecodeResult.position.top_right.x, DecodeResult.position.top_right.y 
            
            bottom_left = DecodeResult.position.bottom_left.x, DecodeResult.position.bottom_left.y
            bottom_right = DecodeResult.position.bottom_right.x, DecodeResult.position.bottom_right.y
            text = DecodeResult.text
            rec_con = {}
            rec_con['pos'] = [top_left,top_right,bottom_right,bottom_left] 
            rec_con['text'] = text
            result.append(rec_con)
        return result
    
    
    
    
    @staticmethod
    def zbar_rec(cv_img):
        detections =  [obj for obj in pybar_decode(cv_img) if obj.type == 'QRCODE']
        result = []
        for detection in detections:
            text = detection.data.decode('utf-8')
            if text is None:
                continue
            polygon = detection.polygon
            points = [(p.x, p.y) for p in polygon]
            tl, tr, br, bl = QR_reser.order_points(points)   
            rec_con = {}
            rec_con['pos'] = [tl, tr, br, bl] 
            rec_con['text'] = text
            result.append(rec_con)
        return result
    @staticmethod      
    def comprehensive_rec(cv_img):
        results = QR_reser.zxingcpp_rec(cv_img)
        if len(results)==0:
            results = QR_reser.zbar_rec(cv_img)
        return results



def main_process():
    layer = 1
    
    start_time = time.time()
    taskList = []
    decode_result = []
    test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\9"
    # test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\test_imgs\1"
    # test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\test"
    
    result_dir = r'result_merge/'

    if os.path.exists(result_dir):
        import shutil
        shutil.rmtree(result_dir)
    os.makedirs(result_dir)
    
    for i in os.listdir(test_img_dir):
        print(f"-----------------------------------------------------------i:{i}")
        im_no = i.split("-")[-1].replace(".jpg.jpg", "")  # 该层的照片的序号

        shelfcode = i.split("-")[0] +"-" + i.split("-")[1] 
        print(f"----------------shelfcode:{shelfcode}")

        img_path = os.path.join(test_img_dir, i)
        cv_image_raw = cv2.imread(img_path)
        
        
        cut_height = global_var.globalVar.getCutHeight(layer)
        
        img_width, img_height = global_var.globalVar.get_img_size()

        if cut_height != cv_image_raw.shape[0]:
            cv_image_raw[cut_height:img_height, 0:img_width] = (0, 0, 0)

        # detections =  [obj for obj in decode(cv_image_raw) if obj.type == 'QRCODE']
        

        results = QR_reser.comprehensive_rec(cv_image_raw)
        
        if len(results) != 0:
            # 利用二维码，将无效区域涂色 的相关设置
            # fill_color = (255,255,255) # 颜色
            # alpha = 1 # 0.35  # 透明程度
            fill_color = (0,0,255) # 颜色
            alpha = 0.35 # 0.35  # 透明程度
            for result in results:
                top_left,top_right,bottom_right, bottom_left = result["pos"]
                
                text = result["text"]         
                qr_height = int(np.linalg.norm(np.array(list(top_left)) - np.array(list(bottom_left))))
                
                cv2.line(cv_image_raw, tuple(map(int,bottom_left)), tuple(map(int,bottom_right)), (255, 0, 255), 3)
                cv2.line(cv_image_raw, tuple(map(int,top_right)), tuple(map(int,bottom_right)), (255, 255, 0), 3)

                
                center_x = int((top_left[0] + bottom_right[0]) / 2)
                center_y = int((top_left[1] + bottom_right[1]) / 2)
                
                
                print("=="*10)
                qrcode_left_x = top_left[0]
                print(f"qrcode_left_x:{qrcode_left_x}")
                print(f"qr_text:{text}")
                

                QR_shelfcode, QR_layer= text.split("-")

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
                window_name = 'Image Window'  
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # 使用NORMAL标志允许调整窗口大小  
                cv2.resizeWindow(window_name, 2000, 1080)  # 设置窗口的初始宽度和高度 
                cv2.imshow(window_name, cv_image_raw)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        save_img = os.path.join(result_dir, i)  
        cv2.imwrite(save_img, cv_image_raw)     

                
        cv_image = cv_image_raw
        # decode_result.append(parallel_decode(cv_image))  # 临时屏蔽
        print(f"decode_result:{decode_result}")
        

if __name__ == "__main__":
    main_process()
