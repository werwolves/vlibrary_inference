import cv2,time,os,sys
import numpy as np  
import zxingcpp,math
import requests
import pathlib
from PIL import Image
from pyzbar.pyzbar import decode as pybar_decode
####################
__dir__ = pathlib.Path(os.path.abspath(__file__))
sys.path.append(str(__dir__))
sys.path.append(str(__dir__.parent.parent.parent))
# print(f"sys.path:{sys.path}")
####################


from app import global_var
from celery_worker import parallel_decode
# from app.server_utils import tint_line_side
from app.server_utils import tint_line_side, QR_reser,SplitLayer,line_length_raw
SplitLayer_ = SplitLayer(model_path=r'D:\projects\RFID\OCR\seg-server\yolo-seg-ort\test\shelf_best.onnx')


fill_color = (0,0,255) # 颜色
alpha = 0.35 # 0.35  # 透明程度


def main_process():
    layer = 1
    
    start_time = time.time()
    taskList = []
    decode_result = []
    test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\9"
    # test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\test_imgs\1"
    # test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\test"
    
    result_dir = r'result_merge_onnx_yolo/'

    if os.path.exists(result_dir):
        import shutil
        shutil.rmtree(result_dir)
    os.makedirs(result_dir)
    
    for i in os.listdir(test_img_dir):
        # if i !="FL0102002-06-10.jpg.jpg":
        #     continue
            # print('here!')
        # print(f"-----------------------------------------------------------i:{i}")
        im_no = i.split("-")[-1].replace(".jpg.jpg", "")  # 该层的照片的序号

        shelfcode = i.split("-")[0] +"-" + i.split("-")[1] 
        layer_no = i.split("-")[1] 
        print(f"----------------shelfcode:{shelfcode}")

        img_path = os.path.join(test_img_dir, i)
        cv_image_raw = cv2.imread(img_path)
        cv_image_raw_copy = cv_image_raw.copy()
        
        cut_height = global_var.globalVar.getCutHeight(layer)
        
        img_width, img_height = global_var.globalVar.get_img_size()

        if cut_height != cv_image_raw.shape[0]:
            cv_image_raw[cut_height:img_height, 0:img_width] = (0, 0, 0)

        # detections =  [obj for obj in decode(cv_image_raw) if obj.type == 'QRCODE']
        

        results = QR_reser.comprehensive_rec(cv_image_raw)
        
        if len(results) != 0 :
            # 利用二维码，将无效区域涂色 的相关设置
            # fill_color = (255,255,255) # 颜色
            # alpha = 1 # 0.35  # 透明程度
            # fill_color = (0,0,255) # 颜色
            # alpha = 0.35 # 0.35  # 透明程度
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
        # else:
        if len(results) == 0 or layer_no in ['04','05','06']:  # 05,06层的二维码不易扫到:
            # 如果没有扫到二维码，则进行图像分割，判断是上架还是下架
            pil_img = Image.fromarray(cv2.cvtColor(cv_image_raw_copy, cv2.COLOR_BGR2RGB))
            line_l = SplitLayer_.predict(pil_img=pil_img)
            

            if line_l is not None:
                for line in line_l:
                    cv2.line(cv_image_raw, tuple(map(int,line[0])), tuple(map(int,line[1])), (0, 255, 0), 3)
                line_num = len(line_l)
                if line_num == 1 :
                    pt0, pt1 = line_l[0][0], line_l[0][1]
                    if pt0[0] > pt1[0]:  # 比较2点的x坐标，确保pt0为左点， pt1为右点
                         pt0, pt1 = pt1, pt0
                    cv_image_raw = tint_line_side(cv_image_raw, pt0, pt1, color_bgr=fill_color, alpha=alpha,side="below")
                elif line_num == 2:
                    pt0,  pt1 = line_l[0][0], line_l[0][1]
                    pt0_1, pt1_1 = line_l[1][0], line_l[1][1]
                    line1 = line_length_raw(pt0, pt1)
                    line2 = line_length_raw(pt0_1, pt1_1)
                    if abs(line1 - line2) < max(line1, line2) * 0.5: # 2直线差不多长
                        pt0,  pt1 = line_l[0][0], line_l[0][1]
                        pt0_1, pt1_1 = line_l[1][0], line_l[1][1]
                        
                        point0_y_center = (pt0[1] + pt1[1]) / 2 
                        point1_y_center = (pt0_1[1] + pt1_1[1]) / 2
                        if point0_y_center > point1_y_center:  # 比较2点的y坐标，确保pt0为上点， pt1为下点
                            pt0, pt0_1 = pt0_1, pt0
                            pt1, pt1_1 = pt1_1, pt1
                            
                            
                        if pt0[0] > pt1[0]:  # 比较2点的x坐标，确保pt0为左点， pt1为右点
                            pt0, pt1 = pt1, pt0
                        cv_image_raw = tint_line_side(cv_image_raw, pt0, pt1, color_bgr=fill_color, alpha=alpha,side="above")
                        if pt0_1[0] > pt1_1[0]:
                            pt0_1, pt1_1 = pt1_1, pt0_1
                        cv_image_raw = tint_line_side(cv_image_raw, pt0_1, pt1_1, color_bgr=fill_color, alpha=alpha,side="below")
                    
                    else:  
                        if line1 >= line2:
                            pt0, pt1 = pt0, pt1                
                        else:
                            pt0, pt1 = pt0_1, pt1_1
                        if pt0[0] > pt1[0]:  # 比较2点的x坐标，确保pt0为左点， pt1为右点
                            pt0, pt1 = pt1, pt0
                        cv_image_raw = tint_line_side(cv_image_raw, pt0, pt1, color_bgr=fill_color, alpha=alpha,side="below")
                elif line_num == 3:
                    if layer_no in ["04","05","06"]:                        
                        line_l =sorted(line_l, key=lambda x: line_length_raw(x[0], x[1]))[1:]
                        pt0,  pt1 = line_l[0][0], line_l[0][1]
                        pt0_1, pt1_1 = line_l[1][0], line_l[1][1]
                        
                        point0_y_center = (pt0[1] + pt1[1]) / 2 
                        point1_y_center = (pt0_1[1] + pt1_1[1]) / 2
                        if point0_y_center > point1_y_center:  # 比较2点的y坐标，确保pt0为上点， pt1为下点
                            pt0, pt0_1 = pt0_1, pt0
                            pt1, pt1_1 = pt1_1, pt1
                            
                            
                        if pt0[0] > pt1[0]:  # 比较2点的x坐标，确保pt0为左点， pt1为右点
                            pt0, pt1 = pt1, pt0
                        cv_image_raw = tint_line_side(cv_image_raw, pt0, pt1, color_bgr=fill_color, alpha=alpha,side="above")
                        if pt0_1[0] > pt1_1[0]:
                            pt0_1, pt1_1 = pt1_1, pt0_1
                        cv_image_raw = tint_line_side(cv_image_raw, pt0_1, pt1_1, color_bgr=fill_color, alpha=alpha,side="below")
            
            
            
                # print(f"qrcode_left_x:{qrcode_left_x},relu:{cv_image_raw.shape[1] / 2}")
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
