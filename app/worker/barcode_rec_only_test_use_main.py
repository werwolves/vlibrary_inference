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
SplitLayer_ = SplitLayer(model_path=r'D:\projects\RFID\OCR\seg-server\yolo-seg-ort\test\shelf_column_best.onnx')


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
    # test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\9_folded\FL0101003\02"
    # test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\test_imgs\ai_test"
    test_img_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\9_folded"
    from glob import glob
    # test_img_dir = glob(test_img_dir)
    
    result_dir = r'result_merge_onnx_yolo_20250911'

    if os.path.exists(result_dir):
        import shutil
        shutil.rmtree(result_dir)
    os.makedirs(result_dir)
    
    # for img_path  in test_img_dir:
    #     i = os.path.basename(img_path)
    for root,dir,files in os.walk(test_img_dir):
        for i in files:
            print(f"-----------------------------------------------------------i:{i}")
            # if i !="FL0102001-03-10.jpg":
            #     continue
            # print('here!')
            # print(f"-----------------------------------------------------------i:{i}")
            im_no = i.split("-")[-1].replace(".jpg.jpg", "")  # 该层的照片的序号

            shelfcode = i.split("-")[0] +"-" + i.split("-")[1] 
            layer_no = i.split("-")[1] 
            print(f"----------------shelfcode:{shelfcode}")

            img_path = os.path.join(root, i)
            cv_image_raw = cv2.imread(img_path)
            cv_image_raw_copy = cv_image_raw.copy()
            
            cut_height = global_var.globalVar.getCutHeight(layer)
            
            img_width, img_height = global_var.globalVar.get_img_size()

            if cut_height != cv_image_raw.shape[0]:
                cv_image_raw[cut_height:img_height, 0:img_width] = (0, 0, 0)

        

            results = QR_reser.comprehensive_rec(cv_image_raw)   
            cv_image_raw = QR_reser.mask_useless_zone(results,shelfcode,cv_image_raw,layer_no, SplitLayer_,yolo_draw_line=True)
            # cv_image_raw = QR_reser.mask_useless_zone(results,shelfcode,cv_image_raw,layer_no, SplitLayer_,yolo_draw_line=False,fill_color=(0,0,0),alpha=1)        
            

                
            save_img = os.path.join(result_dir, i)  
            cv2.imwrite(save_img, cv_image_raw)     

                    
            cv_image = cv_image_raw
            # decode_result.append(parallel_decode(cv_image))  # 临时屏蔽
            print(f"decode_result:{decode_result}")
        

if __name__ == "__main__":
    main_process()
