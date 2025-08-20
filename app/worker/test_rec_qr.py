import cv2, zxingcpp, os
import numpy as np
# 读入你刚上传的 image.png
# im_path = r"E:\RFID\projects\songtao_jiaojie\company_gitlab\vlibrary_inference\result\FL0101001-04-15.jpg.jpg"
im_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\9"


from qreader import QReader
qr = QReader()


for i in os.listdir(im_dir):
    im_path = os.path.join(im_dir, i)
    img = cv2.imread(im_path)


    # 1. 检测位置
    detections = qr.detect(img)          # 返回 list[BoundingBox]
    # 2. 解码：对每个 dict 取 polygon 字段
    if len(detections) == 0:
        continue
    for d in detections:
        text = qr.decode(img, d)
        print(r"text:", text)
        # print(f"box:{d['quad_xy']}")  # 0: 左上， 1：右上， 2：右下， 3：左下
        # bbox = d['quad_xy'].astype(np.int32).tolist()
        # top_left = bbox[0]
        # top_right = bbox[1]
        # bottom_left = bbox[2]
        # bottom_right = bbox[3]
        
        
        polygon = d['polygon_xy'] 
        rect = cv2.minAreaRect(polygon)
        box = cv2.boxPoints(rect)  # 获取四个顶点
        print(f'box:{box}')

        cv2.polylines(img, [np.array(box, dtype=np.int32)], True, (0,255,0), 2)

        
        
        
        # top_left = bbox[0]
        # top_right = bbox[1]
        # bottom_right = bbox[2]
        # bottom_left = bbox[3]
        
        
        
        
        # cv2.line(img, bottom_left, bottom_right, (0, 255, 0), 2)
        # cv2.line(img, top_right, bottom_right, (0, 0, 255), 2)

        
        # pts = np.array(d['quad_xy'], dtype=np.int32).reshape((-1, 1, 2))
        # cv2.polylines(img, [pts],True,(0,0,255),2)
        cv2.imshow('img', img)
        cv2.waitKey(0)

