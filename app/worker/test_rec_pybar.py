import cv2, zxingcpp, os
import numpy as np
# 读入你刚上传的 image.png
# im_path = r"E:\RFID\projects\songtao_jiaojie\company_gitlab\vlibrary_inference\result\FL0101001-04-15.jpg.jpg"
im_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\9"

from pyzbar.pyzbar import decode
import cv2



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


for i in os.listdir(im_dir):
    im_path = os.path.join(im_dir, i)
    img = cv2.imread(im_path)
    qr_codes = [obj for obj in decode(img) if obj.type == 'QRCODE']
    for obj in qr_codes:
        print(obj.data.decode('utf-8'))
        # 2) 四个角点（顺时针顺序）
        polygon = obj.polygon
        points = [(p.x, p.y) for p in polygon]
        tl, tr, br, bl = order_points(points)   
        # 画出来验证
        ordered_pts = np.array([tl, tr, br, bl], dtype=np.int32)
        cv2.polylines(img, [ordered_pts], True, (0, 255, 0), 2)

        # 在角点旁标字
        font = cv2.FONT_HERSHEY_SIMPLEX
        for label, pt in zip(['TL', 'TR', 'BR', 'BL'], ordered_pts):
            cv2.putText(img, label, tuple(pt), font, 0.5, (0, 0, 255), 1)
        
        
        
        print('角点:', points)

        # 可视化
    # cv2.polylines(img, [np.array(points, dtype=np.int32)], True, (0, 255, 0), 2)
        cv2.imshow('img', img)
        cv2.waitKey(0)



