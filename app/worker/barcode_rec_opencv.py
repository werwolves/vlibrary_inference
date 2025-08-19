import cv2,  os
import numpy as np
# im_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\9"
im_dir = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images_bohai_keji\20250815\test_imgs\1"


model_dir = r"E:\RFID\opencv\weights"

# 初始化识别器
detector = cv2.wechat_qrcode_WeChatQRCode(
    os.path.join(model_dir, "detect.prototxt"),
    os.path.join(model_dir, "detect.caffemodel"),
    os.path.join(model_dir, "sr.prototxt"),
    os.path.join(model_dir, "sr.caffemodel")
)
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
    print(f"im_path:{im_path}")
    img = cv2.imread(im_path)


    # 1. 检测位置
    results, points = detector.detectAndDecode(img)
    for text, pts in zip(results, points):
        print("二维码内容：", text)
        print("二维码位置：", pts)  # 四点坐标
        tl, tr, br, bl = order_points(pts)
        top_left = tl
        top_right = tr
        bottom_right = br
        bottom_left = bl

        cv2.line(img, tuple(map(int,bottom_left)), tuple(map(int,bottom_right)), (255, 0, 255), 3)
        cv2.line(img, tuple(map(int,top_right)), tuple(map(int,bottom_right)), (255, 255, 0), 3)
        cv2.polylines(img, [pts.astype(np.int32)],True,(0,0,255),2)
        cv2.imshow('img', img)
        cv2.waitKey(0)
        
        
        
        # 绘制二维码位置
  
    
    
    
    
    # # 2. 解码：对每个 dict 取 polygon 字段
    # if len(detections) == 0:
    #     continue
    # for d in detections:
    #     text = qr.decode(img, d)
    #     print(r"text:", text)
    #     # print(f"box:{d['quad_xy']}")  # 0: 左上， 1：右上， 2：右下， 3：左下
    #     # bbox = d['quad_xy'].astype(np.int32).tolist()
    #     # top_left = bbox[0]
    #     # top_right = bbox[1]
    #     # bottom_left = bbox[2]
    #     # bottom_right = bbox[3]
        
        
    #     polygon = d['polygon_xy'] 
    #     rect = cv2.minAreaRect(polygon)
    #     box = cv2.boxPoints(rect)  # 获取四个顶点
    #     print(f'box:{box}')

    #     cv2.polylines(img, [np.array(box, dtype=np.int32)], True, (0,255,0), 2)

        
        
        
        # top_left = bbox[0]
        # top_right = bbox[1]
        # bottom_right = bbox[2]
        # bottom_left = bbox[3]
        
        
        
        
        # cv2.line(img, bottom_left, bottom_right, (0, 255, 0), 2)
        # cv2.line(img, top_right, bottom_right, (0, 0, 255), 2)

        
        # pts = np.array(d['quad_xy'], dtype=np.int32).reshape((-1, 1, 2))
        # cv2.polylines(img, [pts],True,(0,0,255),2)
        # cv2.imshow('img', img)
        # cv2.waitKey(0)

