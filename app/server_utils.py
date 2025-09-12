import base64
import logging
import os
import time
from collections import Counter
import cv2
import Levenshtein
import numpy as np
from tabulate import tabulate
import zxingcpp

# from sklearn.cluster import DBSCAN
# from sklearn.linear_model import LinearRegression
# from ultralytics import YOLO

from app.models_local.yolo_seg_ort import YOLOSeg
from PIL import Image, ImageDraw

from pyzbar.pyzbar import decode as pybar_decode
logger = logging.getLogger("uvicorn")


def idDocker():
    return os.path.exists("/.dockerenv")


def base64_to_image(base64_code):
    # base64解码
    img_data = base64.b64decode(base64_code)
    nparr = np.fromstring(img_data, np.uint8)
    # opencv读取
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img


# 用于统计函数耗时的装饰器
def time_calc(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)  # 调用目标函数
        stop = time.time()
        logger.debug(f"{func.__name__} cost time: {stop - start}")
        return result

    return wrapper


def find_closest(target, string_list):
    closest_match = None
    closest_distance = float("inf")  # 初始化为无穷大
    for s in string_list:
        dist = Levenshtein.distance(target, s)
        if dist < closest_distance:
            closest_distance = dist
            closest_match = s
    return closest_match, closest_distance


def print_config(config_dict, indent=0):
    """
    以表格形式递归打印多层级配置信息
    Args:
            config_dict: 配置字典
            indent: 缩进层级
    """
    table_data = []

    def format_value(value):
        """格式化值为字符串"""
        if isinstance(value, bool):
            return str(value).lower()
        elif value is None:
            return "null"
        else:
            return str(value)

    def add_to_table(d, prefix=""):
        for key, value in d.items():
            if isinstance(value, dict):
                table_data.append([f"{prefix}{key}", ""])
                add_to_table(value, prefix + "  ")
            elif isinstance(value, list):
                if value and isinstance(value[0], dict):
                    table_data.append([f"{prefix}{key}", f"[{len(value)} items]"])
                    for i, item in enumerate(value):
                        add_to_table(item, prefix + f"  [{i}] ")
                else:
                    table_data.append([f"{prefix}{key}", format_value(value)])
            else:
                table_data.append([f"{prefix}{key}", format_value(value)])

    add_to_table(config_dict)
    logger.info(
        tabulate(
            table_data, headers=["配置项", "值"], tablefmt="grid", maxcolwidths=[40, 60]
        )
    )


def common_chars_length_with_dup(a: str, b: str) -> int:
    ca, cb = Counter(a), Counter(b)
    return sum(min(ca[c], cb[c]) for c in ca if c in cb)

# @staticmethod
def get_overlap_area(cv_image1_for_overlap, cv_image2_for_overlap):
    # 获取两张图片的交集区域
    gray1 = cv2.cvtColor(cv_image1_for_overlap, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(cv_image2_for_overlap, cv2.COLOR_BGR2GRAY)

    # 初始化特征检测器（如SIFT或ORB）
    sift = cv2.SIFT_create()
    # 或者使用ORB：orb = cv2.ORB_create()

    # 检测关键点和描述符
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # 使用FLANN匹配器（适合SIFT/SURF）
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    # 筛选优质匹配（Lowe's Ratio Test）
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    # 至少需要4个匹配点计算单应性矩阵
    if len(good_matches) >= 4:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(
            -1, 1, 2
        )
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(
            -1, 1, 2
        )

        # 计算单应性矩阵
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        # 获取img1在img2中的投影区域
        h1, w1 = cv_image1_for_overlap.shape[:2]
        corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
        projected_corners = cv2.perspectiveTransform(corners1, H)

        # 可视化重叠区域
        # img_overlap = cv2.polylines(cv_image2.copy(), [np.int32(projected_corners)], True, (0, 255, 0), 3)
        # plt.imshow(cv2.cvtColor(img_overlap, cv2.COLOR_BGR2RGB))
        # plt.title("Overlap Area (Green Box)")
        # plt.show()

        # print(projected_corners)  # 返回重叠区域的坐标
        return_array = np.array(
            ([[[0, 0]], [[0, 2160]], [[3840, 2160]], [[3840, 0]]]), dtype=np.int32
        )
        return_array[2, 0, 0] = projected_corners[2, 0, 0]
        return_array[3, 0, 0] = projected_corners[3, 0, 0]
        return return_array, H
    else:
        logger.info("Not enough matches found.")
        # cv2.imwrite("error1.jpg", cv_image1_for_overlap)
        # cv2.imwrite("error2.jpg", cv_image2_for_overlap)
        return None


# @staticmethod
def get_not_overlap_area(cv_image1, cv_image2):
    """
    计算两张图片的非重叠区域
    Args:
            cv_image1: 第一张图片
            cv_image2: 第二张图片
    Returns:
            非重叠区域的坐标点
    """
    overlap, trans_matrix = get_overlap_area(cv_image1, cv_image2)

    if overlap is None:
        h2, w2 = cv_image2.shape[:2]
        return np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)

    # 1. 创建掩码图像
    h2, w2 = cv_image2.shape[:2]
    mask = np.zeros((h2, w2), dtype=np.uint8)

    # 2. 在掩码上绘制重叠区域
    cv2.fillPoly(mask, [np.int32(overlap)], 255)

    # 3. 反转掩码得到非重叠区域
    mask = cv2.bitwise_not(mask)

    # 4. 找到非零点的坐标
    non_zero = cv2.findNonZero(mask)

    # 5. 计算最小外接矩形
    x, y, w, h = cv2.boundingRect(non_zero)

    # 6. 返回矩形的四个角点坐标
    return np.float32([[x, y], [x, y + h], [x + w, y + h], [x + w, y]]).reshape(
        -1, 1, 2
    ), trans_matrix


# @staticmethod
def is_within_unique_area(book_spine_box, unique_area, iou_ratio=0.95):
    if unique_area is None:
        return 0
    """
	判断书脊框与区域的位置关系
	Args:
		book_spine_box: 书脊框坐标点
		unique_area: 目标区域坐标点
	Returns:
		0: 完全不在区域内
		1: 部分在区域内
		2: 完全在区域内
	"""
    # 创建掩码图像
    x_min = min(np.min(book_spine_box[:, 0]), np.min(unique_area[:, 0]))
    x_max = max(np.max(book_spine_box[:, 0]), np.max(unique_area[:, 0]))
    y_min = min(np.min(book_spine_box[:, 1]), np.min(unique_area[:, 1]))
    y_max = max(np.max(book_spine_box[:, 1]), np.max(unique_area[:, 1]))

    # 创建足够大的画布
    width = int(x_max - x_min + 10)
    height = int(y_max - y_min + 10)

    # 创建两个掩码
    mask1 = np.zeros((height, width), dtype=np.uint8)
    mask2 = np.zeros((height, width), dtype=np.uint8)

    # 将坐标转换到新的坐标系
    book_spine_box_shifted = book_spine_box.copy()
    book_spine_box_shifted[:, 0] = book_spine_box_shifted[:, 0] - x_min + 5
    book_spine_box_shifted[:, 1] = book_spine_box_shifted[:, 1] - y_min + 5

    unique_area_shifted = unique_area.copy()
    unique_area_shifted[:, 0] = unique_area_shifted[:, 0] - x_min + 5
    unique_area_shifted[:, 1] = unique_area_shifted[:, 1] - y_min + 5

    # 填充多边形
    # --------------------------------- 1
    book_spine_box_shifted = np.array(book_spine_box_shifted, dtype=np.float32)
    center1 = book_spine_box_shifted.mean(0)
    book_spine_box_shifted = book_spine_box_shifted[
        np.argsort(np.arctan2(book_spine_box_shifted[:,1]-center1[1], book_spine_box_shifted[:,0]-center1[0]))[::-1]
    ]
    # --------------------------------- 2
    unique_area_shifted = np.array(unique_area_shifted, dtype=np.float32)
    center1 = unique_area_shifted.mean(0)
    unique_area_shifted = unique_area_shifted[
        np.argsort(np.arctan2(unique_area_shifted[:,1]-center1[1], unique_area_shifted[:,0]-center1[0]))[::-1]
    ]


    cv2.fillPoly(mask1, [np.int32(book_spine_box_shifted)], 255)
    cv2.fillPoly(mask2, [np.int32(unique_area_shifted)], 255)

    # 计算交集和并集
    intersection = cv2.bitwise_and(mask1, mask2)
    book_spine_area = cv2.countNonZero(mask1)
    intersection_area = cv2.countNonZero(intersection)

    # 根据重叠比例判断位置关系
    if intersection_area == 0:
        return 0  # 完全不在区域内
    # elif intersection_area >= book_spine_area * 0.95:  # 允许5%的误差
    elif intersection_area >= book_spine_area * iou_ratio:  # 允许5%的误差
        return 2  # 完全在区域内
    else:
        return 1  # 部分在区域内


def is_equal_box(book_spine_box, unique_area, iou_ratio=0.95):
    if unique_area is None:
        return 0
    """
	判断书脊框与区域的位置关系
	Args:
		book_spine_box: 书脊框坐标点
		unique_area: 目标区域坐标点
	Returns:
		0: 完全不在区域内
		1: 部分在区域内
		2: 完全在区域内
	"""
    # 创建掩码图像
    x_min = min(np.min(book_spine_box[:, 0]), np.min(unique_area[:, 0]))
    x_max = max(np.max(book_spine_box[:, 0]), np.max(unique_area[:, 0]))
    y_min = min(np.min(book_spine_box[:, 1]), np.min(unique_area[:, 1]))
    y_max = max(np.max(book_spine_box[:, 1]), np.max(unique_area[:, 1]))

    # 创建足够大的画布
    width = int(x_max - x_min + 10)
    height = int(y_max - y_min + 10)

    # 创建两个掩码
    mask1 = np.zeros((height, width), dtype=np.uint8)
    mask2 = np.zeros((height, width), dtype=np.uint8)

    # 将坐标转换到新的坐标系
    book_spine_box_shifted = book_spine_box.copy()
    book_spine_box_shifted[:, 0] = book_spine_box_shifted[:, 0] - x_min + 5
    book_spine_box_shifted[:, 1] = book_spine_box_shifted[:, 1] - y_min + 5

    unique_area_shifted = unique_area.copy()
    unique_area_shifted[:, 0] = unique_area_shifted[:, 0] - x_min + 5
    unique_area_shifted[:, 1] = unique_area_shifted[:, 1] - y_min + 5

    # 填充多边形
    # --------------------------------- 1
    book_spine_box_shifted = np.array(book_spine_box_shifted, dtype=np.float32)
    center1 = book_spine_box_shifted.mean(0)
    book_spine_box_shifted = book_spine_box_shifted[
        np.argsort(np.arctan2(book_spine_box_shifted[:,1]-center1[1], book_spine_box_shifted[:,0]-center1[0]))[::-1]
    ]
    # --------------------------------- 2
    unique_area_shifted = np.array(unique_area_shifted, dtype=np.float32)
    center1 = unique_area_shifted.mean(0)
    unique_area_shifted = unique_area_shifted[
        np.argsort(np.arctan2(unique_area_shifted[:,1]-center1[1], unique_area_shifted[:,0]-center1[0]))[::-1]
    ]


    cv2.fillPoly(mask1, [np.int32(book_spine_box_shifted)], 255)
    cv2.fillPoly(mask2, [np.int32(unique_area_shifted)], 255)

    # 计算交集和并集
    intersection = cv2.bitwise_and(mask1, mask2)
    book_spine_area = cv2.countNonZero(mask1)
    unique_area = cv2.countNonZero(mask2)
    intersection_area = cv2.countNonZero(intersection)

    # 根据重叠比例判断位置关系

    # elif intersection_area >= book_spine_area * 0.95:  # 允许5%的误差
    if intersection_area >= book_spine_area * iou_ratio and intersection_area >= unique_area * iou_ratio:  # 允许5%的误差
        return True
    return False






# @staticmethod
def get_box_center_x(box):
    """获取书脊框的中心x坐标"""
    return np.mean(box[:, 0])


# @staticmethod
def get_box_center(box):
    """获取书脊框的中心坐标"""
    return np.mean(box, axis=0)


# @staticmethod
def get_box_center_y(box):
    """获取书脊框的中心y坐标"""
    return np.mean(box[:, 1])


# @staticmethod
def cal_distance(point1, point2):
    """计算两个点之间的距离"""
    return np.linalg.norm(point1 - point2)


# @staticmethod
def get_k_b(p1, p2):
    logger.debug(f"p1: {p1}, p2: {p2}")
    """根据两点求函数"""
    x1 = p1[0]
    y1 = p1[1]
    x2 = p2[0]
    y2 = p2[1]

    if x1 == x2:
        return float("inf")  # 垂直线
    elif y1 == y2:
        return 0, y1  # 水平线
    else:
        k = (y2 - y1) / (x2 - x1)
        b = y1 - k * x1
        return k, b


# @staticmethod
def crop_book_spine_fixed(
    cv_image: np.ndarray, book_spine_box_list: list[np.ndarray]
) -> np.ndarray:
    """
    从原图中裁剪出书脊图像
    Args:
            cv_image: 原始图像
            book_spine_box: 书脊框列表
    Returns:
            cropped_image: 裁剪出的书脊图像
    """
    cropped_images = []
    cv_im_h, cv_im_w = cv_image.shape[:2]
    
    
    
    for book_spine_box in book_spine_box_list:
        # 排序点位
        # book_spine_box = sort_corners(book_spine_box)
        # 计算宽高
        width = get_box_width(book_spine_box)
        height = get_box_height(book_spine_box)
        # 确保宽高正确
        if width > height:
            # 如果宽大于高,说明是横放的书脊,需要交换宽高
            width, height = height, width
            # box旋转90度
            # center = np.mean(book_spine_box, axis=0).astype(np.int32)
            # M = cv2.getRotationMatrix2D((center[0], center[1]), 90, 1)
            # book_spine_box = cv2.transform(np.array([book_spine_box]), M)[0]
            
        tmp1 = np.linalg.norm(book_spine_box[0] - book_spine_box[1])   
        tmp2 = np.linalg.norm(book_spine_box[1] - book_spine_box[2])  
        if tmp1 > tmp2:
            book_spine_box = np.array( [book_spine_box[1], book_spine_box[2], book_spine_box[3],book_spine_box[0] ] )
            
            # 增加边距
        height += 100
        # 计算透视变换矩阵
        dst_pts = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype="float32",
        )
        M = cv2.getPerspectiveTransform(book_spine_box.astype(np.float32), dst_pts)
        # 执行透视变换
        warped = cv2.warpPerspective(cv_image, M, (int(width), int(height)))
        # 将裁剪出的图像添加到列表中
        cropped_images.append(warped) 
        
        
        
        
        
        ## ------------------------- 老式切图，存在问题 ------------------------
        # # 排序点位
        # book_spine_box = sort_corners(book_spine_box)
        # # 计算宽高
        # width = get_box_width(book_spine_box)
        # height = get_box_height(book_spine_box)
        # # 确保宽高正确
        # if width > height:
        #     # 如果高大于宽,说明是竖直的书脊,需要交换宽高
        #     width, height = height, width
        #     # box旋转90度

        #     # 增加边距
        # height += 100
        # # 计算透视变换矩阵
        # dst_pts = np.array(
        #     [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        #     dtype="float32",
        # )
        # M = cv2.getPerspectiveTransform(book_spine_box.astype(np.float32), dst_pts)
        # # 执行透视变换
        # warped = cv2.warpPerspective(cv_image, M, (int(width), int(height)))
        # # 将裁剪出的图像添加到列表中
        # cropped_images.append(warped)
    return cropped_images


# @staticmethod
def crop_book_spine(
    cv_image: np.ndarray, book_spine_box_list: list[np.ndarray]
) -> list[np.ndarray]:
    """
    从原图中裁剪出书脊图像
    Args:
            cv_image: 原始图像
            book_spine_box_list: 书脊框列表
    Returns:
            cropped_images: 裁剪出的书脊图像列表
    """
    cropped_images = []

    for book_spine_box in book_spine_box_list:
        # 找出最左侧的点
        logger.debug(f"书脊框: {book_spine_box}")
        left_point = min(book_spine_box, key=lambda p: p[0])
        # 依次与其他点求距离
        # 找到距离第二、第三的点
        distance_list = []
        point_distance_dict = {}
        for i in range(len(book_spine_box)):
            if i == 0:
                continue
            distance = cal_distance(book_spine_box[i], left_point)
            distance_list.append(distance)
            point_distance_dict[str(distance)] = book_spine_box[i]
        distance_list.sort()
        distance_list.reverse()
        logger.debug(f"距离列表: {distance_list}")
        first_distance = distance_list[0]
        second_distance = distance_list[1]
        third_distance = distance_list[2]
        # 计算第二、第三距离的夹角
        first_point = point_distance_dict[str(first_distance)]
        second_point = point_distance_dict[str(second_distance)]
        third_point = point_distance_dict[str(third_distance)]
        k, b = get_k_b(left_point, first_point)
        into = k * second_point[0] + b
        # if k != float('inf') and k >= 0:
        # 	box = np.array([left_point, third_point, first_point, second_point])
        if into < second_point[1]:
            # 书脊方向为竖直
            box = np.array([left_point, third_point, first_point, second_point])
            # box = np.array([left_point, third_point, second_point, first_point])
        else:
            # 书脊方向为水平
            box = np.array([second_point, first_point, third_point, left_point])

        center = np.mean(box, axis=0)
        # 将每个点向外扩展5个像素
        for i in range(4):
            # 计算从中心点到顶点的向量
            vector = box[i] - center
            # 归一化向量
            norm = np.linalg.norm(vector)
            if norm != 0:
                unit_vector = vector / norm
                # 向外扩展5个像素
                box[i] = box[i] + unit_vector * 10
        # 获取矩形的宽度和高度
        width = third_distance
        height = second_distance

        # 确保宽高正确
        if width > height:
            # 如果高大于宽,说明是竖直的书脊,需要交换宽高
            width, height = height, width
            # box旋转90度

            # 增加边距
        height += 100

        # 定义透视变换的目标点
        dst_pts = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype="float32",
        )

        # 计算透视变换矩阵
        M = cv2.getPerspectiveTransform(box.astype(np.float32), dst_pts)

        # 执行透视变换
        warped = cv2.warpPerspective(cv_image, M, (int(width), int(height)))
        if warped.shape[1] > warped.shape[0]:
            # 顺时针旋转90度
            warped = np.rot90(warped, -1)
        # 将裁剪出的图像添加到列表中
        cropped_images.append(warped)

    return cropped_images


# @staticmethod
def crop_callno_image(cv_image, callno_box_list):
    """
    从原图中裁剪出索书号图像
    Args:
            cv_image: 原始图像
            callno_box: 索书号框坐标点
    Returns:
            cropped_image: 裁剪出的索书号图像
    """
    cropped_images = []
    for callno_box in callno_box_list:
        box = np.int32(callno_box)
        rect = cv2.minAreaRect(box)
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        # 扩大box的区域
        # 计算中心点
        center = np.mean(box, axis=0)
        # 将每个点向外扩展5个像素
        for i in range(4):
            # 计算从中心点到顶点的向量
            vector = box[i] - center
            # 归一化向量
            norm = np.linalg.norm(vector)
            if norm != 0:
                unit_vector = vector / norm
                # 向外扩展5个像素
                box[i] = box[i] + unit_vector * 10

        # 获取矩形的宽度和高度
        width = int(rect[1][0])
        height = int(rect[1][1])

        # 定义透视变换的目标点
        dst_pts = np.array(
            [[0, height - 1], [0, 0], [width - 1, 0], [width - 1, height - 1]],
            dtype="float32",
        )

        # 计算透视变换矩阵
        M = cv2.getPerspectiveTransform(box.astype(np.float32), dst_pts)

        # 执行透视变换
        warped = cv2.warpPerspective(cv_image, M, (width, height))
        if warped.shape[1] > warped.shape[0]:
            # 顺时针旋转90度
            warped = np.rot90(warped, -1)
        cropped_images.append(warped)

    return cropped_images


# @staticmethod
def jaccard_similarity(str1, str2):
    """
    计算两个字符串的Jaccard相似度
    Args:
            str1: 字符串1
            str2: 字符串2
    Returns:
            Jaccard相似度
    """
    set1 = set(str1)
    set2 = set(str2)
    # 计算交集大小
    intersection_size = len(set1.intersection(set2))

    # 计算并集大小
    union_size = len(set1.union(set2))

    # 计算Jaccard相似度
    return intersection_size / union_size


# @staticmethod
def merge_boxes(box1, box2):
    """
    合并两个矩形框
    Args:
            box1: 矩形框1
            box2: 矩形框2
    Returns:
            合并后的矩形框
    """
    # 确保输入是NumPy数组
    box1 = np.array(box1)
    box2 = np.array(box2)

    # 使用np.minimum和np.maximum来处理NumPy数组
    return np.array(
        [
            np.minimum(box1[0], box2[0]),
            np.minimum(box1[1], box2[1]),
            np.maximum(box1[2], box2[2]),
            np.maximum(box1[3], box2[3]),
        ]
    )


# @staticmethod
def get_intersection_area(cv_image, area1, area2):
    """
    计算两个区域的交集区域
    Args:
            cv_image: 图像
            area1: 第一个区域的坐标点 (numpy array)
            area2: 第二个区域的坐标点 (numpy array)
    Returns:
            交集区域的坐标点
    """
    h1, w1 = cv_image.shape[:2]

    # 创建掩码图像
    mask1 = np.zeros((h1, w1), dtype=np.uint8)
    mask2 = np.zeros((h1, w1), dtype=np.uint8)

    # 在掩码上绘制区域
    # 这里面存在着bug, 当areas 没有安装顺时针/逆时针排序的时候，或的mask就会出现“自交”或“蝴蝶结”的白色区域
    pts1 = np.array(area1, dtype=np.float32)
    center1 = pts1.mean(0)
    area1 = pts1[np.argsort(np.arctan2(pts1[:,1]-center1[1], pts1[:,0]-center1[0]))[::-1]]
    
    pts2 = np.array(area2, dtype=np.float32)
    center2 = pts2.mean(0)
    area2 = pts2[np.argsort(np.arctan2(pts2[:,1]-center2[1], pts2[:,0]-center2[0]))[::-1]]    
    
    
    
    cv2.fillPoly(mask1, [np.int32(area1)], 255)
    cv2.fillPoly(mask2, [np.int32(area2)], 255)

    # 计算交集
    intersection_mask = cv2.bitwise_and(mask1, mask2)

    # 找到非零点的坐标
    non_zero = cv2.findNonZero(intersection_mask)

    if non_zero is None:
        return None

    # 计算最小外接矩形
    x, y, w, h = cv2.boundingRect(non_zero)

    # 返回矩形的四个角点坐标
    return np.float32([[x, y], [x, y + h], [x + w, y + h], [x + w, y]]).reshape(-1, 2)


# @staticmethod
def transform_points_to_source(points_in_B, H):
    """
    将图像B中的点坐标变换回图像A中的对应坐标
    Args:
            points_in_B: 图像B中的点坐标，形状为 (N, 1, 2) 的numpy数组
            H: 从图像A到图像B的单应性矩阵
    Returns:
            points_in_A: 图像A中的对应点坐标，形状为 (N, 2)
    """
    # 计算单应性矩阵的逆矩阵
    H_inv = np.linalg.inv(H)

    # 将点转换为齐次坐标
    points_homogeneous = np.ones((points_in_B.shape[0], 3))
    points_homogeneous[:, :2] = points_in_B.reshape(-1, 2)

    # 应用变换
    transformed_points = np.dot(H_inv, points_homogeneous.T).T

    # 从齐次坐标转回欧几里得坐标
    points_in_A = transformed_points[:, :2] / transformed_points[:, 2:]

    # 返回形状为 (N, 2) 的数组
    return points_in_A


# @staticmethod
def find_key(dict, value):
    """
    从字典中查找键值对
    """
    for key, val in dict.items():
        if val == value:
            return key


# @staticmethod
def get_box_height(box):
    """
    计算书脊框的高度
    Args:
        box: 书脊框坐标点，形状为 (N, 2) 的numpy数组
    Returns:
        height: 书脊框的高度
    """
    # 获取矩形的四个顶点
    points = np.array(box).reshape(-1, 2)

    # 计算矩形的各边长度
    distances = []
    for i in range(4):
        next_i = (i + 1) % 4
        dist = np.linalg.norm(points[i] - points[next_i])
        distances.append(dist)

    # 矩形的高度是较短的那对平行边的长度
    # 矩形的四条边，相对的两条边应该近似相等
    # 我们把四条边排序，0和2是一对平行边，1和3是一对平行边
    distances.sort()

    # 返回较长的那一对平行边的平均长度作为高度
    return (distances[2] + distances[3]) / 2


# @staticmethod
def get_box_width(box):
    """
    计算书脊框的宽度
    Args:
        box: 书脊框坐标点，形状为 (N, 2) 的numpy数组
    Returns:
        width: 书脊框的宽度
    """
    # 获取矩形的四个顶点
    points = np.array(box).reshape(-1, 2)

    # 计算矩形的各边长度
    distances = []
    for i in range(4):
        next_i = (i + 1) % 4
        dist = np.linalg.norm(points[i] - points[next_i])
        distances.append(dist)

    # 矩形的宽度是较短的那对平行边的长度
    # 排序后，0和2是一对平行边，1和3是一对平行边
    distances.sort()

    # 返回较短的那一对平行边的平均长度作为宽度
    return (distances[0] + distances[1]) / 2


# @staticmethod
def sort_corners(box: np.ndarray) -> np.ndarray:
    """
    对书脊框的四个顶点进行排序
    Args:
        box: 书脊框坐标点，形状为 (4, 2) 的numpy数组
    Returns:
        sorted_box: 排序后的书脊框坐标点，顺序为左上，右上，右下，左下
    """
    # 确保输入是numpy数组并且形状正确
    box = np.array(box).reshape(4, 2)

    # 计算中心点
    center = np.mean(box, axis=0)

    # 计算各边长度，判断是竖直姿态还是水平姿态
    # 首先计算四边形的各边长度
    distances = []
    for i in range(4):
        next_i = (i + 1) % 4
        dist = np.linalg.norm(box[i] - box[next_i])
        distances.append(dist)

    # 排序边长
    sorted_distances = sorted(distances)

    # 判断是竖直姿态还是水平姿态
    # 如果最长边的方向偏向垂直，则认为是竖直姿态
    # 否则认为是水平姿态

    # 先找出最长的边
    longest_edge_idx = distances.index(max(distances))
    # 计算最长边的两个端点
    pt1 = box[longest_edge_idx]
    pt2 = box[(longest_edge_idx + 1) % 4]
    # 计算该边的倾角（与水平线的夹角）
    angle_rad = np.arctan2(pt2[1] - pt1[1], pt2[0] - pt1[0])
    angle_deg = np.degrees(angle_rad)

    # 判断姿态（垂直或水平）
    is_vertical = abs(angle_deg) > 45 and abs(angle_deg) < 135

    logger.debug(
        f"最长边角度: {angle_deg:.2f}度, 判定为{'竖直' if is_vertical else '水平'}姿态"
    )

    # 根据姿态不同进行排序
    # 先计算每个点相对于中心点的角度
    angles = []
    for pt in box:
        angle = np.arctan2(pt[1] - center[1], pt[0] - center[0])
        angles.append(angle)

    # 如果是竖直姿态，按照左上，右上，右下，左下排序
    if is_vertical:
        # 按照角度排序，从左上角开始逆时针
        sorted_idx = np.argsort(angles)
        # 调整起始点，使第一个点为左上角
        while angles[sorted_idx[0]] > -np.pi / 2 or angles[sorted_idx[0]] < -np.pi:
            sorted_idx = np.roll(sorted_idx, 1)

        sorted_box = box[sorted_idx]
        logger.debug(f"竖直姿态排序后的四个角点: {sorted_box}")
    else:
        # 如果是水平姿态，按照上左，上右，下右，下左排序
        # 需要旋转90度的调整，使其符合透视变换矩阵的期望
        # 按照角度排序，从上左角开始逆时针
        sorted_idx = np.argsort(angles)
        # 调整起始点，使第一个点为上左角（相当于竖直姿态旋转90度后的左上角）
        while angles[sorted_idx[0]] > 0 or angles[sorted_idx[0]] < -np.pi / 2:
            sorted_idx = np.roll(sorted_idx, 1)

        sorted_box = box[sorted_idx]
        logger.debug(f"水平姿态排序后的四个角点: {sorted_box}")

    return sorted_box


# @staticmethod
def get_clockwise_box(boxes):
    points = sorted(boxes, key=lambda x: x[0])
    if points[1][1] > points[0][1]:
        index_1 = 0
        index_4 = 1
    else:
        index_1 = 1
        index_4 = 0
    if points[3][1] > points[2][1]:
        index_2 = 2
        index_3 = 3
    else:
        index_2 = 3
        index_3 = 2

    box = [points[index_1], points[index_2], points[index_3], points[index_4]]
    return box




from collections import Counter

# def get_strlist_iou(a, b):
#     """
#     求2个字符串列表的交集元素的数量

#     """
#     a = list(a.values())
#     b = list(b.values())
    
#     ca, cb = Counter(a), Counter(b)
#     # 交集元素 & 对应数量
#     intersection_counts = {k: (ca[k], cb[k]) for k in ca.keys() & cb.keys()} 
#     print(f"intersection_counts:{intersection_counts}")

#     res = {key:sum(value) for key, value in intersection_counts.items()}
#     if res == {}:
#         return None
#     return max(res, key=res.get)
def get_strlist_iou(a, b):
    a = list(a.values())
    b = list(b.values())
    ca, cb = Counter(a), Counter(b)

    # 先拿到交集，再按 a 的原始顺序过滤，从而保证顺序稳定
    seen = set(cb)        # 只看 b 中存在的
    intersection_counts = [(k, ca[k], cb[k])
                           for k in a
                           if k in seen]

    print("intersection_counts:", intersection_counts)   # 顺序固定
    if not intersection_counts:
        return None

    # 按出现次数之和取最大值
    return max(intersection_counts, key=lambda x: x[1] + x[2])[0]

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
    
    @staticmethod
    def mask_useless_zone(results,shelfcode,cv_image_raw,layer_no, SplitLayer_,fill_color=(0,0,255),alpha=0.35,yolo_draw_line=True):
        cv_image_raw_copy = cv_image_raw.copy()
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
        if len(results) == 0 or layer_no in ['03','04','05','06']:  # 05,06层的二维码不易扫到:
            # 如果没有扫到二维码，则进行图像分割，判断是上架还是下架
            pil_img = Image.fromarray(cv2.cvtColor(cv_image_raw_copy, cv2.COLOR_BGR2RGB))
            line_l, line_cls_l = SplitLayer_.predict(pil_img=pil_img)
            
            line_l_shelf = [line for line,cls in zip(line_l,line_cls_l) if cls == 'shelf']
            line_l_column = [line for line,cls in zip(line_l,line_cls_l) if cls == 'column']
            if len(line_l_column) > 0:
                cv_im_h, cv_im_w = cv_image_raw_copy.shape[:2]
                for line in line_l_column:
                    point0, point1 = line
                    point0_x, point0_y = point0
                    point1_x, point1_y = point1
                    if point0_y > point1_y:  # 比较2点的x坐标，确保pt0为左点， pt1为右点
                        point0, point1 = point1, point0
                    if point0[0] > cv_im_w//2:
                        cv_image_raw = tint_line_side(cv_image_raw, point0, point1, color_bgr=fill_color, alpha=alpha,side='right')
                    else:
                        cv_image_raw = tint_line_side(cv_image_raw, point0, point1, color_bgr=fill_color, alpha=alpha,side="left")
                
                    if yolo_draw_line:
                        cv2.line(cv_image_raw, tuple(map(int,point0)), tuple(map(int,point1)), (0, 255, 0), 3)
                


            if len(line_l_shelf) > 0:
                if yolo_draw_line:
                    for line in line_l_shelf:
                         cv2.line(cv_image_raw, tuple(map(int,line[0])), tuple(map(int,line[1])), (0, 255, 0), 3)

                line_num = len(line_l_shelf)
                if line_num == 1 :  # -------------- > 只检测到一条线，就将该线的下方区域 涂色 ***
                    pt0, pt1 = line_l_shelf[0][0], line_l_shelf[0][1]
                    if pt0[0] > pt1[0]:  # 比较2点的x坐标，确保pt0为左点， pt1为右点
                         pt0, pt1 = pt1, pt0
                    cv_image_raw = tint_line_side(cv_image_raw, pt0, pt1, color_bgr=fill_color, alpha=alpha,side="below")
                elif line_num == 2:
                    pt0,  pt1 = line_l_shelf[0][0], line_l_shelf[0][1]
                    pt0_1, pt1_1 = line_l_shelf[1][0], line_l_shelf[1][1]
                    line1 = line_length_raw(pt0, pt1)
                    line2 = line_length_raw(pt0_1, pt1_1)
                    if abs(line1 - line2) < max(line1, line2) * 0.5: # -------------> 2直线差不多长 ， 就将2条线之外的区域涂色 ***
                        pt0,  pt1 = line_l_shelf[0][0], line_l_shelf[0][1]
                        pt0_1, pt1_1 = line_l_shelf[1][0], line_l_shelf[1][1]
                        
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
                    
                    else:  # -------------------- > 2条线长度相差很大， 就将长线下面的区域 涂色 ***
                        if line1 >= line2:
                            pt0, pt1 = pt0, pt1                
                        else:
                            pt0, pt1 = pt0_1, pt1_1
                        if pt0[0] > pt1[0]:  # 比较2点的x坐标，确保pt0为左点， pt1为右点
                            pt0, pt1 = pt1, pt0
                        cv_image_raw = tint_line_side(cv_image_raw, pt0, pt1, color_bgr=fill_color, alpha=alpha,side="below")
                elif line_num == 3:
                    if layer_no in ["03","04","05","06"]:     # -------------> 3条线，就去前2长度的线，将2条线之外的区域涂色 ***                   
                        line_l_shelf =sorted(line_l_shelf, key=lambda x: line_length_raw(x[0], x[1]))[1:]
                        pt0,  pt1 = line_l_shelf[0][0], line_l_shelf[0][1]
                        pt0_1, pt1_1 = line_l_shelf[1][0], line_l_shelf[1][1]
                        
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
        return cv_image_raw 
            
    
class SplitLayer:
    def __init__(self, model_path="shelf_best.pt",classes=['shelf','column']):
        try:
            self.classes = classes
            self.model = YOLOSeg(model_path,
                                classes=classes,
                                conf=0.25,
                                iou=0.7,
                                imgsz=640,
                                )
        except Exception as e:
            print(f"加载模型时发生错误：{e}")
            print("请确保您有一个有效的模型文件路径，例如 'shelf_best.pt'")
            return 
        
    def predict(self, img_path='',pil_img=None, is_show=False):
        if pil_img is not None:
            image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        else:
            image = cv2.imread(img_path)
        results = self.model(image)
        print(f"results: {results}")

        line_l = []
        line_cls = []
        for result in results:
            detect_zones = result.masks # [h,w]
            # detect_classes = result.names
            detect_class_id = result.boxes[:,-1] # # N, 6 (x1, y1, x2, y2, conf, cls_id)
            for index in range(detect_zones.shape[0]):
                detect_zone = detect_zones[index].astype(np.uint8)  # ======> 分割的区域
                detect_class_name = self.classes[int(detect_class_id[index])]  # ====================> 分割的类别   
                print(f"---类别--->：{detect_class_name}")
                contours, _ = cv2.findContours(detect_zone*255,
                                    cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
                largest = max(contours, key=cv2.contourArea)
                rect = cv2.minAreaRect(largest)
                box  = cv2.boxPoints(rect)     # 4 个角点
                box  = np.int32(box)
                edges = [np.linalg.norm(box[i] - box[(i+1) % 4]) for i in range(4)]
                longest_edge_idx = np.argmax(edges)
                p1, p2 = box[longest_edge_idx].tolist(), box[(longest_edge_idx+1) % 4].tolist()
                # draw.line([tuple(p1), tuple(p2)], fill='red', width=3)
                line = [tuple(p1), tuple(p2)]
                line_l.append(line)  
                line_cls.append(detect_class_name)
        if is_show: self.show(image, line_l, line_cls)
        return line_l, line_cls   
    
    def show(self, cv_img, line_l, line_cls):
        for line, cls in zip(line_l,line_cls):
            if cls == 'shelf':
                cv2.line(cv_img, line[0], line[1], (0, 255, 0), 3)
            elif cls == 'column':
                cv2.line(cv_img, line[0], line[1], (0, 0, 255), 3)

        window_name ='Image Window'  
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # 使用NORMAL标志允许调整窗口大小  
        cv2.resizeWindow(window_name, 2000, 1080)  # 设置窗口的初始宽度和高度  
        cv2.imshow(window_name,cv_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        

class SplitLayer_old:
    def __init__(self, model_path="shelf_best.pt"):
        try:
            self.model = YOLOSeg(model_path,
                                classes=['shelf'],
                                conf=0.25,
                                iou=0.7,
                                imgsz=640,
                                )
        except Exception as e:
            print(f"加载模型时发生错误：{e}")
            print("请确保您有一个有效的模型文件路径，例如 'shelf_best.pt'")
            return 
        
    def predict(self, img_path='', pil_img=None, is_show=False):
        if pil_img is not None:
            # image = pil_img
            image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        else:
            image = cv2.imread(img_path)
        results = self.model(image)
        line_l = []
        try:
            for result in results:
                detect_zones = result.masks # [h,w]
                for index in range(detect_zones.shape[0]):
                    detect_zone = detect_zones[index].astype(np.uint8)

                    contours, _ = cv2.findContours(detect_zone*255,
                                        cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
                    largest = max(contours, key=cv2.contourArea)
                    rect = cv2.minAreaRect(largest)
                    box  = cv2.boxPoints(rect)     # 4 个角点
                    box  = np.int32(box)
                    edges = [np.linalg.norm(box[i] - box[(i+1) % 4]) for i in range(4)]
                    longest_edge_idx = np.argmax(edges)
                    p1, p2 = box[longest_edge_idx].tolist(), box[(longest_edge_idx+1) % 4].tolist()
                    # draw.line([tuple(p1), tuple(p2)], fill='red', width=3)
                    line = [tuple(p1), tuple(p2)]
                    line_l.append(line)  
        except Exception as e:
            print(f"处理图像时发生错误：{e}")
        if is_show: self.show(image, line_l)
        return line_l   
    
    def show(self, cv_img, line_l):
        for line in line_l:
            cv2.line(cv_img, line[0], line[1], (255, 0, 0), 3)
        window_name ='Image Window'  
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # 使用NORMAL标志允许调整窗口大小  
        cv2.resizeWindow(window_name, 2000, 1080)  # 设置窗口的初始宽度和高度  
        cv2.imshow(window_name,cv_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# class SplitLayer:
#     def __init__(self, model_path="shelf_best.pt"):
#         self.model = YOLO(model_path).to('cpu')
#         self.model.eval()
        
#     def read_pil_img(self,img_path):
#         cv_img = np.fromfile(img_path, dtype=np.uint8)
#         cv_img = cv2.imdecode(cv_img, cv2.IMREAD_COLOR)

#         rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
#         pil_img = Image.fromarray(rgb_image)
#         return pil_img
    
#     def predict(self, detail_path=None, pil_img=None, isShow=False):
#         if pil_img is None:
#             pil_img = self.read_pil_img(detail_path)
#         draw = ImageDraw.Draw(pil_img)

#         results = self.model.predict(pil_img)  # predict on an image
#         line_l, _ = self.analyze(results, draw)
#         if line_l is None:
#             print(f"{detail_path} has no boxes")
#             return line_l
#         if isShow:
#             self.show(pil_img)
#         return line_l

#     def analyze(self, results, draw):
#         if results[0].masks == None:
#             return None, draw
#         all_mask_polys = [i for i in results[0].masks.xy]  
#         line_l = []
#         for mask_poly in enumerate(all_mask_polys):
#             rect = cv2.minAreaRect(mask_poly[-1])    # ((cx,cy), (w,h), angle)
#             box  = cv2.boxPoints(rect)     # 4 个角点
#             box  = np.int0(box)
#             edges = [np.linalg.norm(box[i] - box[(i+1) % 4]) for i in range(4)]
#             longest_edge_idx = np.argmax(edges)
#             p1, p2 = box[longest_edge_idx].tolist(), box[(longest_edge_idx+1) % 4].tolist()
#             draw.line([tuple(p1), tuple(p2)], fill='red', width=3)
#             line = [tuple(p1), tuple(p2)]
#             line_l.append(line)
#         return line_l, draw


def line_length_raw(pt1, pt2):
    dx = pt2[0] - pt1[0]
    dy = pt2[1] - pt1[1]
    return (dx ** 2 + dy ** 2) ** 0.5




# class SplitLayer:
    
#     @staticmethod
#     def split_layers(coords, eps=None):
#         """
#         coords: (N,2) ndarray, 每行 [x,y] 左上角
#         返回值: list[ndarray]，每层一个数组
#         """
#         if len(coords) < 2:            # 只有 0 或 1 个点就按 1 层
#             return [coords]

#         y = coords[:, 1].reshape(-1, 1)

#         # 自适应 eps：相邻条码 y 差的 75% 分位数
#         if eps is None:
#             y_sorted = np.sort(y.ravel())         
#             gaps = y_sorted[1:] - y_sorted[:-1]
#             eps = np.percentile(gaps, 75) * 1.5  # 经验值
#             eps = max(eps, 120)                   # 150 过大 （所有点变成一个簇）
#                                                  # 80 过小  （变成了很多簇）
#                                                    # 100 过小

#         labels = DBSCAN(eps=eps, min_samples=2).fit_predict(y)

#         layers = []
#         for lb in sorted(set(labels)):
#             if lb == -1:              # 噪声直接跳过
#                 continue
#             layers.append(coords[labels == lb])
#         # 按层中心 y 排序，让 layer[0] 永远是最上层
#         layers.sort(key=lambda arr: arr[:, 1].mean())
#         return layers
#     @staticmethod
#     def show(img, layers):
#         color = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
#         for idx, layer_pts in enumerate(layers):
#             # 3.1 拟合直线
#             # X = layer_pts[:, 0].reshape(-1, 1)
#             # y_l = layer_pts[:, 1]
#             # reg = LinearRegression().fit(X, y_l)
#             # k, b = reg.coef_[0], reg.intercept_

#             # 3.2 画直线（延伸到整幅图宽，可自行改）
#             # x_line = np.array([layer_pts[:, 0].min() - 50, layer_pts[:, 0].max() + 50])
#             for point1, point2 in zip(layer_pts[:-1], layer_pts[1:]):
#                 cv2.line(img, (int(point1[0]), int(point1[1])), (int(point2[0]), int(point2[1])), color[idx], 2)
#         return img   
