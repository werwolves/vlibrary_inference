# deprecated
import logging
import re
from sklearn.covariance import EllipticEnvelope
import cv2
import numpy as np
import requests
import zxingcpp
from app import global_var, oss_init
import os
# from app import oss_init
import time
from app import model_init
from PIL import Image
# from app.tools import common
import Levenshtein

logger = logging.getLogger()

# def ocr_process(paramsFromRobot):
#     shelfCode = paramsFromRobot.shelfCode
#     layer = paramsFromRobot.layer
#     uniqueId = paramsFromRobot.uniqueId
#     start_time = time.time()
#     taskList = []
#     image_dict = {}
#     book_exist_area_dict = {}
#     for index, pictureVO in enumerate(paramsFromRobot.pictureVOs):
#         cv_image_raw = oss_init.oss.get_picture_from_oss(pictureVO.url)
#         cv_image_raw = cv2.rotate(cv_image_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
#         # cv_image_raw = cv2.flip(cv_image_raw, -1)
#         cut_height = global_var.globalVar.getCutHeight(layer)
#         if cut_height != cv_image_raw.shape[0]:
#             cv_image_raw[cut_height:2160, 0:3840] = (0, 0, 0)
#         image_dict[str(index)] = cv_image_raw
#     # ShelfLocInfer
#     # 先求出书架中存在书的区域
#     for index, cv_image in image_dict.items():
#         book_exist_area_dict[str(index)] = get_overlap_area(cv_image, cv_image)
# get_overlap_area(cv_image_raw, cv_image_raw)
# 再求出图片中的非重叠区域
# 将二者取交集进行后续推理运算


# BookspineInfer
def calculate_height_and_angle(book_spine_box):
    # 计算矩形框的旋转角度和高度
    rect = cv2.minAreaRect(book_spine_box)
    width, height = rect[1]
    angle = rect[2]

    # 如果宽度大于高度，则交换宽度和高度，并调整角度
    if width > height:
        width, height = height, width
        angle -= 90

    # 确保角度在 -45 到 45 度之间
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90

    return height, angle


def filter_book_spine_boxes(book_spine_boxs, height_threshold_factor=0.5, angle_threshold=15):
    """
    过滤异常的书脊框
    Args:
        book_spine_boxs: 书脊框列表
        height_threshold_factor: 高度阈值因子，低于平均高度*该因子的框会被过滤
        angle_threshold: 角度阈值，与平均角度差异超过该值的框会被过滤
    Returns:
        filtered_book_spine_boxs: 过滤后的书脊框列表
    """
    if not book_spine_boxs:
        return []

    heights = []
    angles = []

    # 计算每个矩形框的高度和角度
    for box in book_spine_boxs:
        rect = cv2.minAreaRect(box)
        w, h = rect[1]
        angle = rect[2]

        # 标准化高度和宽度
        if w > h:
            w, h = h, w
            angle += 90

        # 标准化角度到 [-45, 45]
        while angle > 45:
            angle -= 90
        while angle < -45:
            angle += 90

        heights.append(h)
        angles.append(angle)

    # 使用中位数而不是平均值，对异常值更鲁棒
    median_height = np.median(heights)
    median_angle = np.median(angles)

    # 计算高度和角度的标准差
    height_std = np.std(heights)
    angle_std = np.std(angles)

    filtered_book_spine_boxs = []
    for box, height, angle in zip(book_spine_boxs, heights, angles):
        # 使用更严格的过滤条件
        height_valid = (height > median_height * height_threshold_factor and
                        abs(height - median_height) < 3 * height_std)
        angle_valid = abs(angle - median_angle) < min(angle_threshold, 2 * angle_std)

        if height_valid and angle_valid:
            filtered_book_spine_boxs.append(box)

    return filtered_book_spine_boxs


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
        if m.distance < 0.9 * n.distance:
            good_matches.append(m)

    # 至少需要4个匹配点计算单应性矩阵
    if len(good_matches) >= 4:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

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
        return_array = np.array(([[[0, 0]],
                                  [[0, 2160]],
                                  [[3840, 2160]],
                                  [[3840, 0]]]), dtype=np.int32)
        return_array[2, 0, 0] = projected_corners[2, 0, 0]
        return_array[3, 0, 0] = projected_corners[3, 0, 0]
        return return_array, H
    else:
        print("Not enough matches found.")
        cv2.imwrite("error1.jpg", cv_image1_for_overlap)
        cv2.imwrite("error2.jpg", cv_image2_for_overlap)
        return None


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
    return np.float32([[x, y], [x, y + h], [x + w, y + h], [x + w, y]]).reshape(-1, 1, 2), trans_matrix


def get_intersection_area(cv_image, area1, area2):
    """
    计算两个区域的交集区域
    Args:
        cv_image1: 图像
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


def infer_book_spine_new(cv_image):
    # TODO: 接入新的模型
    book_spine_boxs = []
    dt_boxes, _ = model_init.models.BookSpine_new_model(cv_image)
    for dt_box in dt_boxes:
        bbox = np.array(dt_box, np.int32)
        rect = cv2.minAreaRect(bbox)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        src_pts = box.astype("float32")
        book_spine_boxs.append(src_pts)
    return book_spine_boxs
    # return filter_book_spine_boxes(book_spine_boxs)


def infer_book_spine(cv_image):
    book_spine_boxs = []
    book_spine_boxs_return = []
    book_loc_infoes = model_init.models.BookSpine_model.predict(cv_image)
    shelf_image_copy = cv_image.copy()
    book_images = []
    book_loc_infoes = sorted(book_loc_infoes, key=lambda x: x["bbox"][0][0])
    for book_loc_info in book_loc_infoes:
        bbox = np.array(book_loc_info["bbox"], np.int32)
        if 0 == bbox.sum():
            continue
        # score = loc_info["score"]
        line_color = (0, 0, 255)
        line_width = 4
        bbox = common.Tool.polygon_shrink(bbox, 0.9)
        cv2.polylines(shelf_image_copy, [bbox], True, (0, 255, 0), 3)
        # cropped = common.Tool.crop_book(shelf_image, bbox)
        # 获取旋转的边界框
        rect = cv2.minAreaRect(bbox)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        # 绘制旋转的边界框

        # cv2.drawContours(image, [box], 0, (0, 0, 255), 2)
        # 计算旋转矩形的变换矩阵
        width = int(rect[1][0])
        height = int(rect[1][1])
        if height > width:
            # logger.info("shuzhede")
            height += 100
        else:
            # logger.info("henzhede")
            width += 100
        src_pts = box.astype("float32")
        book_spine_boxs.append(src_pts)
        dst_pts = np.array([[0, height - 1],
                            [0, 0],
                            [width - 1, 0],
                            [width - 1, height - 1]], dtype="float32")
    # 排除检测框中的异常值
    return book_spine_boxs
    # return filter_book_spine_boxes(book_spine_boxs)


def is_within_unique_area(book_spine_box, unique_area):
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
    cv2.fillPoly(mask1, [np.int32(book_spine_box_shifted)], 255)
    cv2.fillPoly(mask2, [np.int32(unique_area_shifted)], 255)

    # 计算交集和并集
    intersection = cv2.bitwise_and(mask1, mask2)
    book_spine_area = cv2.countNonZero(mask1)
    intersection_area = cv2.countNonZero(intersection)

    # 根据重叠比例判断位置关系
    if intersection_area == 0:
        return 0  # 完全不在区域内
    elif intersection_area >= book_spine_area * 0.95:  # 允许5%的误差
        return 2  # 完全在区域内
    else:
        return 1  # 部分在区域内


def get_rectangle_corners(top_left, bottom_right):
    x1, y1 = top_left
    x2, y2 = bottom_right
    corners = [
        (x1, y1),  # 左上角
        (x2, y1),  # 右上角
        (x1, y2),  # 左下角
        (x2, y2)  # 右下角
    ]
    return corners

def infer_shelf_loc_old(rank, cv_image):
    pil_img = Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
    _, shelf_loc_infoes = model_init.models.ShelfLoc_model.detect_image(pil_img)
    shelf_loc_infoes = common.Tool.polygon_shrink(shelf_loc_infoes, 0.8)
    rect = cv2.minAreaRect(shelf_loc_infoes)
    box = cv2.boxPoints(rect)
    box = np.int32(box)
    return box

def infer_shelf_loc(rank, cv_image):
    pil_img = Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
    results = model_init.models.ShelfLoc_yolo_model.predict(pil_img)
    boxes = [result.boxes.xyxy.cpu().numpy() for result in results]
    print(rank, boxes)
    if rank == 0 or rank == "0":
        # 找到左上角角点最靠右的边界框
        boxes = np.concatenate(boxes, axis=0)
        if boxes.size > 0:
            boxes = boxes[boxes[:, 0].argmax()]
    elif rank == 2 or rank == "2":
        # 找到左上角角点最靠左的边界框
        boxes = np.concatenate(boxes, axis=0)
        if boxes.size > 0:
            boxes = boxes[boxes[:, 0].argmin()]
    else:
        boxes = np.concatenate(boxes, axis=0)
        if boxes.size > 0:
            boxes = boxes[boxes[:, 0].argmax()]
    return get_rectangle_corners([boxes[0], boxes[1]], [boxes[2], boxes[3]])


def get_box_center_x(box):
    """获取书脊框的中心x坐标"""
    return np.mean(box[:, 0])


def match_boundary_spines(book_spine_boxs1, book_spine_boxs2, overlap_area1, overlap_area2):
    """
    匹配两张图片边界处的书脊框
    Args:
        book_spine_boxs1: 第一张图的书脊框列表
        book_spine_boxs2: 第二张图的书脊框列表
        overlap_area1: 第一张图中的重叠区域
        overlap_area2: 第二张图中的重叠区域
    Returns:
        merged_boxes: 合并后的书脊框列表
    """
    matched_pairs = []

    # 获取重叠区域的边界
    x1_min = np.min(overlap_area1[:, :, 0])
    x1_max = np.max(overlap_area1[:, :, 0])
    x2_min = np.min(overlap_area2[:, :, 0])
    x2_max = np.max(overlap_area2[:, :, 0])

    # 找出边界区域的书脊框
    boundary_boxes1 = [box for box in book_spine_boxs1 if x1_min <= get_box_center_x(box) <= x1_max]
    boundary_boxes2 = [box for box in book_spine_boxs2 if x2_min <= get_box_center_x(box) <= x2_max]

    # 匹配重叠区域的书脊框
    for box1 in boundary_boxes1:
        center1 = get_box_center_x(box1)
        height1 = np.max(box1[:, 1]) - np.min(box1[:, 1])

        best_match = None
        min_diff = float('inf')

        for box2 in boundary_boxes2:
            center2 = get_box_center_x(box2)
            height2 = np.max(box2[:, 1]) - np.min(box2[:, 1])

            # 计算中心点距离和高度差异
            center_diff = abs(center2 - center1)
            height_diff = abs(height2 - height1) / max(height1, height2)

            if center_diff < min_diff and height_diff < 0.2:  # 允许20%的高度差异
                min_diff = center_diff
                best_match = box2

        if best_match is not None and min_diff < 50:  # 允许50像素的中心点偏差
            matched_pairs.append((box1, best_match))

    # 选择更完整的书脊框
    selected_boxes = []
    for box1, box2 in matched_pairs:
        # 计算两个框的完整度（可以基于面积或高度）
        completeness1 = np.max(box1[:, 1]) - np.min(box1[:, 1])
        completeness2 = np.max(box2[:, 1]) - np.min(box2[:, 1])
        selected_boxes.append(box1 if completeness1 > completeness2 else box2)

    return selected_boxes


def merge_and_sort_spines(image_list, book_spine_boxs_list, overlap_areas):
    """
    合并并排序所有书脊框
    Args:
        image_list: 图片列表
        book_spine_boxs_list: 每张图片的书脊框列表
        overlap_areas: 重叠区域列表
    Returns:
        sorted_boxes: 排序后的书脊框列表
    """
    all_boxes = []

    # 处理第一张图片
    all_boxes.extend(book_spine_boxs_list[0])

    # 处理后续图片
    for i in range(1, len(image_list)):
        # 匹配边界书脊
        matched_boxes = match_boundary_spines(
            book_spine_boxs_list[i - 1],
            book_spine_boxs_list[i],
            overlap_areas[i - 1],
            overlap_areas[i]
        )

        # 添加非重叠区域的书脊框
        for box in book_spine_boxs_list[i]:
            if box not in matched_boxes:
                all_boxes.append(box)

    # 按照中心点x坐标排序
    sorted_boxes = sorted(all_boxes, key=get_box_center_x)
    return sorted_boxes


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


def crop_book_spine(cv_image, book_spine_box_list):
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
        # 缩小边界框以去除边缘噪声
        crop_box = common.Tool.polygon_shrink(book_spine_box, 0.9)

        # 计算最小外接矩形
        rect = cv2.minAreaRect(crop_box)
        box = cv2.boxPoints(rect)
        box = np.int0(box)

        # 获取矩形的宽度和高度
        width = int(rect[1][0])
        height = int(rect[1][1])

        if height > width:
            height += 100
        else:
            width += 100

        # 定义透视变换的目标点
        dst_pts = np.array([[0, height - 1],
                            [0, 0],
                            [width - 1, 0],
                            [width - 1, height - 1]], dtype="float32")

        # 计算透视变换矩阵
        M = cv2.getPerspectiveTransform(box.astype(np.float32), dst_pts)

        # 执行透视变换
        warped = cv2.warpPerspective(cv_image, M, (width, height))
        if warped.shape[1] > warped.shape[0]:
            #顺时针旋转90度
            warped = np.rot90(warped, -1)
        # 将裁剪出的图像添加到列表中
        cropped_images.append(warped)

    return cropped_images


def get_spine_text(cv_image):
    result, elapse = model_init.models.OCR_model(cv_image)
    if result == None:
        return ""
    result = sorted(result, key=lambda x: x[0][0][0])
    concated = ""
    scores = np.array([[box[-1]] for box in result])
    if len(scores) < 2:
        concated = result[0][-2]
        return concated
    predictions = EllipticEnvelope().fit(scores).predict(scores)
    filtered_result = []
    # for index,item in enumerate(result):
    #     if predictions[index] == 1:
    #         filtered_result.append(item)
    # logger.info(result)
    if filtered_result is not None:
        for index, box in enumerate(result):
        #     if box[-1] > 0.7:
        #         concated += box[-2]
            if predictions[index] == 1 or box[-1] > 0.8:
                concated += box[-2]
            # concated += box[-2]
    # logger.info("result: " + concated.encode('utf-8').decode('utf-8').encode('gbk', 'ignore').decode('gbk'))
    # logger.info(elapse)
    return concated


def smart_resize(cv_image_list):
    processed = []
    max_height = 90
    max_width = 1800
    for cvImage in cv_image_list:
        # 逆时针旋转90度
        cvImage = cv2.rotate(cvImage, cv2.ROTATE_90_COUNTERCLOCKWISE)
        grey_image = np.zeros((max_height, max_width, 3), dtype=np.uint8)
        grey_image[:] = (125, 125, 125)
        new_height = max_height if max_height < cvImage.shape[1] else cvImage.shape[1]
        new_width = max_width if max_width < cvImage.shape[1] else cvImage.shape[1]
        new_image = cv2.resize(cvImage, (new_width, new_height))
        # roi = grey_image[0:new_height, 0:new_width]
        grey_image[0:new_height, 0:new_width] = new_image
        processed.append(grey_image)
    return processed

def ocr_res_filter(string):
    return re.sub(r'[a-zA-Z0-9]', '', string.replace("上海图书馆", ""))

def jaccard_similarity(set1, set2):
    # 转换为集合
    set1 = set(set1)
    set2 = set(set2)

    # 计算交集大小
    intersection_size = len(set1.intersection(set2))

    # 计算并集大小
    union_size = len(set1.union(set2))

    # 计算Jaccard相似度
    return intersection_size / union_size

def interface_ocr(paramsFromRobot):
    """
    处理OCR请求的接口函数
    Args:
        paramsFromRobot: 包含图片信息的请求参数
    Returns:
        book_spine_text_dict: 书脊文字识别结果字典
    """
    cv_image_dict = {}
    cv_image_list = []
    image_names_dict = {}
    image_names_list = []

    # 遍历图片列表
    for pictureVO in paramsFromRobot.pictureVOs:
        url = pictureVO.url

        # OSS存储的图片
        # cv_image = oss_init.oss.get_picture_from_oss(url)

        # 本地图片
        cv_image = cv2.imread(url)

        if cv_image is None:
            raise ValueError(f"无法读取图片: {url}")

        # 图像预处理：旋转90度
        # cv_image = cv2.rotate(cv_image, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # 如果需要裁剪高度
        cut_height = global_var.globalVar.getCutHeight(paramsFromRobot.layer)
        if cut_height != cv_image.shape[0]:
            cv_image[cut_height:2160, 0:3840] = (0, 0, 0)
        cv_image_dict[str(pictureVO.layerorder)] = cv_image
        # cv_image_list.append(cv_image)
        image_names_dict[str(pictureVO.layerorder)] = pictureVO.url[-18:-4]
    for i in range(len(cv_image_dict)):
        cv_image_list.append(cv_image_dict[str(i+1)])
        image_names_list.append(image_names_dict[str(i+1)])
    # 调用主处理函数
    book_spine_text_dict = main_process_ocr(cv_image_list,image_names_list)

    return book_spine_text_dict




def main_process_ocr(image_list,image_name_list):
    # 遍历test_pic文件夹读取test_pic下的三张图片
    logger.info("start main process")
    trans_matrix_dict = {}
    not_overlap_area_dict = {}
    shelfLocInfer_area_dict = {}
    unique_area_dict = {}
    # for file in os.listdir("/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic"):
    #     if file.endswith(".jpg"):
    #         print(file)
    #         cv_image = cv2.imread("/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic/" + file)
    #         image_list.append(cv_image)
    # # 保持图像list里的顺序是 01 02 03
    # image_list.reverse()
    # 遍历image_list中的图片，每张图与其后一张进行重叠区域运算
    logger.info("calculate overlap area")
    for i in range(len(image_list) - 1):
        # TODO: 此处有bug，注释掉这一行后会导致第三张图区域不对
        # overlap_area, _ = get_overlap_area(image_list[i], image_list[i + 1])
        # print(overlap_area)
        # 求出非重叠区域
        print(f"size:{len(image_list)}")
        not_overlap_area, trans_matrix = get_not_overlap_area(image_list[i], image_list[i + 1])
        trans_matrix_dict[str(i + 1)] = trans_matrix
        # print(not_overlap_area)
        not_overlap_area_dict[str(i + 1)] = not_overlap_area
    # 第一张图无重叠区域，结果为整张图片的四个角
    not_overlap_area_dict["0"] = np.float32([[0, 0], [0, 2160], [3840, 2160], [3840, 0]]).reshape(-1, 1, 2)
    # print(not_overlap_area_dict)
    # 绘制非重叠区域
    for i in range(len(image_list)-1):
        cv2.polylines(image_list[i+1], [np.int32(not_overlap_area_dict[str(i+1)])], True, (0, 255, 0), 3)
    #     cv2.imshow("not_overlap_area", image_list[i+1])
    #     cv2.waitKey(0)
    #     cv2.destroyAllWindows()
    # 书脊区域推理
    logger.info("infer shelf loc")
    for index, image in enumerate(image_list):
        shelfLocInfer_area_dict[str(index)] = infer_shelf_loc(index, image)
        cv2.polylines(image, [np.int32(shelfLocInfer_area_dict[str(index)])], True, (0, 255, 0), 3)
        # cv2.imshow("shelfLocInfer_area", image)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
    # print(shelfLocInfer_area_dict)
    # 求非重叠区域与书脊区域的交集
    # 此处有bug，这个写法是不对的
    logger.info("get intersection area")
    for index, image in enumerate(image_list):
        unique_area_dict[str(index)] = get_intersection_area(image, not_overlap_area_dict[str(index)],
                                                             shelfLocInfer_area_dict[str(index)])
        if unique_area_dict[str(index)] is None:
            logger.info("unique_area_dict[str(index)] is None")
            shelfLocInfer_area_dict[str(index)] = infer_shelf_loc_old(index, image)
            unique_area_dict[str(index)] = get_intersection_area(image, not_overlap_area_dict[str(index)],
                                                                 shelfLocInfer_area_dict[str(index)])
            continue
    for index, image in enumerate(image_list):
        if unique_area_dict[str(index)] is None:
            continue
        cv2.polylines(image, [np.int32(unique_area_dict[str(index)])], True, (0, 255, 0), 3)
        pass
    #     cv2.imshow("unique_area", image)
    #     cv2.waitKey(0)
    #     cv2.destroyAllWindows()
    # 对所有书脊进行分割
    # 并排除重复的书脊
    # TODO：此算法稍微改改好像还能用来查缺补漏，等后面有空再写
    logger.info("get book spine")
    book_spine_boxes_dict = {}
    for index, image in enumerate(image_list):
        book_spine_boxs = infer_book_spine_new(image)
        book_spine_boxes_dict[str(index)] = []
        for book_spine_box in book_spine_boxs:
            if is_within_unique_area(book_spine_box, unique_area_dict[str(index)]) in [1,2]:
                # cv2.polylines(image, [np.int32(book_spine_box)], True, (0, 255, 0), 3)
            #     book_spine_boxes_dict[str(index)].append(book_spine_box)
            # elif is_within_unique_area(book_spine_box, unique_area_dict[str(index)]) == 1:
                book_spine_boxes_dict[str(index)].append(book_spine_box)
                # cv2.polylines(image, [np.int32(book_spine_box)], True, (0, 0, 255), 3)
                if index > 0 and len(book_spine_boxes_dict.get(str(index - 1))) > 0:
                    points_in_A = transform_points_to_source(book_spine_box, trans_matrix_dict[str(index)])
                    cv2.polylines(image_list[index - 1], [np.int32(points_in_A)], True, (255, 0, 0), 3)
                    for book_spine_box_tmp in book_spine_boxes_dict[str(index - 1)]:
                        if (is_within_unique_area(book_spine_box_tmp, points_in_A) == 2
                                or is_within_unique_area(book_spine_box_tmp, points_in_A) == 1):
                            book_spine_boxes_dict[str(index - 1)] = [x for x in book_spine_boxes_dict[str(index - 1)] if
                                                                     not np.array_equal(x, book_spine_box_tmp)]
    # for index, image in enumerate(image_list):
    #     for book_spine_box in book_spine_boxes_dict[str(index)]:
    #         cv2.polylines(image, [np.int32(book_spine_box)], True, (0, 255, 0), 3)
    #     cv2.imwrite("/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic_res/book_spine_box_" + str(index) + ".jpg", image)
    #     cv2.imshow("book_spine_box", image)
    #     cv2.waitKey(0)
    #     cv2.destroyAllWindows()
    # 对每张图片中的书脊框进行排序
    for index in range(len(image_list)):
        if book_spine_boxes_dict[str(index)]:  # 确保列表不为空
            # 按照中心x坐标排序
            book_spine_boxes_dict[str(index)] = sorted(
                book_spine_boxes_dict[str(index)],
                key=get_box_center_x
            )
    # 可视化排序结果
    for index, image in enumerate(image_list):
        # 创建图像副本用于绘制
        vis_image = image.copy()
        # 绘制排序后的书脊框
        for i, book_spine_box in enumerate(book_spine_boxes_dict[str(index)]):
            # 使用不同颜色显示顺序
            color = (0, 255, 0)  # 绿色
            cv2.polylines(vis_image, [np.int32(book_spine_box)], True, color, 3)
            # 在框的左上角显示序号
            center_x = int(get_box_center_x(book_spine_box))
            top_y = int(np.min(book_spine_box[:, 1]))
            cv2.putText(vis_image, str(i+1), (center_x, top_y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imwrite(
            "/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic_res/book_spine_box_" + image_name_list[index] + ".jpg",
            vis_image)
    #     cv2.imshow(f"Sorted Book Spine Boxes - Image {index}", vis_image)
    #     cv2.waitKey(0)
    #     cv2.destroyAllWindows()

    # 对每张图片中的书脊进行裁剪
    all_cropped_spines = []
    for index in range(len(image_list)):
        if book_spine_boxes_dict[str(index)]:
            cropped_images = crop_book_spine(image_list[index], book_spine_boxes_dict[str(index)])
            all_cropped_spines.extend(cropped_images)

            # 保存裁剪结果（可选）
            # for i, cropped in enumerate(cropped_images):
            #     cv2.imwrite(f"/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic_res/spine_{index}_{i}.jpg", cropped)
    for index, croped_book_spine in enumerate(all_cropped_spines):
        cv2.imwrite(f"/Users/songtao/PycharmProjects/vlibrary_inference/app/test_pic_res/{image_name_list[0][0:-3]}_spine_{index}.jpg", croped_book_spine)
    # # 显示裁剪结果（可选）
    # for i, cropped in enumerate(all_cropped_spines):
    #     cv2.imshow(f"Cropped Spine {i}", cropped)
    #     cv2.waitKey(0)
    #     cv2.destroyAllWindows()
    book_spine_text_dict = {}
    all_cropped_spines = smart_resize(all_cropped_spines)
    for index, croped_book_spine in enumerate(all_cropped_spines):
        spine_text = get_spine_text(croped_book_spine)
        book_spine_text_dict[index] = spine_text
        # print(index, spine_text)
    book_barcode_dict = {}
    for index, spine_text in enumerate(book_spine_text_dict.values()):
        # print(index, spine_text)
        spine_text = ocr_res_filter(spine_text)
        text_f = model_init.models.faiss_model.feature_extractor(spine_text)
        distances, indexes = model_init.models.faiss_model.similar_search(vector_query=np.array([text_f]), top_k=20)
        indexes_list = indexes.tolist()
        dist_nearest = 0
        for item in indexes_list[0]:
            dist_l = jaccard_similarity(spine_text, item)
            if dist_l > dist_nearest:
                dist_nearest = dist_l
                book_barcode_dict[str(index)] = item
        if str(index) in book_barcode_dict:
            print(f"index:{index}, ocrResult:{spine_text}, paried Result:{book_barcode_dict[str(index)]}")
    return book_barcode_dict
