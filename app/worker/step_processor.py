import json
import logging
import os
from shapely.geometry import Polygon
import cv2
import numpy as np
import requests
from itertools import islice
#####################
import sys
import pathlib
import urllib.parse
__dir__ = pathlib.Path(os.path.abspath(__file__))
sys.path.append(str(__dir__))
sys.path.append(str(__dir__.parent.parent.parent))
print(f"sys.path: {sys.path}")
######################

# from app import oss_init
from app import global_var, oss_init, server_utils
from app.model_init import models
from app.pojo.params_from_robot import ParamsFromRobot,ParamsFromVideostream

# from app.tools import common

logger = logging.getLogger("uvicorn")


def pre_process_taskinfo(
    paramsFromRobot: ParamsFromRobot,
    isMock: bool = False,
) -> tuple[str, str, int, list[np.ndarray]]:
    uniqueId = paramsFromRobot.uniqueId
    shelfCode = paramsFromRobot.shelfCode
    layer = paramsFromRobot.layer
    cv_image_list = []
    pictureVOs = sorted(paramsFromRobot.pictureVOs, key=lambda x: x.layerorder)
    if isMock:
        for pictureVO in pictureVOs:
            cv_image = cv2.imread(pictureVO.url)
            cv_image_list.append(cv_image)
    else:
        for pictureVO in pictureVOs:
            cv_image = oss_init.oss.get_picture_from_oss(pictureVO.url)
            cv_image_list.append(cv_image)
    return uniqueId, shelfCode, layer, cv_image_list


def pre_vs_process_taskinfo(
    paramsFromRobotvs: ParamsFromVideostream,
    isMock: bool = False,
) -> tuple[str, str, int, list[np.ndarray]]:
    """ 视频流的任务信息预处理 """

    uniqueId = paramsFromRobotvs.uniqueId
    shelfCode = paramsFromRobotvs.shelfCode
    layer = paramsFromRobotvs.layer
    cv_image_list = []
    pictureVOs = sorted(paramsFromRobotvs.pictureVOs, key=lambda x: x.order)
    return_img_dict = {}
    if isMock:
        for index, pictureVO in enumerate(pictureVOs):
            cv_image = cv2.imread(pictureVO.url)
            # cv_image_list.append(cv_image)
            im_h, im_w= cv_image.shape[:2]
            if im_h > im_w:
                cv_image = cv2.rotate(cv_image, cv2.ROTATE_90_COUNTERCLOCKWISE) # 默认图像正向放置，逆时针旋转90°

            return_img_dict[str(index)] = cv_image

    else:
        for index, pictureVO in enumerate(pictureVOs):
            cv_image = oss_init.oss.get_picture_from_oss(pictureVO.url)
            # cv_image_list.append(cv_image)
            im_h, im_w= cv_image.shape[:2]
            if im_h > im_w:
                cv_image = cv2.rotate(cv_image, cv2.ROTATE_90_COUNTERCLOCKWISE) # 默认图像正向放置，逆时针旋转90°
            return_img_dict[str(index)] = cv_image

            
    return uniqueId, shelfCode, layer, return_img_dict


def rotate_image(image:np.ndarray, angle:int) -> np.ndarray:
    if angle == 0:
        return image
    elif angle == 90:
        return np.rot90(image, 1) # 需要逆时针旋转 90 °
    elif angle == 180:
        return np.rot90(image, 2) # 需要逆时针旋转 180 °
    elif angle == 270:
        return np.rot90(image, 3) # 需要逆时针旋转 270 °


def pre_process_cv_image(
    cv_image_list: list[np.ndarray],
    shelfCode: str,
    layer: int,
    needCut: bool = False,
    needRotate: bool = False,
) -> list[np.ndarray]:
    if needCut:
        cut_height = global_var.globalVar.getCutHeight(layer)
        for i in range(len(cv_image_list)):
            if cut_height != cv_image_list[i].shape[0]:
                cv_image_list[i][cut_height:2160, 0:3840] = (0, 0, 0)
    if needRotate:
        for i in range(len(cv_image_list)):
            angle = global_var.globalVar.get_layer_angle(layer)
            cv_image_list[i] = rotate_image(cv_image_list[i], angle)

            if shelfCode in global_var.globalVar.get_rotate_line() and layer in [
                1,
                2,
                3,
                4,
            ]:
                cv_image_list[i] = cv2.rotate(cv_image_list[i], cv2.ROTATE_90_CLOCKWISE)
    return cv_image_list


def shelf_loc_infer(
    cv_image_list: list[np.ndarray],
    shelfCode: str,
    layer: int,
    isShow: bool = False,
    taskid: str = "test-00000000",
) -> dict[str, np.ndarray]:
    """
    图书所在区域推理 
    input:
        cv_image_list: 图片列表
        shelfCode: 书架编码
        layer: 层数
        isShow: 是否存储运算结果
        taskid: 任务id
    output:
        shelfLocInfer_area_dict: 图书所在区域字典
    """
    shelfLocInfer_area_dict: dict[str, np.ndarray] = {}
    model = models.get_model("ShelfLocYolo")

    logger.debug(f"开始处理 {len(cv_image_list)} 张图片的书架位置推理")

    for index, image in enumerate(cv_image_list):
        logger.debug(f"处理第 {index} 张图片")
        # 模型推理
        shelfLocData = model(image)
        logger.debug(f"第 {index} 张图片层架定位得到 {len(shelfLocData)} 个结果")

        # 处理推理结果
        if len(shelfLocData) > 1:
            logger.debug(f"第 {index} 张图片层架定位有多个推理结果，进行特殊处理")
            if index == 0:
                logger.debug("第一张图片，层架定位使用最后一个推理结果")
                # shelfLocInfer_area_dict[str(index)] = shelfLocData[-1]
                shelfLocInfer_area_dict[str(index)] = sorted(shelfLocData, key=lambda x: Polygon(x).area, reverse=True)[0]
            elif index == len(cv_image_list) - 1:
                logger.debug("最后一张图片，层架定位使用第一个推理结果")
                # shelfLocInfer_area_dict[str(index)] = shelfLocData[0]
                shelfLocInfer_area_dict[str(index)] = sorted(shelfLocData, key=lambda x: Polygon(x).area, reverse=True)[0]
            else:
                logger.debug("中间图片，层架定位使用合并第一个和最后一个推理结果")
                shelfLocInfer_area_dict[str(index)] = server_utils.merge_boxes(
                    shelfLocData[0], shelfLocData[-1]
                )
        elif len(shelfLocData) == 1:
            logger.debug(f"第 {index} 张图片层架定位只有一个推理结果")
            shelfLocInfer_area_dict[str(index)] = shelfLocData[0]
        else:
            logger.warning(f"第 {index} 张图片层架定位没有推理结果")
            # shelfLocInfer_area_dict[str(index)] = None
            img_h, img_w = image.shape[:2]
            shelfLocInfer_area_dict[str(index)] = np.array([[0, 0], [img_w, 0], [img_w, img_h], [0, img_h] ],np.int32)

    # 可视化处理结果
    if isShow:
        for index, image in enumerate(cv_image_list):
            # 创建图像副本用于绘制
            vis_image = image.copy()
            # 绘制推理框
            if shelfLocInfer_area_dict[str(index)] is not None:
                cv2.polylines(
                    vis_image,
                    [np.int32(shelfLocInfer_area_dict[str(index)])],
                    True,
                    (0, 255, 0),  # 绿色
                    2,  # 线宽
                )
            # 保存可视化结果
            output_folder = f"test/test_pic_res/{taskid}/{shelfCode}/{layer}"
            os.makedirs(output_folder, exist_ok=True)
            output_path = f"{output_folder}/shelf_loc_infer_{index}.png"
            cv2.imwrite(output_path, vis_image)
            logger.debug(f"已保存第 {index} 张图片的可视化结果到: {output_path}")

    logger.debug("书架位置推理完成")
    return shelfLocInfer_area_dict


def overlap_area_infer(
    cv_image_list: list[np.ndarray],
    shelfCode: str,
    layer: int,
    isShow: bool = False,
    taskid: str = "test-00000000",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    重叠区域推理
    input:
        cv_image_list: 图片列表
        shelfCode: 书架编码
        layer: 层数
        taskid: 任务id
        isShow: 是否存储运算结果
    output:
        overlap_area_dict: 重叠区域字典
        matrix_dict: 正向变换矩阵字典
    """
    not_overlap_area_dict: dict[str, np.ndarray] = {}
    matrix_dict: dict[str, np.ndarray] = {}
    xfeat_model = models.get_model("Xfeat")

    logger.debug(f"开始处理 {len(cv_image_list)} 张图片的重叠区域推理")

    for i in range(len(cv_image_list) - 1):
        logger.debug(f"处理第 {i} 和第 {i + 1} 张图片的重叠区域")

        # 模型推理
        #                                 dst                  src(以右边的图像作为参考图)
        xfeat_result = xfeat_model([cv_image_list[i], cv_image_list[i + 1]])
        box = xfeat_result["box"] # cv_image_list[i + 1] 不同于 cv_image_list[i] 的"独特"区域
        matrix = xfeat_result["matrix"]
        angle = xfeat_result["angle"]

        logger.debug(f"第 {i} 和第 {i + 1} 张图片的重叠角度为: {angle}")

        if angle > 75 and angle < 105:
            logger.debug("角度在有效范围内，保存重叠区域和变换矩阵")
            not_overlap_area_dict[str(i + 1)] = box
            matrix_dict[str(i + 1)] = matrix
        else:
            logger.warning(f"角度 {angle} 不在有效范围内(75-105)，跳过该重叠区域")
            not_overlap_area_dict[str(i + 1)] = None
            matrix_dict[str(i + 1)] = None
            # 第一张图无重叠区域，结果为整张图片的四个角
    # not_overlap_area_dict["0"] = np.float32(
    #     [[0, 0], [0, 2160], [3840, 2160], [3840, 0]]
    # ).reshape(-1, 1, 2)
    not_overlap_area_dict["0"] = [[0, 0], [0, 2160], [3840, 2160], [3840, 0]]
    
    # 可视化处理结果
    if isShow:
        for i in range(len(cv_image_list)):
            if not_overlap_area_dict[str(i)] is not None:
                # 创建图像副本用于绘制
                vis_image = cv_image_list[i].copy()
                # 绘制重叠区域
                pts = np.int32(not_overlap_area_dict[str(i)])
                center = pts.mean(0)
                pts = pts[np.argsort(np.arctan2(pts[:,1]-center[1], pts[:,0]-center[0]))[::-1]]
                cv2.polylines(
                    vis_image,
                    [pts],  
                    True,
                    (0, 0, 255),  # 红色
                    2,  # 线宽
                )
                # 保存可视化结果
                output_folder = f"test/test_pic_res/{taskid}/{shelfCode}/{layer}"
                os.makedirs(output_folder, exist_ok=True)
                output_path = f"{output_folder}/overlap_area_{i}.png"
                cv2.imwrite(output_path, vis_image)
                logger.debug(
                    f"已保存第 {i} 张图片的重叠区域可视化结果到: {output_path}"
                )

    logger.debug("重叠区域推理完成")
    return not_overlap_area_dict, matrix_dict


def unique_area_calculate(
    cv_image_list: list[np.ndarray],
    shelfCode: str,
    layer: int,
    shelfLocInfer_area_dict: dict[str, np.ndarray],
    not_overlap_area_dict: dict[str, np.ndarray],
    isShow: bool = False,
    taskid: str = "test-00000000",
) -> dict[str, np.ndarray]:
    """
    唯一区域计算
    input:
        cv_image_list: 图片列表
        shelfCode: 书架编码
        layer: 层数
        shelfLocInfer_area_dict: 书架位置推理结果
        not_overlap_area_dict: 非重叠区域
        isShow: 是否存储运算结果
        taskid: 任务id
    output:
        unique_area_dict: 唯一区域字典
    """
    unique_area_dict: dict[str, np.ndarray] = {}
    for index, image in enumerate(cv_image_list):
        if shelfLocInfer_area_dict.get(str(index)) is None:
            unique_area_dict[str(index)] = None
            logger.info(f"shelfLocInfer_area_dict[{str(index)}] is None")
        elif not_overlap_area_dict.get(str(index)) is None:
            unique_area_dict[str(index)] = None
            logger.info(f"not_overlap_area_dict[{str(index)}] is None")
        else:
            unique_area = server_utils.get_intersection_area(
                image,
                not_overlap_area_dict[str(index)],
                shelfLocInfer_area_dict[str(index)],
            )
            unique_area_dict[str(index)] = unique_area
        if unique_area_dict.get(str(index)) is None:
            logger.info(f"unique_area_dict[{str(index)}] is None")
            continue
    # 可视化处理结果
    if isShow:
        for i in range(len(cv_image_list)):
            if unique_area_dict[str(i)] is not None:
                # 创建图像副本用于绘制
                vis_image = cv_image_list[i].copy()
                # 绘制唯一区域
                cv2.polylines(
                    vis_image,
                    [np.int32(unique_area_dict[str(i)])],
                    True,
                    (0, 255, 0),  # 绿色
                    2,  # 线宽
                )
                # 保存可视化结果
                output_folder = f"test/test_pic_res/{taskid}/{shelfCode}/{layer}"
                os.makedirs(output_folder, exist_ok=True)
                output_path = f"{output_folder}/unique_area_{i}.png"
                cv2.imwrite(output_path, vis_image)
                logger.debug(
                    f"已保存第 {i} 张图片的唯一区域可视化结果到: {output_path}"
                )

    return unique_area_dict


def book_spine_infer(
    cv_image_list: list[np.ndarray],
    shelfCode: str,
    layer: int,
    shelfLocInfer_area_dict: dict[str, np.ndarray],
    unique_area_dict: dict[str, np.ndarray],
    matrix_dict: dict[str, np.ndarray],
    isShow: bool = False,
    taskid: str = "test-00000000",
    left_bad_width = 360
) -> dict[str, list[np.ndarray]]:
    """
    书脊推理
    input:
        cv_image_list: 图片列表
        shelfCode: 书架编码
        layer: 层数
        shelfLocInfer_area_dict: 书架位置推理结果
        unique_area_dict: 唯一区域
        matrix_dict: 正向变换矩阵
        isShow: 是否存储运算结果
        taskid: 任务id
    output:
        book_spine_boxes_dict: 书脊字典，key为图片索引，value为该图片中检测到的书脊框列表
    """
    book_spine_model = models.get_model("BookSpine")
    book_spine_boxes_dict: dict[str, list[np.ndarray]] = {}

    logger.debug(f"开始处理 {len(cv_image_list)} 张图片的书脊推理")
    
    ########## 预处理下 unique_area_dict #################
    # 因为灯光等原因，图像尾部像素较灰暗/不清晰，导致识别率不高，这里将尾部区域视作是无效区域
    # for key,value in unique_area_dict.items()[:-1]:
    #     unique_area_dict
    pre_deal_unique_area_dict = {}
    for index in range(len(cv_image_list))[:-1]:
        
        _, im_w = cv_image_list[index].shape[:2]
        if unique_area_dict[str(index)] is None:
            pre_deal_unique_area_dict[str(index)] = None
            continue

        temp = unique_area_dict[str(index)].tolist()
        x0,y0 = temp[0]
        x1,y1 = temp[3]
        x2,y2 = temp[2]
        x3,y3 = temp[1]
        
        # x1 = max(x1 - left_bad_width, x0+100)
        # x2 = max(x2 - left_bad_width, x3+100)
        if x1 < im_w-left_bad_width:
            "不用做任何处理"
            pass 
        else:  
            x1 = max(im_w - left_bad_width, x0+100)
            x2 = max(im_w - left_bad_width, x3+100)

        pre_deal_unique_area_dict[str(index)] = np.array([[x0,y0],[x1,y1],[x2,y2],[x3,y3]])
    pre_deal_unique_area_dict[str(len(cv_image_list)-1)] = unique_area_dict[str(len(cv_image_list)-1)]

        
        
        


    #####################################################
    for index, image in enumerate(cv_image_list):
        logger.debug(f"处理第 {index} 张图片的书脊检测")

        # 检查唯一区域是否存在
        if str(index) not in unique_area_dict or unique_area_dict[str(index)] is None:
            logger.warning(f"第 {index} 张图片没有有效的唯一区域，跳过处理")
            continue

        # 模型推理
        #### ------------------- 裁剪有效的区域 begin -------------------
        whole_img_h, whole_img_w, = image.shape[:2]

        # 使用 该图的唯一区域 进行推理
        unique_zone_box = unique_area_dict[str(index)]
        left, right = int(unique_zone_box[:,0].min()), int(unique_zone_box[:,0].max())
        top, bottom = int(unique_zone_box[:,1].min()), int(unique_zone_box[:,1].max())
        left = max(0,left-200)

        unique_image = image[top:bottom, left:right, :]
        
        
        #### ------------------- 裁剪有效的区域 begin -------------------
        book_spine_boxs = book_spine_model(unique_image)
        # cv2.imwrite(f"test/test_pic_res/{taskid}/{shelfCode}/{layer}/get_shelf_loc_image_{index}.png", unique_zone_box)
        # output_folder = f"test/test_pic_res/{taskid}/{shelfCode}/{layer}"
        # os.makedirs(output_folder, exist_ok=True)   


        logger.debug(f"第 {index} 张图片检测到 {len(book_spine_boxs)} 个书脊")

        book_spine_boxes_dict[str(index)] = []
        for book_no, book_spine_box in enumerate(book_spine_boxs):

            #### -------------------还原裁剪之前的坐标系（也就是整图的坐标系） begin -------------------
            book_spine_box[:,0] = book_spine_box[:,0] + left
            book_spine_box[:,1] = book_spine_box[:,1] + top
            
            if pre_deal_unique_area_dict[str(index)] is not None: 
                if server_utils.is_within_unique_area( 
                    book_spine_box, pre_deal_unique_area_dict[str(index)],iou_ratio=0.1
                ) in [2]: # [1, 2]: # [2]
                    logger.debug("书脊在非重叠区域内")
                    book_spine_boxes_dict[str(index)].append(book_spine_box)

                    # 如果存在上一张图片的书脊，则需要判断是否与上一张图片的书脊重叠
                    if (
                        index > 0
                        and len(book_spine_boxes_dict.get(str(index - 1), [])) > 0
                    ):
                        logger.debug(f"检查与第 {index - 1} 张图片的书脊重叠情况")
                        # 将书脊转换到上一张图片的坐标系
                        points_in_A = server_utils.transform_points_to_source(
                            book_spine_box, np.linalg.inv(matrix_dict[str(index)])
                        )
                        
                        # 判断是否与上一张图片的书脊重叠
                        for book_spine_box_tmp in book_spine_boxes_dict[str(index - 1)]:
                            if server_utils.is_equal_box(book_spine_box_tmp, points_in_A, iou_ratio=0.70):

                                logger.debug(
                                    f"发现重叠书脊，从第 {index - 1} 张图片中移除"
                                )
                                book_spine_boxes_dict[str(index - 1)] = [
                                    x
                                    for x in book_spine_boxes_dict[str(index - 1)]
                                    if not np.array_equal(x, book_spine_box_tmp)
                                ]
                else:
                    logger.debug("书脊不在图像的唯一区内，跳过")
            else:
                logger.error(f"第 {index} 张图片的唯一区域为空...........")
                
                
                
    # 对每张图片中的书脊框进行排序
    for index in range(len(cv_image_list)):
        if str(index) in book_spine_boxes_dict:  # 确保列表不为空
            # 按照中心x坐标排序
            book_spine_boxes_dict[str(index)] = sorted(
                book_spine_boxes_dict[str(index)], key=server_utils.get_box_center_x
            )
            logger.debug(
                f"第 {index} 张图片的书脊已按x坐标排序，共 {len(book_spine_boxes_dict[str(index)])} 个"
            )
    # 对每张图片中的书脊框的高度进行计算
    # 有明显差异的直接排除
    for index in range(len(cv_image_list)):
        if (
            str(index) in book_spine_boxes_dict
            and len(book_spine_boxes_dict[str(index)]) > 0
        ):
            # 计算所有框的高度
            heights = []
            for box in book_spine_boxes_dict[str(index)]:
                height = server_utils.get_box_height(box)
                heights.append(height)

            # 计算统计数据
            avg_height = sum(heights) / len(heights)
            # 计算标准差
            variance = sum((h - avg_height) ** 2 for h in heights) / len(heights)
            std_dev = variance**0.5

            # 记录统计信息
            logger.debug(
                f"第 {index} 张图片书脊框高度: 平均值={avg_height:.2f}, 标准差={std_dev:.2f}"
            )

            # 动态计算阈值 (设为平均值减去1个标准差)
            # threshold = max(
            #     avg_height - std_dev, avg_height * 0.6
            # )  # 但不低于平均值的60%
            
            threshold = min(
                avg_height - std_dev, avg_height * 0.6
            )  # 但不低于平均值的60%
            
            
            logger.debug(f"第 {index} 张图片书脊框高度阈值: {threshold:.2f}")

            # 过滤掉明显小于阈值的框
            valid_boxes = []
            for i, box in enumerate(book_spine_boxes_dict[str(index)]):
                height = server_utils.get_box_height(box)
                # valid_boxes.append(box)
                if height >= threshold:
                    valid_boxes.append(box)
                else:
                    logger.debug(
                        f"第 {index} 张图片第 {i} 个书脊框高度 {height:.2f} 低于阈值 {threshold:.2f}，已排除"
                    )

            # 更新书脊框列表
            removed_count = len(book_spine_boxes_dict[str(index)]) - len(valid_boxes)
            book_spine_boxes_dict[str(index)] = valid_boxes
            logger.debug(
                f"第 {index} 张图片共移除 {removed_count} 个异常书脊框，剩余 {len(valid_boxes)} 个"
            )

    # 可视化处理结果
    if isShow:
        tot_box_index = 0
        for i in range(len(cv_image_list)):
            if str(i) in book_spine_boxes_dict and book_spine_boxes_dict[str(i)]:
                # 创建图像副本用于绘制
                vis_image = cv_image_list[i].copy()
                
                # 可视化 pre_deal_unique_area_dict 区域
                pts = pre_deal_unique_area_dict[str(i)]
                cv2.polylines(vis_image, [pts.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)
                
                # 绘制书脊框
                for box_index, box in enumerate(book_spine_boxes_dict[str(i)]):
                    # tot_box_index += 1

                    # box = server_utils.sort_corners(box)
                    box = server_utils.get_clockwise_box(box)
                    # 获取框的中心点
                    # 当前为了显示裁切框的姿态，暂未使用中心来标注序号
                    # center = server_utils.get_box_center(box)
                    # 获取框的左上角点
                    top_left = box[0]
                    # 在框的上方标注序号
                    text_pos = (
                        int(top_left[0]),
                        int(top_left[1] - 10),
                    )  # 向上偏移10个像素
                    cv2.putText(
                        vis_image,
                        str(tot_box_index),
                        text_pos,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,  # 字体大小
                        (0, 0, 255),  # 红色
                        2,  # 线宽
                    )
                    # 绘制书脊框
                    cv2.polylines(
                        vis_image,
                        [np.int32(box)],
                        True,
                        (0, 255, 0),  # 绿色
                        2,  # 线宽
                    )
                    # 按红绿蓝白的顺序标出四个角点
                    cv2.circle(
                        vis_image,
                        (int(box[0][0]), int(box[0][1])),
                        5,
                        (0, 0, 255),
                        -1,
                    )
                    cv2.circle(
                        vis_image,
                        (int(box[1][0]), int(box[1][1])),
                        5,
                        (0, 255, 0),
                        -1,
                    )
                    cv2.circle(
                        vis_image,
                        (int(box[2][0]), int(box[2][1])),
                        5,
                        (255, 0, 0),
                        -1,
                    )
                    cv2.circle(
                        vis_image,
                        (int(box[3][0]), int(box[3][1])),
                        5,
                        (255, 255, 255),
                        -1,
                    )
                    tot_box_index += 1
                # 保存可视化结果
                output_folder = f"test/test_pic_res/{taskid}/{shelfCode}/{layer}"
                os.makedirs(output_folder, exist_ok=True)
                output_path = f"{output_folder}/book_spine_{i}.png"
                cv2.imwrite(output_path, vis_image)
                logger.debug(f"已保存第 {i} 张图片的书脊可视化结果到: {output_path}")

    logger.debug("书脊推理完成")
    return book_spine_boxes_dict


def crop_book_spine_infer(
    cv_image_list: list[np.ndarray],
    book_spine_boxes_dict: dict[str, list[np.ndarray]],
    shelfCode: str,
    layer: int,
    isShow: bool = False,
    taskid: str = "test-00000000",
) -> dict[str, np.ndarray]:
    """
    书脊裁切推理
    input:
        cv_image_list: 图片列表
        book_spine_boxes_dict: 书脊框列表
        shelfCode: 书架编码
        layer: 层数
        isShow: 是否存储运算结果
        taskid: 任务id
    output:
        crop_book_spine_boxes_dict: 书脊裁切后图像字典
    """
    crop_book_spine_boxes_dict: dict[str, np.ndarray] = {}
    all_cropped_spines_list = []
    for index, image in enumerate(cv_image_list):
        if str(index) in book_spine_boxes_dict:
            cropped_images = server_utils.crop_book_spine_fixed(
                image, book_spine_boxes_dict[str(index)]
            )
            all_cropped_spines_list.extend(cropped_images)
    for index, cropped_image in enumerate(all_cropped_spines_list):
        if cropped_image is not None:
            crop_book_spine_boxes_dict[str(index)] = cropped_image
    # 可视化处理结果
    if isShow:
        for index, cropped_image in enumerate(all_cropped_spines_list):
            if cropped_image is not None:
                output_folder = f"test/test_pic_res/{taskid}/{shelfCode}/{layer}"
                os.makedirs(output_folder, exist_ok=True)
                output_path = f"{output_folder}/crop_book_spine_{index}.png"
                cv2.imwrite(output_path, cropped_image)
                logger.debug(
                    f"已保存第 {index} 张图片的书脊裁切可视化结果到: {output_path}"
                )
    return crop_book_spine_boxes_dict


def ocr_spine_infer(
    book_spine_boxes_dict: dict[str, np.ndarray],
    shelfCode: str,
    layer: int,
    isShow: bool = False,
    taskid: str = "test-00000000",
) -> dict[str, dict[str, dict[str, str]]]:
    """
    书脊OCR推理
    input:
        book_spine_boxes_dict: 书脊框列表
        shelfCode: 书架编码
        layer: 层数
        isShow: 是否存储运算结果
        taskid: 任务id
    output:
        ocr_spine_boxes_dict: 书脊OCR结果字典，key为图片索引，value为该图片中检测到的书脊OCR结果列表
    """
    ocr_spine_boxes_dict: dict[str, dict[str, dict[str, str]]] = {}
    callnodet_model = models.get_model("Callnodet") # ser模型
    faiss_model = models.get_model("Faiss") # faiss模型
    for index, image in enumerate(book_spine_boxes_dict.values()):
        raw_ocr_ser_res = callnodet_model(image)  # ocr + ser模型推理
        logger.info(f"index:{index}, raw_ocr_ser_res:{raw_ocr_ser_res}")
        # *** 以索书号为主体，检索出与之相似的索书号，附加书名、条码
        if raw_ocr_ser_res.get("callno") != "":
            callno_text_similar = faiss_model(
                {"text": raw_ocr_ser_res.get("callno"), "type": "callno"}
            )
        else:
            callno_text_similar = {
                "bookname_dict": {},
                "barcode_dict": {},
                "callno_dict": {},
            }
        # *** 以题名为主体，检索出与之相似的题名，附加索书号、条码
        if raw_ocr_ser_res.get("title") != "":
            book_spine_text_similar = faiss_model(
                {"text": raw_ocr_ser_res.get("title"), "type": "bookname"}
            )
        else:
            book_spine_text_similar = {
                "bookname_dict": {},
                "barcode_dict": {},
                "callno_dict": {},
            }
        # *** 如果 题名和索书号 都为空，则跳过（这本书没法识别，就当它没在书架上。。。）  
        if raw_ocr_ser_res.get("callno") == "" and raw_ocr_ser_res.get("title") == "":
            logger.info(f"index:{index}, 书名和索书号均为空，跳过")
            continue
        # 记录下 这本书的 识别结果 + 索书号搜索结果 + 书名搜索结果
        ocr_spine_boxes_dict[str(index)] = {
            "raw_ocr_ser_res": raw_ocr_ser_res,                      # ocr + ser结果
            "callno_search_res": callno_text_similar,        # 索书号搜索结果, 与索书号相似的前20本书，对应的（书名、条码、 索书号） 信息
            "bookname_search_res": book_spine_text_similar,  # 书名搜索结果, 与书名相似的前20本书，对应的（书名、条码、 索书号） 信息
        }
    # 可视化处理结果
    if isShow:
        output_folder = f"test/test_pic_res/{taskid}/{shelfCode}/{layer}"
        os.makedirs(output_folder, exist_ok=True)
        output_path = f"{output_folder}/ocr_spine.txt"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("=== OCR识别结果汇总 ===\n")
            f.write(f"书架编码: {shelfCode}\n")
            f.write(f"层数: {layer}\n")
            f.write(f"任务ID: {taskid}\n")
            f.write(f"总检测书脊数: {len(book_spine_boxes_dict)}\n\n")

            for index, image in enumerate(book_spine_boxes_dict.values()): # 遍历所有书脊图像
                if str(index) in ocr_spine_boxes_dict:
                    f.write(f"===== 书脊 {index} =====\n")

                    # 获取当前书脊的OCR结果
                    ocr_result = ocr_spine_boxes_dict[str(index)]
                    det_res = ocr_result.get("raw_ocr_ser_res", {})   # ===================> ocr + ser 结果
                    # 提取索书号和书名信息
                    callno_search_info = ocr_result.get("callno_search_res", {}) #
                    bookname_search_info = ocr_result.get("bookname_search_res", {})

                    # 基本信息
                    f.write("【raw ocr+ser 识别结果】\n")
                    f.write(json.dumps(det_res, ensure_ascii=False, indent=2))

                    # 详细信息（格式化后的JSON）
                    f.write("\n【详细匹配信息】\n")
                    f.write("索书号匹配结果:\n")
                    f.write(json.dumps(callno_search_info, ensure_ascii=False, indent=2))
                    f.write("\n\n书名匹配结果:\n")
                    f.write(json.dumps(bookname_search_info, ensure_ascii=False, indent=2))
                    f.write("\n\n" + "=" * 50 + "\n\n")

            # 添加汇总信息
            f.write("\n=== 识别结果统计 ===\n")
            f.write(f"成功识别书脊数: {len(ocr_spine_boxes_dict)}\n")
            f.write(
                f"未识别书脊数: {len(book_spine_boxes_dict) - len(ocr_spine_boxes_dict)}\n"
            )

        logger.debug(f"已保存OCR识别结果到: {output_path}")

    return ocr_spine_boxes_dict


def pair_bookinfo(
    ocr_spine_boxes_dict: dict[str, dict[str, dict[str, str]]],
    shelfCode: str,
    layer: int,
    isShow: bool = False,
    taskid: str = "test-00000000",
):
    textsimi_model = models.get_model("Textsimi")
    """
    书脊OCR结果与书目信息进行匹配
    """
    # logger.info(f"ocr_spine_boxes_dict:{ocr_spine_boxes_dict}")
    most_similar_bookname_dict = {}
    most_similar_callno_dict = {}
    for key, value in ocr_spine_boxes_dict.items():
        if key in  ['54','55','56']:
            logger.info(f"key:{key}, value:{value}")
        raw_ocr_ser_res = value.get("raw_ocr_ser_res", {})          # ocr + ser结果
        callno_search_res = value.get("callno_search_res", {})      # 索书号搜索结果, 与索书号相似的前20本书，对应的（书名、条码、 索书号） 信息
        bookname_search_res = value.get("bookname_search_res", {})  # 书名搜索结果, 与书名相似的前20本书，对应的（书名、条码、 索书号） 信息
        logger.info(
            f"key:{key}, \n raw_ocr_ser_res:{raw_ocr_ser_res}, \n callno_search_res:{callno_search_res}, \n bookname_search_res:{bookname_search_res}"
        )
        ## ------------------------------ 重新编写 7.15 -- 7.17增强----------------------------------
        ### ---------------- 题名不为空 ---------------------
        # bookname_list_bytitle,callno_list_bytitle,bookname_list_bycallno,callno_list_bycallno = [],[],[],[]
        bookname_list_from_name_search, callno_list_from_name_search = [], []
        bookname_list_from_callno_search, callno_list_from_callno_search = [], []
        
        if len(bookname_search_res.get("bookname_dict", {})) > 0:  # 表明ocr+ser 识别得到的题名不为空, 这样才能有题名匹配结果
            # 书名匹配有结果===>优先匹配书名
            bookname_list_from_name_search.extend(list(bookname_search_res.get("bookname_dict", {}).values()) )  
            callno_list_from_name_search.extend(list(bookname_search_res.get("callno_dict", {}).values()) )    
        
        if len(callno_search_res.get("bookname_dict", {})) > 0:   #  表明ocr+ser 识别得到的索书号不为空，这样才能有索书号匹配结果
            # 索书号匹配有结果
            bookname_list_from_callno_search.extend(list(callno_search_res.get("bookname_dict", {}).values()) )
            callno_list_from_callno_search.extend(list(callno_search_res.get("callno_dict", {}).values()) )
            


            
            
        if len(bookname_search_res.get("bookname_dict", {})) + len(callno_search_res.get("bookname_dict", {})) == 0:
            logger.info(f"key:{key}, 书名和索书号均为空，跳过")
            continue
        # 优先看题名是否 完全匹配到    
        # 识别的题名 是否在 以题名搜索获取的题名列表中
        # TODO: 以索书号为最优先的匹配 
        if raw_ocr_ser_res["callno"] in callno_list_from_callno_search and len(raw_ocr_ser_res["callno"])>2:  # 发现库里面错误的录入了 如 6/8 这样的索书号 
            most_similar_index = callno_list_from_callno_search.index(raw_ocr_ser_res["callno"])
            most_similar_bookname = bookname_list_from_callno_search[most_similar_index]
            most_similar_callno = raw_ocr_ser_res["callno"]
        elif raw_ocr_ser_res["callno"] in callno_list_from_name_search and len(raw_ocr_ser_res["callno"])>2:  # 发现库里面错误的录入了 如 6/8 这样的索书号 
            most_similar_index = callno_list_from_name_search.index(raw_ocr_ser_res["callno"])
            most_similar_bookname = bookname_list_from_name_search[most_similar_index]
            most_similar_callno = raw_ocr_ser_res["callno"]    
            
            
        elif raw_ocr_ser_res["title"] in bookname_list_from_name_search:
            most_similar_index = bookname_list_from_name_search.index(raw_ocr_ser_res["title"])
            most_similar_bookname = raw_ocr_ser_res["title"]
            most_similar_callno = callno_list_from_name_search[most_similar_index]
        # 识别的题名 是否在 以索书号搜索获取的题名列表中
        elif raw_ocr_ser_res["title"] in bookname_list_from_callno_search:
            most_similar_index = bookname_list_from_callno_search.index(raw_ocr_ser_res["title"])
            most_similar_bookname = raw_ocr_ser_res["title"]
            most_similar_callno = callno_list_from_callno_search[most_similar_index]
            
        # 识别的索书号 是否在 以索书号搜索获取的索书号列表中   
        # elif raw_ocr_ser_res["callno"] in callno_list_from_callno_search:    
        #     most_similar_index = callno_list_from_callno_search.index(raw_ocr_ser_res["callno"])
        #     most_similar_bookname = bookname_list_from_callno_search[most_similar_index]
        #     most_similar_callno = raw_ocr_ser_res["callno"]
        # 识别的索书号 是否在 以题名搜索获取的索书号列表中
        # elif raw_ocr_ser_res["callno"] in callno_list_from_name_search: 
        #     most_similar_index = callno_list_from_name_search.index(raw_ocr_ser_res["callno"])
        #     most_similar_bookname = bookname_list_from_name_search[most_similar_index]
        #     most_similar_callno = raw_ocr_ser_res["callno"]
            
            
            
            
            
            
            
            
            
        else:
            # ocr+ser 识别得到的 tile 和 callno 都没有完美的匹配到标签值
            # step1: 从相似的题名列表中，找到最相似的索书号
            
            
            match_res = server_utils.get_strlist_iou(callno_search_res["bookname_dict"], bookname_search_res["bookname_dict"])
            if match_res is not None:
                most_similar_bookname = match_res
                index = { value:key for key, value in bookname_search_res["bookname_dict"].items()}[most_similar_bookname]
                most_similar_callno = bookname_search_res["callno_dict"][index]
            
            
            
            elif callno_list_from_name_search != []:  #
                if len(raw_ocr_ser_res["callno"]) >=3 and '/' in raw_ocr_ser_res["callno"]: # 识别的有效索书号
                    most_similar_index = textsimi_model(
                        (
                            [raw_ocr_ser_res["callno"]],
                            callno_list_from_name_search,
                        ) )
                    select_callno = callno_list_from_name_search[most_similar_index]
                    # 重复的字符太少，就认为该名字不可靠
                    # if server_utils.common_chars_length_with_dup(select_name,raw_ocr_ser_res["title"]) < max(min(len(select_name),len(raw_ocr_ser_res["title"]))*0.6,2):
                    if server_utils.common_chars_length_with_dup(select_callno,raw_ocr_ser_res["callno"]) < max(min(len(select_callno),len(raw_ocr_ser_res["callno"]))*0.6,2):
                        # 如果索书号匹配到的书名与题名匹配到的书名相似度大于60%，则使用索书号匹配到的书名
                        most_similar_index = 0

                else:
                    most_similar_index = 0
                most_similar_bookname = bookname_list_from_name_search[most_similar_index]
                most_similar_callno = callno_list_from_name_search[most_similar_index]
            # step2: 从相似的索书号列表中，用另一种方法获取最相似的索书号
            elif callno_list_from_callno_search != []:
                if len(raw_ocr_ser_res["callno"]) >=3 and '/' in raw_ocr_ser_res["callno"]: # 识别的有效索书号
                    most_similar_index = textsimi_model(
                        (
                            [raw_ocr_ser_res["callno"]],
                            callno_list_from_callno_search,
                        ) )
                    
                    select_callno = callno_list_from_callno_search[most_similar_index]
                    # 重复的字符太少，就认为该名字不可靠
                    if server_utils.common_chars_length_with_dup(select_callno,raw_ocr_ser_res["callno"]) < max(min(len(select_callno),len(raw_ocr_ser_res["callno"]))*0.6,2):
                        # 如果索书号匹配到的书名与题名匹配到的书名相似度大于60%，则使用索书号匹配到的书名
                        most_similar_index = 0   
                    
                else:
                    most_similar_index = 0
                most_similar_bookname = bookname_list_from_callno_search[most_similar_index]
                most_similar_callno = callno_list_from_callno_search[most_similar_index]
                
            # step3: 从相似的题目中选择 最相似的题名  
            elif bookname_list_from_name_search != []:
          
                most_similar_index = 0
                most_similar_bookname = bookname_list_from_name_search[most_similar_index]
                most_similar_callno = callno_list_from_name_search[most_similar_index]
                 
                
            # step4: 从相似的题目中选择 最相似的题名                   
            elif bookname_list_from_callno_search != []: 
                most_similar_index = 0   
                most_similar_bookname = bookname_list_from_callno_search[most_similar_index]
                most_similar_callno = callno_list_from_callno_search[most_similar_index]
                
                
                
                
                         
            else:
                logger.info(f"key:{key},找不到任何匹配项，跳过.........")
                continue

        
        

        # if raw_ocr_ser_res["title"] in bookname_list:   # 如果ocr+ser 获得的 题名 在 搜索的 题名列表中，则直接使用
        #     most_similar_index = bookname_list.index(raw_ocr_ser_res["title"])
        # else:
        #     most_similar_index = textsimi_model(
        #         (
        #             [raw_ocr_ser_res["callno"]],
        #             callno_list,
        #         )
        #     )
        # most_similar_bookname = bookname_list[most_similar_index]
        # most_similar_callno = callno_list[most_similar_index]
        logger.info(f"most_similar_bookname:{most_similar_bookname}")
        logger.info(f"most_similar_callno:{most_similar_callno}")
        most_similar_bookname_dict[key] = most_similar_bookname  # 这本书 经过 ocr+ser+匹配 的最终结果，对应的书名
        most_similar_callno_dict[key] = most_similar_callno      # 这本书 经过 ocr+ser+匹配 的最终结果，对应的索书号
    # 可视化处理结果
    if isShow:
        output_folder = f"test/test_pic_res/{taskid}/{shelfCode}/{layer}"
        os.makedirs(output_folder, exist_ok=True)
        output_path = f"{output_folder}/ocr_spine_pair_bookinfo.txt"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("=== OCR识别结果汇总 ===\n")
            f.write(f"书架编码: {shelfCode}\n")
            f.write(f"层数: {layer}\n")
            f.write(f"任务ID: {taskid}\n")
            f.write(f"书脊数量: {len(ocr_spine_boxes_dict)}\n")

            for index, value in ocr_spine_boxes_dict.items():
                f.write(f"===== 书脊 {index} =====\n")

                # 获取当前书脊的OCR结果
                ocr_result = ocr_spine_boxes_dict[str(index)]
                det_res = ocr_result.get("raw_ocr_ser_res", {})
                # 提取索书号和书名信息
                callno_search_res = ocr_result.get("callno_search_res", {})
                bookname_search_res = ocr_result.get("bookname_search_res", {})

                # 基本信息
                f.write("【识别结果】\n")
                f.write(json.dumps(det_res, ensure_ascii=False, indent=2))
                f.write(
                    f"\n书脊 {index} 的书名最终的匹配结果===>: {most_similar_bookname_dict.get(index, '')}\n"
                )
                f.write(
                    f"书脊 {index} 的索书号最终的匹配结果===>: {most_similar_callno_dict.get(index, '')}\n"
                )
                # 详细信息（格式化后的JSON）
                f.write("\n【详细信息】\n")
                f.write("索书号匹配结果:\n")
                # f.write(json.dumps(callno_search_res, ensure_ascii=False, indent=2))
                callno_search_res["bookname_dict"] = dict(islice(callno_search_res["bookname_dict"].items(), 20))
                callno_search_res["callno_dict"] = dict(islice(callno_search_res["callno_dict"].items(), 20))
                callno_search_res["barcode_dict"] = {}
                f.write(json.dumps(callno_search_res, ensure_ascii=False, indent=2))
                
                f.write("\n\n书名匹配结果:\n")
                # f.write(json.dumps(bookname_search_res, ensure_ascii=False, indent=2))
                bookname_search_res["bookname_dict"] = dict(islice(bookname_search_res["bookname_dict"].items(), 20))
                bookname_search_res["callno_dict"] = dict(islice(bookname_search_res["callno_dict"].items(), 20))
                bookname_search_res["barcode_dict"] = {}
                f.write(json.dumps(bookname_search_res, ensure_ascii=False, indent=2))
                f.write("\n\n" + "=" * 50 + "\n\n")

            # 添加汇总信息
            f.write("\n=== 识别结果统计 ===\n")
            f.write(f"成功识别书脊数: {len(most_similar_bookname_dict)}\n")

        logger.debug(f"已保存OCR识别结果到: {output_path}")

    return most_similar_bookname_dict, most_similar_callno_dict


def get_uuid(callno: str) -> list[str]:
    uid_ready_list = []
    callno = urllib.parse.quote(callno)
    resp = requests.post(
        global_var.globalvar.get_baseline_url()
        + global_var.globalvar.get_select_uid_url()
        + callno
    )
    if resp.status_code == 200:
        simplebook_list = resp.json().get("data", [])
        for simplebook in simplebook_list:
            uid_ready_list.append(simplebook.get("uid"))
    logger.info(f"status_code:{resp.status_code}")
    logger.info(f"uid_ready_list:{uid_ready_list}")
    return uid_ready_list


def send_result_to_baseline(
    shelfCode: str,
    layer: int,
    bookUids: list[str],
    uniqueId: str,
):
    params = {
        "shelfCode": shelfCode,
        "layer": layer,
        "bookUids": bookUids,
        "uniqueId": uniqueId,
    }
    logger.info(f"params:{params}")
    resp = requests.post(
        global_var.globalvar.get_baseline_url()
        + global_var.globalvar.get_upload_result_url(),
        json=params,
        proxies={},
    )
    logger.info(f"resp:{resp.text}")
    return resp.json()

def send_result_to_baseline_vs(
    shelfCode: str,
    layer: int,
    bookUids: list[str],
    uniqueId: str,
):

    
    json_body= [{
        "shelfCode": shelfCode,
        "layer": layer,
        "bookUids": bookUids
    }]
    
    task_id = uniqueId
    
    
    resp = requests.post(
        global_var.globalvar.get_baseline_url()
        + global_var.globalvar.get_upload_result_url(),
        params={'taskid': task_id},
        json=json_body,
        proxies={},
    )
    logger.info(f"resp:{resp.text}")
    return resp.json()