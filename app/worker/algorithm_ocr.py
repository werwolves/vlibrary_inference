import logging

import cv2
import numpy as np
import requests

# from app import oss_init
from app import global_var, oss_init, server_utils
from app.model_init import models

# from app.tools import common
from app.server_utils import get_not_overlap_area
from app.worker.step_processor import (
    book_spine_infer,
    crop_book_spine_infer,
    get_uuid,
    ocr_spine_infer,
    overlap_area_infer,
    pair_bookinfo,
    pre_process_cv_image,
    pre_process_taskinfo,
    pre_vs_process_taskinfo,
    send_result_to_baseline,
    shelf_loc_infer,
    unique_area_calculate,
)

logger = logging.getLogger("uvicorn")


def interface_ocr_vs(ParamsFromVideostream, isMock=False):
    """ 改造适合视频流的方案 """
    # TODO:  需要继续改造中......
    isShow = False
    taskid, shelfCode, layer, crop_book_spine_boxes_dict = pre_vs_process_taskinfo(
        ParamsFromVideostream, isMock
    )
    uuid_list = []
    ocr_spine_boxes_dict = ocr_spine_infer(
        crop_book_spine_boxes_dict,
        shelfCode,
        layer,
        False,
        taskid,
    )
    # for key, value in ocr_spine_boxes_dict.items():
    most_similar_bookname_dict, most_similar_callno_dict = pair_bookinfo(
        ocr_spine_boxes_dict, shelfCode, layer, isShow, taskid
    )
    for key, value in most_similar_callno_dict.items():
        uuid_ready_list = get_uuid(value)
        for uuid in uuid_ready_list:
            if uuid in uuid_list and len(uuid_ready_list) > 1:
                continue
            else:
                uuid_list.append(uuid)
                break
    logger.info(f"uuid_list:{uuid_list}")
    resp = send_result_to_baseline(shelfCode, layer, uuid_list, taskid)
    return uuid_list









def interface_ocr(paramsFromRobot, isMock=False):
    isShow = False
    taskid, shelfCode, layer, cv_image_list = pre_process_taskinfo(
        paramsFromRobot, isMock
    )
    cv_image_list = pre_process_cv_image(
        cv_image_list, shelfCode, layer, needCut=True, needRotate=True
    )
    uuid_list = []
    shelfLocInfer_area_dict = shelf_loc_infer(
        cv_image_list, shelfCode, layer, isShow, taskid
    )
    not_overlap_area_dict, matrix_dict = overlap_area_infer(
        cv_image_list, shelfCode, layer, isShow, taskid
    )
    unique_area_dict = unique_area_calculate(
        cv_image_list,
        shelfCode,
        layer,
        shelfLocInfer_area_dict,
        not_overlap_area_dict,
        isShow,
        taskid,
    )
    book_spine_boxes_dict = book_spine_infer(
        cv_image_list,
        shelfCode,
        layer,
        shelfLocInfer_area_dict,
        unique_area_dict,
        matrix_dict,
        isShow,
        taskid,
    )
    crop_book_spine_boxes_dict = crop_book_spine_infer(
        cv_image_list,
        book_spine_boxes_dict,
        shelfCode,
        layer,
        isShow,
        taskid,
    )
    ocr_spine_boxes_dict = ocr_spine_infer(
        crop_book_spine_boxes_dict,
        shelfCode,
        layer,
        False,
        taskid,
    )
    # for key, value in ocr_spine_boxes_dict.items():
    most_similar_bookname_dict, most_similar_callno_dict = pair_bookinfo(
        ocr_spine_boxes_dict, shelfCode, layer, isShow, taskid
    )
    for key, value in most_similar_callno_dict.items():
        uuid_ready_list = get_uuid(value)
        for uuid in uuid_ready_list:
            if uuid in uuid_list and len(uuid_ready_list) > 1:
                continue
            else:
                uuid_list.append(uuid)
                break
    logger.info(f"uuid_list:{uuid_list}")
    resp = send_result_to_baseline(shelfCode, layer, uuid_list, taskid)
    return uuid_list


def interface_ocr_old(paramsFromRobot, isMock=False):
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
    for index, pictureVO in enumerate(paramsFromRobot.pictureVOs):
        url = pictureVO.url

        if isMock:
            # 本地图片
            cv_image = cv2.imread(url)
            # cv_image = cv2.rotate(cv_image, cv2.ROTATE_180)
            # cv2.imwrite(f"app/test_pic_res/cv_image_{index}.png", cv_image)
        else:
            # OSS存储的图片
            cv_image = oss_init.oss.get_picture_from_oss(url)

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
        image_names_dict[str(pictureVO.layerorder)] = pictureVO.url[-19:-4]
    for i in range(len(cv_image_dict)):
        if (
            image_names_dict[str(i + 1)][0:4] in global_var.globalVar.get_rotate_line()
            and paramsFromRobot.layer in [1, 2, 3, 4]
            and not isMock
        ):
            cv_image_list.append(
                cv2.rotate(cv_image_dict[str(i + 1)], cv2.ROTATE_90_CLOCKWISE)
            )
        else:
            cv_image_list.append(cv_image_dict[str(i + 1)])
        image_names_list.append(image_names_dict[str(i + 1)])
    # 调用主处理函数
    book_spine_text_dict = main_process_ocr_v2(cv_image_list, image_names_list)
    # book_spine_text_dict = main_process_ocr(cv_image_list,image_names_list)
    params = {
        "shelfCode": paramsFromRobot.shelfCode,
        "layer": paramsFromRobot.layer,
        "bookUids": list(book_spine_text_dict.values()),
        "uniqueId": paramsFromRobot.uniqueId,
    }
    print(params)
    resp = requests.post(
        global_var.globalVar.get_baseline_url()
        + global_var.globalVar.get_upload_result_url(),
        json=params,
        proxies={},
    )
    logger.info(f"resp:{resp.text}")
    return book_spine_text_dict


def main_process_ocr_v2(cv_image_list, image_names_list):
    """
    主处理函数
    Args:
        cv_image_list: 图片列表
        image_names_list: 图片名称列表
    Returns:
        bookuuids: 视觉识别号列表（排序后）
    """
    # 初始化字典
    shelfLocInfer_area_dict = {}
    shelfLoc_pic_dict = {}
    matrix_dict = {}
    logger.info(f"start decode {image_names_list}")
    # step 1 计算图书所在区域
    logger.info("step 1 计算图书所在区域")
    for index, image in enumerate(cv_image_list):
        cv2.imwrite(f"app/test_pic_res/image_{index}.png", image)
    shelfLocInfer_model = models.get_model("ShelfLocYolo")
    for index, image in enumerate(cv_image_list):
        shelfLocData = shelfLocInfer_model(image)
        if len(shelfLocData) > 1:
            if index == 0:
                shelfLocInfer_area_dict[str(index)] = shelfLocData[-1]
            elif index == len(cv_image_list) - 1:
                shelfLocInfer_area_dict[str(index)] = shelfLocData[0]
            else:
                shelfLocInfer_area_dict[str(index)] = server_utils.merge_boxes(
                    shelfLocData[0], shelfLocData[-1]
                )
        elif len(shelfLocData) == 1:
            shelfLocInfer_area_dict[str(index)] = shelfLocData[0]
        else:
            shelfLocInfer_area_dict[str(index)] = None
    # # step 1.2 将图书所在区域裁下来
    # for index, image in enumerate(cv_image_list):
    #     if shelfLocInfer_area_dict[str(index)] is not None:
    #         info = shelfLocInfer_area_dict[str(index)]
    #         shelfLoc_pic_dict[str(index)] = image[info[0][1]:info[2][1], info[0][0]:info[1][0]]
    #         cv2.imwrite(f"app/test_pic_res/shelfLoc_pic_{index}.png", shelfLoc_pic_dict[str(index)])
    #     else:
    #         shelfLoc_pic_dict[str(index)] = None
    # step 2 计算重叠情况
    # 只有一张图的情况直接跳过
    logger.info("step 2 计算重叠情况")
    not_overlap_area_dict = {}
    xfeat_model = models.get_model("Xfeat")
    if len(cv_image_list) != 1:
        for i in range(len(cv_image_list) - 1):
            xfeat_result = xfeat_model([cv_image_list[i], cv_image_list[i + 1]])
            box = xfeat_result["box"]
            matrix = xfeat_result["matrix"]
            angle = xfeat_result["angle"]
            if angle > 75 and angle < 105:
                not_overlap_area_dict[str(i + 1)] = box
                matrix_dict[str(i + 1)] = matrix
            else:
                not_overlap_area_dict[str(i + 1)] = None
    # 第一张图无重叠区域，结果为整张图片的四个角
    not_overlap_area_dict["0"] = np.float32(
        [[0, 0], [0, 2160], [3840, 2160], [3840, 0]]
    ).reshape(-1, 1, 2)

    # show Result
    for i in range(len(cv_image_list)):
        show_image = cv_image_list[i].copy()
        # print(f"not_overlap_area_dict[str(i)]:{not_overlap_area_dict[str(i)]}")
        cv2.polylines(
            show_image, [np.int32(not_overlap_area_dict[str(i)])], True, (0, 0, 255), 2
        )
        cv2.imwrite(f"app/test_pic_res/not_overlap_area_{i}.png", show_image)

    for i in range(len(cv_image_list)):
        show_image = cv_image_list[i].copy()
        cv2.polylines(
            show_image, [shelfLocInfer_area_dict[str(i)]], True, (0, 0, 255), 2
        )
        cv2.imwrite(f"app/test_pic_res/shelfLocInfer_area_{i}.png", show_image)

    unique_area_dict = {}
    for index, image in enumerate(cv_image_list):
        if shelfLocInfer_area_dict[str(index)] is None:
            unique_area_dict[str(index)] = None
            logger.info(f"shelfLocInfer_area_dict[{str(index)}] is None")
        else:
            unique_area = server_utils.get_intersection_area(
                image,
                not_overlap_area_dict[str(index)],
                shelfLocInfer_area_dict[str(index)],
            )
            logger.info(f"unique_area[{str(index)}] is {unique_area}")
            unique_area_dict[str(index)] = unique_area
            # logger.info(f"unique_area_dict[{str(index)}] is {unique_area_dict[str(index)]}")
        # 此处存在none，即为非重叠区域没有图书，后续直接跳过即可无异常
        if unique_area_dict[str(index)] is None:
            continue
    # show Result
    for i in range(len(cv_image_list)):
        show_image = cv_image_list[i].copy()
        if unique_area_dict[str(i)] is None:
            logger.info(f"unique_area_dict[{str(i)}] is None")
            continue
        cv2.polylines(
            show_image, [np.int32(unique_area_dict[str(i)])], True, (0, 0, 255), 2
        )
        cv2.imwrite(f"app/test_pic_res/unique_area_{i}.png", show_image)
    # step 3 分割书脊
    logger.info("step 3 分割书脊")
    book_spine_model = models.get_model("BookSpine")
    book_spine_boxes_dict = {}
    for index, image in enumerate(cv_image_list):
        if str(index) not in unique_area_dict or unique_area_dict[str(index)] is None:
            continue
        book_spine_boxs = book_spine_model(image)

        book_spine_boxes_dict[str(index)] = []
        for book_spine_box in book_spine_boxs:
            # 判断书脊是否在书架区域
            # 书籍必须在书架区域内部，与书架区域相交是无效的
            if (
                server_utils.is_within_unique_area(
                    book_spine_box, shelfLocInfer_area_dict[str(index)]
                )
                == 2
            ):
                # 判断书脊是否在非重叠区域
                # 书籍可以与非重叠区域相交，但是不能在非重叠区域外部
                if server_utils.is_within_unique_area(
                    book_spine_box, unique_area_dict[str(index)]
                ) in [1, 2]:
                    book_spine_boxes_dict[str(index)].append(book_spine_box)

                    # 如果存在上一张图片的书脊，则需要判断是否与上一张图片的书脊重叠
                    if (
                        index > 0
                        and len(book_spine_boxes_dict.get(str(index - 1), [])) > 0
                    ):
                        # 将书脊转换到上一张图片的坐标系
                        points_in_A = server_utils.transform_points_to_source(
                            book_spine_box, np.linalg.inv(matrix_dict[str(index)])
                        )
                        # 判断是否与上一张图片的书脊重叠
                        for book_spine_box_tmp in book_spine_boxes_dict[str(index - 1)]:
                            # 如果重叠，则删除上一张图片的书脊
                            if server_utils.is_within_unique_area(
                                book_spine_box_tmp, points_in_A
                            ) in [1, 2]:
                                book_spine_boxes_dict[str(index - 1)] = [
                                    x
                                    for x in book_spine_boxes_dict[str(index - 1)]
                                    if not np.array_equal(x, book_spine_box_tmp)
                                ]

    # 对每张图片中的书脊框进行排序
    """
    书脊区域字典
    book_spine_boxes_dict 
    """

    for index in range(len(cv_image_list)):
        if str(index) in book_spine_boxes_dict:  # 确保列表不为空
            # 按照中心x坐标排序
            book_spine_boxes_dict[str(index)] = sorted(
                book_spine_boxes_dict[str(index)], key=server_utils.get_box_center_x
            )

    # 对所有书脊进行裁剪
    """
    所有裁剪的书脊
    all_cropped_spines_list 
    所有裁剪的书脊字典
    all_cropped_spines_dict -> {real_index: croped_book_spine}
    """
    all_cropped_spines_dict = {}
    all_cropped_spines_list = []
    # show

    for index in range(len(cv_image_list)):
        show_image = cv_image_list[index].copy()
        if str(index) in book_spine_boxes_dict:  # 确保列表不为空
            cropped_images = server_utils.crop_book_spine(
                cv_image_list[index], book_spine_boxes_dict[str(index)]
            )
            # show
            for book_spine_box in book_spine_boxes_dict[str(index)]:
                cv2.polylines(
                    show_image, [np.int32(book_spine_box)], True, (0, 0, 255), 2
                )
            all_cropped_spines_list.extend(cropped_images)
            # show
            cv2.imwrite(f"app/test_pic_res/book_spine_boxs_{index}.png", show_image)

    for index, croped_book_spine in enumerate(all_cropped_spines_list):
        all_cropped_spines_dict[str(index)] = croped_book_spine
        cv2.imwrite(
            f"app/test_pic_res/croped_book_spine_{index}.png", croped_book_spine
        )

    """
    ocr+书脊信息分类
    """
    result_dict = {}
    uuid_dict = {}
    callno_res_dict = {}
    callnodet_model = models.get_model("Callnodet")
    faiss_model = models.get_model("Faiss")
    for index, croped_book_spine in enumerate(all_cropped_spines_dict.values()):
        cv2.imwrite(
            f"app/test_pic_res/croped_book_spine_{index}.png", croped_book_spine
        )
        det_res = callnodet_model(croped_book_spine)
        logger.info(f"index:{index}, det_res:{det_res}")
        if det_res.get("callno") != "":
            callno_text_similar = faiss_model(
                {"text": det_res.get("callno"), "type": "callno"}
            )
        else:
            callno_text_similar = {
                "bookname_dict": {},
                "barcode_dict": {},
                "callno_dict": {},
            }
        if det_res.get("title") != "":
            book_spine_text_similar = faiss_model(
                {"text": det_res.get("title"), "type": "bookname"}
            )
        else:
            book_spine_text_similar = {
                "bookname_dict": {},
                "barcode_dict": {},
                "callno_dict": {},
            }
        if det_res.get("callno") == "" and det_res.get("title") == "":
            continue
        # 索书号
        callno_similar_set = set(callno_text_similar.get("bookname_dict", {}).values())
        # 书脊文字
        bookname_similar_set = set(
            book_spine_text_similar.get("bookname_dict", {}).values()
        )
        similar_paired = list(callno_similar_set & bookname_similar_set)
        # 存在交集
        # if len(similar_paired) > 0:
        #     logger.info(f"similar_paired:{similar_paired}")
        #     dist_nearest = 0
        #     for similar_item in similar_paired:
        #         dist_l = server_utils.jaccard_similarity(det_res.get("title"), similar_item)
        #         if dist_l > dist_nearest:
        #             dist_nearest = dist_l
        #             result_dict[str(index)] = similar_item
        #             callno_res_dict[str(index)] = callno_text_similar.get("callno_dict", {}).get(server_utils.find_key(callno_text_similar.get("bookname_dict", {}), similar_item))
        # else:
        dist_nearest = 0
        target_list = []
        # 先查看纯中文和中文+英文的两个匹配结果是否有交集
        # 此策略还有待验证是否能提高准确率
        # 存在此消彼长的情况
        # 暂时直接用去掉英文的匹配
        # if len(similar_paired_pureCHN) > 0:
        #     target_list = similar_paired_pureCHN
        # else:
        #     target_list = book_spine_text_similar.get("bookname_dict", {}).values()
        target_list = book_spine_text_similar.get("callno_dict", {}).values()
        for similar_item in target_list:
            dist_l = server_utils.jaccard_similarity(
                det_res.get("callno"), similar_item
            )
            if dist_l > dist_nearest:
                dist_nearest = dist_l
                result_dict[str(index)] = similar_item
                callno_res_dict[str(index)] = book_spine_text_similar.get(
                    "callno_dict", {}
                ).get(
                    server_utils.find_key(
                        book_spine_text_similar.get("callno_dict", {}), similar_item
                    )
                )
        for index, result in callno_res_dict.items():
            uid_ready_list = []
            resp = requests.post(
                global_var.globalVar.get_baseline_url()
                + global_var.globalVar.get_select_uid_url()
                + result
            )
            if resp.status_code == 200:
                simplebook_list = resp.json().get("data", [])
                for simplebook in simplebook_list:
                    uid_ready_list.append(simplebook.get("uid"))
            for uid in uid_ready_list:
                if uid in uuid_dict.values():
                    continue
                else:
                    uuid_dict[str(index)] = uid
                    break
            if str(index) not in uuid_dict or uuid_dict[str(index)] is None:
                uuid_dict[str(index)] = uid_ready_list[0]
        # logger.info(str(index))
        logger.info(
            f"index:{index}, result_dict:{result_dict[str(index)]}, uuid_dict:{uuid_dict[str(index)]}"
        )
    return uuid_dict


def main_process_ocr(cv_image_list, image_names_list):
    """
    主处理函数
    Args:
        cv_image_list: 图片列表
        image_names_list: 图片名称列表
    Returns:
        bookuuids: 视觉识别号列表（排序后）
    """
    logger.info(f"start decode {image_names_list}")
    # 初始化字典
    # 非重叠区域字典
    not_overlap_area_dict = {}
    # 变换矩阵字典
    trans_matrix_dict = {}
    # 书脊区域字典
    shelfLocInfer_area_dict = {}
    # 唯一区域字典
    unique_area_dict = {}
    # 所有裁剪的书脊
    all_cropped_spines_list = []
    # 所有裁剪的书脊字典
    all_cropped_spines_dict = {}
    # 索书号字典
    callno_dict = {}
    # 结果字典, 展示用
    result_dict = {}
    # 结果字典, 返回用
    uuid_dict = {}

    logger.info("step 1 计算非重叠区域")
    """
    非重叠区域字典
    not_overlap_area_dict 
    变换矩阵字典
    trans_matrix_dict 
    """
    for i in range(len(cv_image_list) - 1):
        logger.info(f"计算非重叠区域{i}和{i + 1}")
        # 求出非重叠区域
        # print(f"size:{len(cv_image_list)}")
        not_overlap_area, trans_matrix = get_not_overlap_area(
            cv_image_list[i], cv_image_list[i + 1]
        )
        not_overlap_area_dict[str(i + 1)] = not_overlap_area
        trans_matrix_dict[str(i + 1)] = trans_matrix
    # 第一张图无重叠区域，结果为整张图片的四个角
    not_overlap_area_dict["0"] = np.float32(
        [[0, 0], [0, 2160], [3840, 2160], [3840, 0]]
    ).reshape(-1, 1, 2)
    # End
    # show Result
    for i in range(len(cv_image_list)):
        show_image = cv_image_list[i].copy()
        # print(f"not_overlap_area_dict[str(i)]:{not_overlap_area_dict[str(i)]}")
        cv2.polylines(
            show_image, [np.int32(not_overlap_area_dict[str(i)])], True, (0, 0, 255), 2
        )
        cv2.imwrite(f"app/test_pic_res/not_overlap_area_{i}.png", show_image)

    logger.info("step 2 书脊区域推理")
    """
    书脊区域字典
    shelfLocInfer_area_dict 
    """
    shelfLocInfer_model = models.get_model("ShelfLocYolo")
    for index, image in enumerate(cv_image_list):
        shelfLocData = shelfLocInfer_model(image)
        if len(shelfLocData) > 1:
            if index == 0:
                shelfLocInfer_area_dict[str(index)] = shelfLocData[-1]
            elif index == len(cv_image_list) - 1:
                shelfLocInfer_area_dict[str(index)] = shelfLocData[0]
            else:
                shelfLocInfer_area_dict[str(index)] = server_utils.merge_boxes(
                    shelfLocData[0], shelfLocData[-1]
                )
        elif len(shelfLocData) == 1:
            shelfLocInfer_area_dict[str(index)] = shelfLocData[0]
        else:
            shelfLocInfer_area_dict[str(index)] = None
    # End
    # show Result
    for i in range(len(cv_image_list)):
        show_image = cv_image_list[i].copy()
        cv2.polylines(
            show_image, [shelfLocInfer_area_dict[str(i)]], True, (0, 0, 255), 2
        )
        cv2.imwrite(f"app/test_pic_res/shelfLocInfer_area_{i}.png", show_image)

    logger.info("step 3 求非重叠区域与书脊区域的交集")
    """
    唯一区域字典
    unique_area_dict 
    """
    for index, image in enumerate(cv_image_list):
        if shelfLocInfer_area_dict[str(index)] is None:
            unique_area_dict[str(index)] = None
        else:
            unique_area_dict[str(index)] = server_utils.get_intersection_area(
                image,
                not_overlap_area_dict[str(index)],
                shelfLocInfer_area_dict[str(index)],
            )
        # 此处存在none，即为非重叠区域没有图书，后续直接跳过即可无异常
        if unique_area_dict[str(index)] is None:
            continue

    logger.info("step 4 对所有书脊进行分割")
    """
    书脊区域字典
    book_spine_boxes_dict 
    """
    book_spine_model = models.get_model("BookSpine")
    book_spine_boxes_dict = {}
    for index, image in enumerate(cv_image_list):
        if unique_area_dict[str(index)] is None:
            continue
        book_spine_boxs = book_spine_model(image)
        book_spine_boxes_dict[str(index)] = []
        for book_spine_box in book_spine_boxs:
            # 判断书脊是否在书架区域
            # 书籍必须在书架区域内部，与书架区域相交是无效的
            if (
                server_utils.is_within_unique_area(
                    book_spine_box, shelfLocInfer_area_dict[str(index)]
                )
                == 2
            ):
                # 判断书脊是否在非重叠区域
                # 书籍可以与非重叠区域相交，但是不能在非重叠区域外部
                if server_utils.is_within_unique_area(
                    book_spine_box, unique_area_dict[str(index)]
                ) in [1, 2]:
                    book_spine_boxes_dict[str(index)].append(book_spine_box)
                    # 如果存在上一张图片的书脊，则需要判断是否与上一张图片的书脊重叠
                    if index > 0 and len(book_spine_boxes_dict.get(str(index - 1))) > 0:
                        # 将书脊转换到上一张图片的坐标系
                        points_in_A = server_utils.transform_points_to_source(
                            book_spine_box, trans_matrix_dict[str(index)]
                        )
                        # 判断是否与上一张图片的书脊重叠
                        for book_spine_box_tmp in book_spine_boxes_dict[str(index - 1)]:
                            # 如果重叠，则删除上一张图片的书脊
                            if server_utils.is_within_unique_area(
                                book_spine_box_tmp, points_in_A
                            ) in [1, 2]:
                                book_spine_boxes_dict[str(index - 1)] = [
                                    x
                                    for x in book_spine_boxes_dict[str(index - 1)]
                                    if not np.array_equal(x, book_spine_box_tmp)
                                ]
    # 对每张图片中的书脊框进行排序
    """
    书脊区域字典
    book_spine_boxes_dict 
    """
    for index in range(len(cv_image_list)):
        if str(index) in book_spine_boxes_dict:  # 确保列表不为空
            # 按照中心x坐标排序
            book_spine_boxes_dict[str(index)] = sorted(
                book_spine_boxes_dict[str(index)], key=server_utils.get_box_center_x
            )

    # 对所有书脊进行裁剪
    """
    所有裁剪的书脊
    all_cropped_spines_list 
    所有裁剪的书脊字典
    all_cropped_spines_dict -> {real_index: croped_book_spine}
    """
    for index in range(len(cv_image_list)):
        if str(index) in book_spine_boxes_dict:  # 确保列表不为空
            cropped_images = server_utils.crop_book_spine(
                cv_image_list[index], book_spine_boxes_dict[str(index)]
            )
            all_cropped_spines_list.extend(cropped_images)
    for index, croped_book_spine in enumerate(all_cropped_spines_list):
        all_cropped_spines_dict[str(index)] = croped_book_spine

    # 定位索书号
    """
    索书号字典
    callno_dict -> {real_index: callno_boxes}
    """
    callnoloc_model = models.get_model("CallNoLoc")
    for index, croped_book_spine in enumerate(all_cropped_spines_dict.values()):
        callno_boxes = callnoloc_model(croped_book_spine)
        # 此处可能需要优化callno的处理，识别并不完全准确
        callno_dict[str(index)] = callno_boxes

    # 对书脊图像、索书号进行OCR
    # 并进行结果匹配
    """
    书脊图像字典
    book_spine_image_dict -> {real_index: book_spine_image}
    索书号字典
    callno_dict -> {real_index: callno_boxes}
    结果字典
    result_dict -> {real_index: result}
    """
    logger.info("step 5 对书脊图像、索书号进行OCR")
    ocr_model = models.get_model("OCR")
    faiss_model = models.get_model("Faiss")
    for index, croped_book_spine in enumerate(all_cropped_spines_dict.values()):
        cv2.imwrite(
            f"app/test_pic_res/croped_book_spine_{index}.png", croped_book_spine
        )
        callno_text = ""
        # 遍历多行索书号
        if callno_dict[str(index)] is not None and len(callno_dict[str(index)]) > 0:
            # logger.info(f"callno_dict[str(index)]:{callno_dict[str(index)]}")
            # logger.info(f"croped_book_spine:{croped_book_spine.shape}")
            callno_images = server_utils.crop_callno_image(
                croped_book_spine, callno_dict[str(index)]
            )
            for callno_image in callno_images:
                # 对索书号进行OCR
                cv2.imwrite(f"app/test_pic_res/callno_image_{index}.png", callno_image)
                # logger.info(f"callno_image:{callno_image.shape}")
                callno_text += ocr_model(callno_image)
        # 对书脊图像进行OCR
        book_spine_text = ""
        book_spine_text = ocr_model(croped_book_spine)

        if callno_text == "" and book_spine_text == "":
            result_dict[str(index)] = ""
            continue

        # 找相似信息 topk=20
        # 索书号
        if callno_text != "":
            # 对索书号进行Faiss匹配
            callno_text_similar = faiss_model({"text": callno_text, "type": "callno"})
        else:
            callno_text_similar = {
                "bookname_dict": {},
                "barcode_dict": {},
                "callno_dict": {},
            }
        # 书脊文字
        if book_spine_text != "":
            book_spine_text_similar = faiss_model(
                {"text": book_spine_text, "type": "bookname"}
            )
            # book_spine_text_similar_pureCHN = faiss_model({
            #     "text": re.sub('[^\u4e00-\u9fa5]+', '', book_spine_text),
            #     "type": "bookname_pureCHN"
            # })
        else:
            book_spine_text_similar = {
                "bookname_dict": {},
                "barcode_dict": {},
                "callno_dict": {},
            }
            # book_spine_text_similar_pureCHN = {
            #     "bookname_dict": {},
            #     "barcode_dict": {},
            #     "callno_dict": {}
            # }
        # 索书号
        callno_similar_set = set(callno_text_similar.get("bookname_dict", {}).values())
        # 书脊文字
        bookname_similar_set = set(
            book_spine_text_similar.get("bookname_dict", {}).values()
        )
        bookname_similar_callno_set = set(
            book_spine_text_similar.get("callno_dict", {}).values()
        )
        # bookname_similar_pureCHN_set = set(book_spine_text_similar_pureCHN.get("bookname_dict", {}).values())
        # 是否存在交集
        similar_paired = list(callno_similar_set & bookname_similar_set)
        # similar_paired_pureCHN = list(callno_similar_set & bookname_similar_pureCHN_set)

        # 存在交集
        if len(similar_paired) > 0:
            dist_nearest = 0
            for similar_item in similar_paired:
                dist_l = server_utils.jaccard_similarity(book_spine_text, similar_item)
                if dist_l > dist_nearest:
                    dist_nearest = dist_l
                    result_dict[str(index)] = similar_item
        # 不存在交集，从书目里先筛选索书号相似的
        # elif callno_text != "":
        #     dist_nearest = 0
        #     for similar_item in book_spine_text_similar.get("callno_dict", {}).values():
        #         # 如果索书号不为空，则先匹配索书号最相似的
        #         dist_l = server_utils.jaccard_similarity(callno_text, similar_item)
        #         if dist_l > dist_nearest:
        #             dist_nearest = dist_l
        #             result_dict[str(index)] = book_spine_text_similar.get("bookname_dict", {}).get(server_utils.find_key(book_spine_text_similar.get("callno_dict", {}), similar_item))

        # 不存在交集，优先书脊文字
        else:
            dist_nearest = 0
            target_list = []
            # 先查看纯中文和中文+英文的两个匹配结果是否有交集
            # 此策略还有待验证是否能提高准确率
            # 存在此消彼长的情况
            # 暂时直接用去掉英文的匹配
            # if len(similar_paired_pureCHN) > 0:
            #     target_list = similar_paired_pureCHN
            # else:
            #     target_list = book_spine_text_similar.get("bookname_dict", {}).values()
            target_list = book_spine_text_similar.get("bookname_dict", {}).values()
            for similar_item in target_list:
                dist_l = server_utils.jaccard_similarity(book_spine_text, similar_item)
                if dist_l > dist_nearest:
                    dist_nearest = dist_l
                    result_dict[str(index)] = similar_item
                    uuid_dict[str(index)] = book_spine_text_similar.get(
                        "barcode_dict", {}
                    ).get(
                        server_utils.find_key(
                            book_spine_text_similar.get("bookname_dict", {}),
                            similar_item,
                        )
                    )
        logger.info(str(index))
        logger.info(f"{index}:{result_dict[str(index)]}")
    return uuid_dict
