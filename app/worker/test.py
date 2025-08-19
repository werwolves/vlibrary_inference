import logging
import os

import cv2
import numpy as np
import requests
from step_processor import (
    book_spine_infer,
    crop_book_spine_infer,
    get_uuid,
    ocr_spine_infer,
    overlap_area_infer,
    pair_bookinfo,
    shelf_loc_infer,
    unique_area_calculate,
)


def test_health():
    # url = "http://10.248.190.224:8123/health"
    url = "http://10.248.190.243:8123/health"
    response = requests.get(url)
    print(response.text)


# 配置日志
def setup_logger():
    # 获取logger
    logger = logging.getLogger("uvicorn")

    # 移除所有现有的处理器
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # 设置日志级别
    logger.setLevel(logging.DEBUG)

    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)

    # 创建格式化器
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    console_handler.setFormatter(formatter)

    # 添加处理器到logger
    logger.addHandler(console_handler)

    # 防止日志传递给父级logger
    logger.propagate = False

    return logger


"""
工具类
"""


def read_image(path: str) -> np.ndarray:
    return cv2.imread(path)


def read_image_list(path: str) -> list[np.ndarray]:
    image_list = []
    for file in sorted(os.listdir(path)):
        image_list.append(read_image(os.path.join(path, file)))
    return image_list


"""
测试函数
"""


def test_shelf_loc_infer():
    isShow = True
    taskid = "test-00000000"
    test_pic_path = "test/test_pic/shelf_pic"
    for shelfCode in sorted(os.listdir(test_pic_path)):
        for layer in sorted(os.listdir(os.path.join(test_pic_path, shelfCode))):
            cv_image_list = read_image_list(
                os.path.join(test_pic_path, shelfCode, layer)
            )

            shelf_loc_infer(cv_image_list, shelfCode, layer, isShow, taskid)


def test_overlap_area_infer():
    isShow = True
    taskid = "test-00000000"
    test_pic_path = "test/test_pic/shelf_pic"
    for shelfCode in sorted(os.listdir(test_pic_path)):
        for layer in sorted(os.listdir(os.path.join(test_pic_path, shelfCode))):
            cv_image_list = read_image_list(
                os.path.join(test_pic_path, shelfCode, layer)
            )

            overlap_area_infer(cv_image_list, shelfCode, layer, isShow, taskid)


def test_unique_area_calculate():
    isShow = True
    taskid = "test-00000000"
    test_pic_path = "test/test_pic/shelf_pic"
    for shelfCode in sorted(os.listdir(test_pic_path)):
        for layer in sorted(os.listdir(os.path.join(test_pic_path, shelfCode))):
            cv_image_list = read_image_list(
                os.path.join(test_pic_path, shelfCode, layer)
            )
            shelfLocInfer_area_dict = shelf_loc_infer(
                cv_image_list, shelfCode, layer, isShow, taskid
            )
            not_overlap_area_dict, matrix_dict = overlap_area_infer(
                cv_image_list, shelfCode, layer, isShow, taskid
            )
            unique_area_calculate(
                cv_image_list,
                shelfCode,
                layer,
                shelfLocInfer_area_dict,
                not_overlap_area_dict,
                isShow,
                taskid,
            )


def test_book_spine_infer():
    isShow = True
    taskid = "test-00000000"
    test_pic_path = "test/test_pic/shelf_pic"
    for shelfCode in sorted(os.listdir(test_pic_path)):
        for layer in sorted(os.listdir(os.path.join(test_pic_path, shelfCode))):
            cv_image_list = read_image_list(
                os.path.join(test_pic_path, shelfCode, layer)
            )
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
            book_spine_infer(
                cv_image_list,
                shelfCode,
                layer,
                shelfLocInfer_area_dict,
                unique_area_dict,
                matrix_dict,
                isShow,
                taskid,
            )


def test_crop_book_spine_infer():
    isShow = True
    taskid = "test-00000000"
    test_pic_path = "test/test_pic/shelf_pic"
    for shelfCode in sorted(os.listdir(test_pic_path)):
        for layer in sorted(os.listdir(os.path.join(test_pic_path, shelfCode))):
            cv_image_list = read_image_list(
                os.path.join(test_pic_path, shelfCode, layer)
            )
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


def test_ocr_spine_infer():
    isShow = True
    taskid = "test-00000000"
    test_pic_path = "test/test_pic/shelf_pic"
    for shelfCode in sorted(os.listdir(test_pic_path)):
        for layer in sorted(os.listdir(os.path.join(test_pic_path, shelfCode))):
            cv_image_list = read_image_list(
                os.path.join(test_pic_path, shelfCode, layer)
            )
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
                isShow,
                taskid,
            )


def test_ocr_spine_infer_single():
    isShow = True
    taskid = "test-00000001"
    shelfCode = "singletest"
    layer = "01"
    image_path = "/Users/songtao/PycharmProjects/vlibrary_inference/test/test_pic_res/test-00000002/031702001/01/crop_book_spine_53.png"
    cv_image = read_image(image_path)
    book_spine_boxes_dict = {"0": cv_image}
    ocr_spine_boxes_dict = ocr_spine_infer(
        book_spine_boxes_dict,
        shelfCode,
        layer,
        isShow,
        taskid,
    )
    paired_bookname, paired_callno = pair_bookinfo(
        ocr_spine_boxes_dict, shelfCode, layer, isShow, taskid
    )
    uuid_list = []
    uuid_ready_list = get_uuid(paired_callno)
    for uuid in uuid_ready_list:
        if uuid in uuid_list and len(uuid_ready_list) > 1:
            continue
        else:
            uuid_list.append(uuid)
            break
    logger.info(f"uuid_list:{uuid_list}")


def test_all():
    isShow = True
    taskid = "test-20250814"
    
    done_task_dir = r"E:\RFID\projects\songtao_jiaojie\company_gitlab\vlibrary_inference\test\test_pic_res\{}".format(taskid)

    if not os.path.exists(done_task_dir):
        os.makedirs(done_task_dir)

    
    
    done_task_list = []
    for i in os.listdir(done_task_dir):
        done_task_list.append(i)
    done_task_list = done_task_list[:-1]
    logger.info(f"done_task_list:{done_task_list}")

    
    
    # test_pic_path = "test/test_pic/shelf_pic"
    # test_pic_path = r"test/test_pic/sh-east/"
    # test_pic_path = r"test/test_pic/sh-east"
    # test_pic_path = r"test/test_pic/sh-east"
    # test_pic_path = r"test/test_pic/hefei_7_17"
    # test_pic_path = r"test/test_pic/hefei-rg-7-11"
    # test_pic_path = r"test/test_pic/hefei_tot/7_17"
    # test_pic_path = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images\20250723"
    # test_pic_path = r"D:\360MoveData\Users\87486\Desktop\hetu"
    test_pic_path = r"E:\RFID\projects\songtao_jiaojie\sigmodel_test\downloaded_images-hefei-20250807-L6\20250807"
    for shelfCode in sorted(os.listdir(test_pic_path)):
        # if shelfCode != "06010302001":
        #     continue
        if shelfCode in done_task_list:
            logger.info(f"skip shelfCode:{shelfCode}")
            continue
        
        for layer in sorted(os.listdir(os.path.join(test_pic_path, shelfCode))):
            # if layer != "03":
            #     continue
            logger.info(f"======================shelfCode:{shelfCode},layer:{layer}")
            uuid_list = []  # ===================> 在每一层的 识别中 重新建立 一个uuid列表
            cv_image_list = read_image_list(
                os.path.join(test_pic_path, shelfCode, layer)
            )
            
            """
            # 层架定位 矩形box
            shelfLocInfer_area_dict["0"] =  array([[ 639,  450],
                                                    [2621,  450],
                                                    [2621, 1926],
                                                    [ 639, 1926]])
            shelfLocInfer_area_dict["1"] 
            """
            shelfLocInfer_area_dict = shelf_loc_infer(
                cv_image_list, shelfCode, layer, isShow, taskid
            )
            """ 该图像唯一的区域 矩形box
            第0个图像的区域为整图区域
            第1个图像的区域为与0个图像无重叠区域
            ...
            not_overlap_area_dict["0"] = [[0., 0.],[0.,2160.],[3840., 2160.],[3840.,    0.]]     
            
            """
            not_overlap_area_dict, matrix_dict = overlap_area_infer(
                cv_image_list, shelfCode, layer, isShow, taskid
            )
            """ 矩形box
            层架定位  交集  每个图像的唯一区域  = unique_area_dict
            unique_area_dict["0"] = array([[ 639.,  450.],
                                            [ 639., 1927.],
                                            [2622., 1927.],
                                            [2622.,  450.]], dtype=float32)
            
            """
            unique_area_dict = unique_area_calculate(
                cv_image_list,
                shelfCode,
                layer,
                shelfLocInfer_area_dict,
                not_overlap_area_dict,
                isShow,
                taskid,
            )
            # 已优化 --- 采用剪切后的层架图像作为 书脊定位 推理的图像，然后再还原图像的坐标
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
            #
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
            """
            most_similar_callno_dict:{"0":"callno内容","1":"callno内容",....}   ====> 对一层的书， 做 索书号到条码号（uid）的映射!!!
            """
            # for key, value in most_similar_callno_dict.items():
            #     this_callno_match_uid_flag = False
            #     uuid_ready_list = get_uuid(value)  # 求该索书号对应的uid列表
            #     for uuid in uuid_ready_list:
            #         if uuid in uuid_list and len(uuid_ready_list) > 1:
            #             logger.info(f"uuid:{uuid} is used...")
            #             continue
            #         else:
            #             uuid_list.append(uuid)
            #             this_callno_match_uid_flag = True
            #             break
            #     if not this_callno_match_uid_flag:  
            #         logger.info(f"序号为{key}:{value}的图书, 无法匹配到uid")
            # output_folder = f"test/test_pic_res/{taskid}/{shelfCode}/{layer}/uid_rec.txt"
            # with open(output_folder,'w',encoding='utf-8') as writer:
            #     for uid in uuid_list:
            #         con = uid + "\n"
            #         writer.write(con)
            
            # logger.info(f"uuid_list:{uuid_list}")
            # logger.info(f"most_similar_callno_dict_len:{len(most_similar_callno_dict)}")
            # logger.info(f"uuid_list_len:{len(uuid_list)}")
            
            
            
            
            
            
            
            


if __name__ == "__main__":
    # 设置日志
    logger = setup_logger()
    logger.debug("开始测试...")

    # test_health()
    # test_shelf_loc_infer()
    # test_overlap_area_infer()
    # test_unique_area_calculate()
    # test_book_spine_infer()
    # test_crop_book_spine_infer()
    # test_ocr_spine_infer()
    # test_ocr_spine_infer_single()
    test_all()

    logger.debug("测试完成")
