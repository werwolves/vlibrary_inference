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
    send_result_to_baseline_vs,
    shelf_loc_infer,
    unique_area_calculate,
)

logger = logging.getLogger("uvicorn")
# ------------- 临时使用 题名2uid ------------------
title2uid = {'生如夏花': 987653261811, '小魔术师珊诺': 987653261812, '孟子': 987653261813, '中国少年儿童百科全书 科学 技术': 987653261814, '飞天小魔女 5 倒数第二封信': 987653261815, '未来成功人10Q全商培养 FQ 财商 激活你的财智基因': 987653261816, '昆虫记': 987653262043, '培养孩子的自我保护能力': 987653261818, '全球通史 1 史前至公元前500年 文明的曙光': 987653261819, '章鱼国的小时代 3 馋猫症候群 ': 987653261820, '小栗 托尼的冒险纪行 来去夏威夷': 987653261821, '四季成长路 春': 987653261822, '人生必去的餐厅': 987653261823, '大厨教你鸡怎么做最好吃': 987653261824, '吹牛大王历险记': 987653262063, '能 源工程概论': 987653261826, '中国历史故事 上古-西周': 987653261827, '暗夜协奏曲 3': 987653261828, '一生要了解的世界100个未解之谜': 987653261829, '慢性病穴位埋藏疗法': 987653261830, '有我在，没人敢 动你一根寒毛': 987653261831, '儿童沟通心理学': 987653261832, '悠久历史 太平盛世 历代盛世与开明之路': 987653261833, '先锋就是自由': 987653261834, '大学物理 下册': 987653261835, '遇见 生活中的小情调': 987653261836, '2007年最佳小故事排行榜 TOP100 励志卷': 987653261837, '跬步致和': 987653261838, '接纳 ': 987653261839, '小鲤鱼跳龙门': 987653261840, '桑贝 兰伯特先生': 987653261841, '方法对了，父母就省心了': 987653261842, '越学越聪明 地理其实很有趣': 987653261843, '北京 十三五 时期经济和社会发展热点问题': 987653261844, '探奇新能源': 987653261845, '才华是通行证': 987653261846, '爱在不经意 间': 987653261847, '成功卷 走投无路时，向上走': 987653261848, '最好的我 我做事不分心 让我专心致志的故事': 987653261849, '寂静的春天': 987653261850, '在灵魂居住的地方': 987653261851, '未来成功人10Q全商培养 CQ创意商 未来竞争，赢在创新': 987653261852, '这个小丫可真逗 2': 987653261853, '未来成功人10Q全商培养 LQ学商 学习就这么简单': 987653261854, '卓越员工高效工作法': 987653261855, '90后员工， 该怎么管？': 987653261856, '学生哲学枕边书': 987653261857, '产检，听医生怎么说': 987653261858, '成长与养成 花季序曲 七年级': 987653261859, '名师李铁刚教你做四季养生菜': 987653261860, '我的鸟书': 987653261861, '鲁滨孙漂流记': 987653261862, '摇曳的梦': 987653261863, '春钟': 987653261864, '眼科疾病防治手册': 987653261865, '超级题库 A 卷': 987653261866, '汤姆叔叔的小屋': 987653261867, '商务翻 译（汉译英）': 987653261868, '中国诗词鉴赏 无可奈何花落去': 987653261869, '让真爱洒满人间': 987653261870, '80后如何做好爸爸妈妈': 987653261871, '钧天广乐 古代十大名曲与内涵': 987653261872, '视觉天下 残酷的文明 军事百科': 987653261873, '我们为什么恨石油公司': 987653261874, '住房金融实用手册': 987653261875, '变着花样吃芡瓜': 987653261876, '浮生六记': 987653261877, '童年': 987653261926, '我这一辈子': 987653261879, '聂耳': 987653261880, '暗访 夜精灵': 987653261881, '满满': 987653261882, '中华优秀传统文化与语文教学': 987653261883, '尼尔斯骑鹅旅行记': 987653261884, '险境丛林60天': 987653261885, '不想恋爱': 987653261886, '寂寞是毒 也是解药': 987653261887, '找到的朋友': 987653261888, '养血生血健脑500方': 987653261889, '中国成语鉴赏（全8册） 厚积薄发': 987653261890, '我的BOSS叫恶狐': 987653261891, '别在该动脑子的时候动感情': 987653261892, '值得中学生珍藏的100篇随笔': 987653261893, '猎狗花鹰': 987653261894, '时光温暖倔强心': 987653261895, '小豆子爱上学 漂亮女生的秘密': 987653261896, '狮子座 再会，骄傲小时光': 987653261897, '家庭营养配餐指南': 987653261898, '没有教不好的孩子，只有不会教的父母': 987653261899, '倾听缪斯的絮语 中国当代唯美诗歌精选 以梦想的节奏': 987653261900, '中学生 传统国学素材大全': 987653261901, '探索史前的奥秘': 987653261902, '荣膺诺贝尔奖的名人故事': 987653261903, '我的高三非正常生活': 987653261904, '普通高等学校对口招生考试复习指导': 987653261905, '动物营养学 实验教程': 987653261906, '商战实践平台指导教程': 987653261907, '大学物理 下': 987653261908, '让低龄儿童从小爱上学习': 987653261909, '爱的教育': 987653261910, '君子报恩': 987653261911, '格列佛游记': 987653261919, '小屁孩上学记5 找啊找啊找朋友': 987653261913, '钢铁战士': 987653261914, '大学生英语阅读教程 第三册': 987653261915, '小熊维尼': 987653261916, '创新之路 培养耐心': 987653261917, '挑战诺贝尔 给你一把金钥匙': 987653261918, '小学1 培养孩子的良好习惯': 987653261920, '儿童情绪心理学': 987653261921, '浓的化不开': 987653261922, '探索自然界的神奇': 987653261923, '狂花': 987653261924, '裙摆是花开的地方 白羊座': 987653261925, '四级词汇 词根+联想记忆法 同步学练测': 987653261927, '徐志摩 诗传 只求最美的年华遇到你': 987653261928, '做最好的自己': 987653261929, '世界不层亏欠每一个努力的人': 987653261930, '中国诗词鉴赏 曾经沧海难为水': 987653261931, '中国诗词鉴赏 长风破浪会有时': 987653261932, '小学奥数 举一反三': 987653261933, '令人着迷的实验室 声音': 987653261934, '浪漫星语 金牛卷 别碰我的小倔强': 987653261935, '影响孩子一生的励志成长 榜样告诉我这样做': 987653261936, '看图写话': 987653261937, '影响孩子一生的励志成长 躺着思考不如站着行动': 987653261938, '春天环境布置 玩教具制作': 987653261939, '中华复兴之光 辉煌的书画艺术 雕刻神工技艺': 987653261940, '创业板上市 直通车': 987653261941, '好莱坞英文原声广播剧 阿拉斯加迷案': 987653261942, '川 剧入门与鉴赏': 987653261943, '比非常好还好 天才老板与非凡雇员': 987653261944, '神鸟': 987653261945, '卖火柴的小女孩': 987653261946, '尾巴点点和她的学生们': 987653261947, '真狼与假狼': 987653261948, '猫城记': 987653261949, '办法总比困难多': 987653261950, '杰出人物 千古忠良 千古贤臣与爱国爱民': 987653261951, '中小企业安全生产管理指南': 987653261952, '微波工程（第三版）': 987653261954, '情境 中的工作场所学习': 987653261955, '历史长河 养殖史话': 987653261956, '衣食天下 酒香千年': 987653261957, '汉语之魂 史册汗青': 987653261958, '物宝天下 瓷器故乡': 987653261959, '会鸣叫的沙子': 987653261960, '如何在数字时代如鱼得水': 987653261961, '如何思考男人和女人': 987653261962, '如何在数字时代如何得水': 987653261963, '第八个房子': 987653261964, '三字经': 987653261965, '千古美谈管鲍情': 987653261966, '无奋斗 不青春 不念过往 不畏将来': 987653261967, '呐喊 鲁迅名篇佳作': 987653261968, '细菌世界历险记': 987653261969, '99个吸引世界的天空探秘': 987653261970, '实验化学': 987653261971, '神奇钢笔水': 987653261972, '学生最爱读的阿凡提经典故事': 987653261973, '学生一定要知道的80位名人': 987653261974, '中学生每日一读 聆听落叶的倾诉': 987653261975, '无奋斗 不青春 你只是看起来很努力': 987653261976, '故宫里的大怪兽': 987653261977, '梨园谱系 潇湘梨园': 987653261978, '英语 修订版 第一册': 987653261979, '理解 应用与实践': 987653261980, '金工实习': 987653261981, '格林童话': 987653261982, '荒野的呼唤': 987653261983, '孩子 妈妈一定有办法': 987653261984, '外国儿童文学名作大观 童话寓言卷': 987653261985, '信仰之光 文化主体': 987653261986, '财富大家': 987653261987, '宋词三百首': 987653261988, '当左括号遇到右括号': 987653261989, '桨声灯影里的秦淮河': 987653261990, '淘气包马小跳 唐家小仙妹': 987653261991, '史记 精编普及版': 987653261992, '非常男生 最新版': 987653261993, '黄冈 小状元学习法 5 轻松写作业': 987653261994, '咱们工人有力量 诗歌作品集': 987653261995, '人生三境 看得开 拿得起 放得下': 987653261996, '人生命运选': 987653261997, '名医谈中老年保健与防治疾病': 987653261998, '不怕没机会，就怕没准备': 987653261999, '栗子! 栗子！': 987653262000, '煲一碗调神靓汤': 987653262001, '吃出美丽与健康': 987653262002, '一千零一夜': 987653262003, '全球通史5 欧洲的转折': 987653262004, '中国古代神话故事': 987653262005, '城南旧事': 987653262006, '亿年前的文明信息 史前文明新探': 987653262007, '论雷峰塔的倒掉 鲁迅名篇佳作': 987653262008, '世界尚未解开的 1001个艺术之谜': 987653262009, '大林和小林': 987653262010, '儒林外传': 987653262011, '一种美味': 987653262012, '爱迪生 最伟大的发明家': 987653262013, '红脖子': 987653262014, '2021 考研政治 形势与政策以及当代世界 经济与政治': 987653262015, '财富处方': 987653262016, '恋爱法则': 987653262017, '小故事中的大道理': 987653262018, '图解蒙特梭利教育法': 987653262019, '工程制图': 987653262020, '超级成功的我': 987653262021, '99个诱惑世界的寻珍找宝': 987653262022, '中国杂文 刘半农集': 987653262023, '再别康桥': 987653262024, '中都之魂 陈楚风韵': 987653262025, '塑造孩子完美一生的 365个睡前故事': 987653262026, '影视特效实战教程': 987653262027, '学会陪伴学会爱 家长学堂 六年级': 987653262028, '科学实验王 18 植物的器官': 987653262029, '喜马拉雅生存记': 987653262030, '后宫Ⅱ 甄嬛传': 987653262031, '科学发展  富民兴渝 重庆市第四次党代会精神学习读本': 987653262032, '男人来自火星 女人来自金星': 987653262033, '朝花夕拾': 987653262034, '积木城池': 987653262035, '健康长寿指南': 987653262036, '通风 中西医防 治': 987653262037, '中国杂文 胡适集': 987653262038, '智取双熊': 987653262039, '中小企业的信息管理与咨询服务': 987653262040, '追梦的水晶鞋': 987653262041, '中外名人名言': 987653262042, '新版 名牌小学入学全方案 学前综合测试': 987653262044, '我爱诵读 ': 987653262045, '小屁孩上学记 4 完美新学明': 987653262046, '案例教学的理论及其再我国的实践': 987653262047, '困难是成功的试金石': 987653262048, '妙趣横生的动物世界之3 动物与人类的恩怨情结': 987653262049, '国画风采 绘画方法体系与类别': 987653262050, '在家淘的世界': 987653262051, '离歌': 987653262052, '春': 987653262053, '小战马': 987653262054, '小时代2.0 虚铜时代 TINY TIMES 2.0': 987653262055, '超妖孽纸箱男友': 987653262056, '初中生满分作文 名师辅导大全': 987653262057, '真实妈妈的 12个养育秘诀': 987653262058, '不花钱教出好孩子': 987653262059, '插班生兄妹的秘密': 987653262060, '创业如何走直线 草根创业者的59种成功模式': 987653262061, '闪闪的红星': 987653262062, '恐龙真相': 987653262064, '学典明理': 987653262065, '楚辞经典': 987653262066, '传统美德 克己奉公': 987653262067, '千秋教化 刻印时代': 987653262068, '信仰之光 心灵之依': 987653262069, '机械加工应用数学': 987653262070, '小豆子爱上学 大人有时也淘气': 987653262071, '古建之魂 宝塔珍品 巧夺天工的非常古塔': 987653262072, '儿童百问百答 7 屎屁': 987653262073, '京城哥 ': 987653262074, '郁达夫': 987653262075, '十万个为什么 军事科技': 987653262076, '中学生每日一读 谢谢你走过我的生命': 987653262077, '班务任务双闭环管理法 中国航天辉班组管理纪实': 987653262078, '大学记 哈尔滨开放大学 2021版': 987653262079, '简爱': 987653262080, '绿山墙的安妮': 987653262081, ' 寻找生命种的光亮': 987653262082}

# ---------------------------------------------------

def interface_ocr_vs(ParamsFromVideostream, isMock=False):
    """ 改造适合视频流的方案 """
    # TODO:  需要继续改造中......
    isShow = False
    taskid, shelfCode, layer, crop_book_spine_boxes_dict = pre_vs_process_taskinfo(
        ParamsFromVideostream, isMock
    )
    uuid_list = []
    callno_list = []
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
    # for key, value in most_similar_callno_dict.items():
    #     uuid_ready_list = get_uuid(value)
    #     for uuid in uuid_ready_list:
    #         if uuid in uuid_list and len(uuid_ready_list) > 1:
    #             continue
    #         else:
    #             uuid_list.append(uuid)
    #             break
    # logger.info(f"uuid_list:{uuid_list}")
    # resp = send_result_to_baseline(shelfCode, layer, uuid_list, taskid)
    # return uuid_list

    
    logger.info(f"most_similar_bookname_dict:{most_similar_bookname_dict}")
    # 临时方案 ---- 将 书名转换成 条码号
    
    for spine_index, bookname in most_similar_bookname_dict.items():
        uid = title2uid.get(bookname,'')
        if uid != '':
            uuid_list.append(str(uid))
    logger.info(f"uuid_list:{uuid_list}")
    resp = send_result_to_baseline_vs(shelfCode, layer, uuid_list, taskid)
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
