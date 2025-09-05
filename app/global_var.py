from math import cos, fabs, radians, sin

import cv2
import yaml

from app import server_utils


class GlobalVar:  # 全局变量类
    def __init__(self, config_dict):
        if server_utils.idDocker():
            with open("./app/config.yaml", "r", encoding='utf-8') as configFile:
                configDict = yaml.load(configFile, Loader=yaml.Loader)
        else:
            with open("./app/config-dev.yaml", "r", encoding='utf-8') as configFile:
                configDict = yaml.load(configFile, Loader=yaml.Loader)
        global_var_dict = configDict["global_var"]
        self.parameters = self.initRotateMatrix(global_var_dict["robot_pic"])
        
        self.img_width = global_var_dict["robot_pic"]["width"]
        self.img_height = global_var_dict["robot_pic"]["height"]
        self.use_ceiling_camera = global_var_dict["ceiling_camera"]["use"]
        self.ceiling_camera_model_path = global_var_dict["ceiling_camera"]["model_path"]


        
        self.rotationAngleRange = global_var_dict["robot_pic"]["rotationAngleRange"]
        self.level_1_cut = global_var_dict["robot_pic"]["level_1_cut"]
        self.level_2_cut = global_var_dict["robot_pic"]["level_2_cut"]
        self.level_3_cut = global_var_dict["robot_pic"]["level_3_cut"]
        self.level_4_cut = global_var_dict["robot_pic"]["level_4_cut"]
        self.level_5_cut = global_var_dict["robot_pic"]["level_5_cut"]
        self.level_6_cut = global_var_dict["robot_pic"]["level_6_cut"]
        self.level_7_cut = global_var_dict["robot_pic"]["level_7_cut"]

        
        self.layer_1_angle = int(global_var_dict["robot_pic"]["layer_1_angle"])
        self.layer_2_angle = int(global_var_dict["robot_pic"]["layer_2_angle"])
        self.layer_3_angle = int(global_var_dict["robot_pic"]["layer_3_angle"])
        self.layer_4_angle = int(global_var_dict["robot_pic"]["layer_4_angle"])
        self.layer_5_angle = int(global_var_dict["robot_pic"]["layer_5_angle"])
        self.layer_6_angle = int(global_var_dict["robot_pic"]["layer_6_angle"])
        self.layer_7_angle = int(global_var_dict["robot_pic"]["layer_7_angle"])     
        angle_value =[0, 90, 180, 270]
        assert self.layer_1_angle in angle_value
        assert self.layer_2_angle in angle_value
        assert self.layer_3_angle in angle_value
        assert self.layer_4_angle in angle_value       
        assert self.layer_5_angle in angle_value    
        assert self.layer_6_angle in angle_value 
        assert self.layer_7_angle in angle_value 
        
        
        
           
        
        self.baseline_dict = global_var_dict["baseline"]
        self.robot_pic_dict = global_var_dict["robot_pic"]
        # self.barcodes, self.ocrtexts = self.initbookinfos(global_var_dict["baseline"])

    # def initbookinfos(self, baseline_dict):
    #     barcodes_dict = {}
    #     ocrtexts_dict = []
    #     resp_json = requests.get(baseline_dict['address']+baseline_dict["feature_url"]).json()
    #     for index, item in enumerate(resp_json['data']):
    #         if item['ocrtext'] != None and item['ocrtext'] != '':
    #             barcodes_dict[str(index)] = item['barcode']
    #             ocrtexts_dict.append(item['ocrtext'])
    #     return barcodes_dict, ocrtexts_dict
    def initRotateMatrix(self, pic_dict):
        dict_for_return = {}
        Width = pic_dict["width"]
        Height = pic_dict["height"]
        rotationAngleRange = pic_dict["rotationAngleRange"]
        # ----写入旋转矩阵----
        # 临时变量
        RotateMatrix_tmp = []
        New_Height_tmp = []
        New_Width_tmp = []
        for Angle_init in range(-rotationAngleRange, rotationAngleRange, 1):
            # 通过opencv内置getRotationMatrix2D方法获取旋转矩阵
            RotateMatrix_tmp_range = cv2.getRotationMatrix2D(
                (Width / 2, Height / 2), Angle_init, 1.0
            )
            # 计算新的宽度和高度，过程中需要把radians(Angle_rotateimage) 把角度转为弧度 sin(弧度)
            New_Height_tmp_range = int(
                Width * fabs(sin(radians(Angle_init)))
                + Height * fabs(cos(radians(Angle_init)))
            )
            New_Width_tmp_range = int(
                Height * fabs(sin(radians(Angle_init)))
                + Width * fabs(cos(radians(Angle_init)))
            )
            # 平移图像
            RotateMatrix_tmp_range[0, 2] += (New_Width_tmp_range - Width) / 2
            RotateMatrix_tmp_range[1, 2] += (New_Height_tmp_range - Height) / 2
            # 逆矩阵
            InvertRotateMatrix_tmp_range = cv2.invertAffineTransform(
                RotateMatrix_tmp_range
            )
            # 写入临时变量
            # New_Height_tmp.append(New_Width_tmp_range)
            # New_Width_tmp.append(New_Width_tmp_range)
            # RotateMatrix_tmp.append(RotateMatrix_tmp_range)
            dict_for_return[Angle_init] = {
                "RotateMatrix": RotateMatrix_tmp_range,
                "New_Height": New_Height_tmp_range,
                "New_Width": New_Width_tmp_range,
                "InvertRotateMatrix": InvertRotateMatrix_tmp_range,
            }
        # 写入全局变量
        # RotateMatrix = RotateMatrix_tmp
        # New_Height = New_Height_tmp
        # New_Width = New_Width_tmp
        # ----旋转矩阵初始化结束----

        # ----写入逆矩阵----
        # InvertRotateMatrix_tmp = []
        # for Count_RotateMatrix in range(0, len(RotateMatrix_tmp), 1):
        #     InvertRotateMatrix_tmp.append(cv2.invertAffineTransform(RotateMatrix_tmp[Count_RotateMatrix]))
        # InvertRotateMatrix = InvertRotateMatrix_tmp
        return dict_for_return

    def getParameters(self, angle):
        return self.parameters[angle]

    def getAngleRange(self):
        return self.rotationAngleRange
    
    def get_layer_angle(self, layer):
        if layer == 1:
            return self.layer_1_angle
        elif layer == 2:
            return self.layer_2_angle
        elif layer == 3:
            return self.layer_3_angle
        elif layer == 4:
            return self.layer_4_angle
        elif layer == 5:
            return self.layer_5_angle
        elif layer == 6:
            return self.layer_6_angle
        elif layer == 7:
            return self.layer_7_angle
        
    def getCutHeight(self, layer):
        if layer == 1:
            return self.level_1_cut
        elif layer == 2:
            return self.level_2_cut
        elif layer == 3:
            return self.level_3_cut
        elif layer == 4:
            return self.level_4_cut
        elif layer == 5:
            return self.level_5_cut
        elif layer == 6:
            return self.level_6_cut
        elif layer == 7:
            return self.level_7_cut
        
    # def get_is_robot(self):
    #     return self.is_robot
    def get_use_ceiling_camera(self):
        return self.use_ceiling_camera
    def get_ceiling_camera_model_path(self):
        return self.ceiling_camera_model_path


    def get_img_size(self):
        return self.img_width, self.img_height

    def get_baseline_url(self):
        return self.baseline_dict["address"]

    def get_upload_result_url(self):
        return self.baseline_dict["upload_result_url"]

    """
    {
        "code": 200,
        "message": "成功",
        "data": [
            {
                "uid": "610010461320",
                "title": "拜占庭帝国大通史．610-1057",
                "callno": "K134/3(2)"
            },
            {
                "uid": "610010461321",
                "title": "拜占庭帝国大通史．610-1057",
                "callno": "K134/3(2)"
            }
        ]
    }
    """

    def get_select_uid_url(self):
        return self.baseline_dict["select_uid_url"]

    def get_rotate_line(self):
        return self.robot_pic_dict["rotate_line"]


def init(global_var_config_dict):  # 创建一个全局变量类的对象
    global globalVar  # 该对象是一个全局变量，这样通过global_var.g就可以调用，而不必执行create函数g=GlobalVar()
    globalVar = GlobalVar(global_var_config_dict)


globalvar = GlobalVar({})
