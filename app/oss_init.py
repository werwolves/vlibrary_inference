import cv2
import numpy as np
from minio import Minio


class OSS:
    def __init__(self, oss_config_dict):
        self.client = Minio(oss_config_dict["endpoint"],
                            access_key=oss_config_dict["accessKey"],
                            secret_key=oss_config_dict["secretKey"],
                            secure=False)
        self.bucket_name = oss_config_dict["bucketName"]

    def get_picture_from_oss(self, picture_url):
        response = self.client.get_object(self.bucket_name, picture_url)
        # print(response.data)
        image = np.asarray(bytearray(response.data), dtype="uint8")
        response.close()
        response.release_conn()
        return cv2.imdecode(image, cv2.IMREAD_COLOR)


def init(oss_config_dict):
    global oss
    oss = OSS(oss_config_dict)
