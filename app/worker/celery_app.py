import yaml
from celery import Celery

# from . import model_init
from app import global_var, oss_init, redis_init, server_utils

if server_utils.idDocker():
    with open("./app/config.yaml", "r", encoding='utf-8') as configFile:
        configDict = yaml.load(configFile, Loader=yaml.Loader)
else:
    with open("./app/config-dev.yaml", "r", encoding='utf-8') as configFile:
        configDict = yaml.load(configFile, Loader=yaml.Loader)
print(configDict)
global_var.init(configDict["global_var"])
# print(global_var.globalVar.getParameters(30))
# model_init.create_models(configDict['model'])
oss_init.init(configDict["oss"])
redis_init.init(configDict["redis"])

celery_app = None

if not server_utils.idDocker():  # if running example without docker
    celery_app = Celery(
        "worker",
        backend="redis://10.248.190.158:63790/0",
        broker="amqp://user:bitnami@10.248.190.158:5672//",
    )
    celery_app.conf.task_routes = {
        "app.worker.celery_worker.main_process": "test-queue",
        "app.worker.celery_worker.main_process_ocr": "test-queue",
        "app.worker.celery_worker.main_process_ocr_vstream": "test-queue"
    }
else:  # running example with docker
    celery_app = Celery(
        "worker",
        backend="redis://redis-baseline:6379/0",
        broker="amqp://user:bitnami@rabbitmq:5672//",
    )
    celery_app.conf.task_routes = {
        "app.worker.celery_worker.main_process": "test-queue",
        "app.worker.celery_worker.main_process_ocr": "test-queue",
        "app.worker.celery_worker.main_process_ocr_vstream": "test-queue"
    }
celery_app.conf.update(task_track_started=True)


class CeleryConfig:
    CELERY_ACCEPT_CONTENT = ["pickle"]
    task_serializer = "pickle"
    result_serializer = "pickle"
    event_serializer = "json"
    accept_content = ["application/json", "application/x-python-serialize"]
    result_accept_content = ["application/json", "application/x-python-serialize"]


celery_app.config_from_object(CeleryConfig)
