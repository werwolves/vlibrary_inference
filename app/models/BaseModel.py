from abc import ABC, abstractmethod
from typing import Generic
from typing import Any, Dict, Generic, TypeVar
import requests
import json

InputType = TypeVar("InputType")
OutputType = TypeVar("OutputType")

class BaseModel(Generic[InputType, OutputType], ABC):
    """模型适配器基类"""
    
    def __init__(self, model_name: str, config: Dict[str, Any]):
        self.model_name = model_name
        self.config = config
        self.url = config["base_address"] + "/" + model_name.lower() + config["suffix"]
        self.timeout = config.get("timeout", 30)
        # -------------------------------------------------------
        self.session = requests.Session()
        # 可选：调大连接池
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=20,
            pool_maxsize=100,
            max_retries=3
        )
        self.session.mount('http://', adapter)
        self.session.mount('https://', adapter)
        self.session.headers['Connection'] = 'keep-alive'
    @abstractmethod
    def init(self):
        """初始化模型"""
        pass
    def close(self):
        self.session.close()
    @abstractmethod
    def preprocess(self, raw_data: Any) -> dict:
        """数据预处理"""
        pass

    def sendInferRequest(self, model_input: InputType) -> OutputType:
        """发送推理请求"""
        try:
            response = self.session.post(
                self.url,
                json=model_input,
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            raise Exception(f"Model inference failed: {str(e)}")
        # try:
        #     # 2. 发送HTTP请求
        #     response = requests.post(
        #         self.url,
        #         json=model_input,
        #         timeout=self.timeout
        #     )
        #     response.raise_for_status()
        #     return response.json()
            
        # except requests.exceptions.RequestException as e:
        #     raise Exception(f"Model inference failed: {str(e)}")

    
    @abstractmethod
    def postprocess(self, model_output: OutputType) :
        """结果后处理"""
        pass
    
    
    def __call__(self, raw_data: Any):
        """执行完整的推理流程"""
        model_input = self.preprocess(raw_data)
        model_output = self.sendInferRequest(model_input)
        model_output = self.postprocess(model_output) 
        self.close()

        return model_output