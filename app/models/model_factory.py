import os
import importlib
from pathlib import Path

class ModelFactory:
    @staticmethod
    def create_model(model_name: str, config: dict):
        """
        创建模型实例
        Args:
            model_name: 模型名称
            config: 模型配置，包含base_config
        Returns:
            model_instance: 模型实例
        """
        try:
            # 动态导入模型类
            module = importlib.import_module(f"app.models.{model_name}Model")
            model_class = getattr(module, model_name+"Model")
            
            # 合并基础配置
            model_config = {
                **config["base_config"],
                **(config.get(model_name, {}))
            }
            
            return model_class(model_name, model_config)
        except (ImportError, AttributeError) as e:
            raise Exception(f"Failed to load model {model_name}: {str(e)}")

    @staticmethod
    def validate_models(model_list):
        """
        验证模型列表
        Args:
            model_list: 配置文件中的模型列表
        Returns:
            bool: 验证结果
        """
        models_dir = Path(__file__).parent
        available_models = {
            f.stem for f in models_dir.glob("*.py")
            if f.stem not in ["__init__", "BaseModel", "model_factory"]
        }
        print(available_models)
        # 检查配置的模型是否都存在对应的实现
        for model_name in model_list:
            if model_name+"Model" not in available_models:
                raise Exception(f"Model {model_name} not implemented")
        
        return True 