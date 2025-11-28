import yaml
import os


def load_config(config_path='configs/ast_config.yaml'):
    """
    加载 YAML 配置文件
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def ensure_dir(path):
    """
    确保目录存在，不存在则创建
    """
    if not os.path.exists(path):
        os.makedirs(path)