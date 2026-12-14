# 导入核心依赖：数据类、环境变量读取、路径处理
from dataclasses import dataclass
import os
from RAG_application.project_env import load_project_env

load_project_env()


# 定义minerU服务配置
@dataclass
class MineruConfig:
    base_url: str
    api_key : str

mineru_config = MineruConfig(
    base_url=os.getenv("MINERU_BASE_URL"),
    api_key=os.getenv("MINERU_API_TOKEN")
)