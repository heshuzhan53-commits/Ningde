import os
import sys

def _load_dotenv():
    """从 .env 文件加载环境变量（不依赖 python-dotenv，打包后也可用）"""
    if getattr(sys, 'frozen', False):
        base = os.path.dirname(sys.executable)
        if os.path.basename(base).lower() == 'bin':
            base = os.path.dirname(base)
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(base, '.env')
    if not os.path.exists(env_path):
        return
    with open(env_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' in line:
                key, _, value = line.partition('=')
                key, value = key.strip(), value.strip()
                if key and key not in os.environ:
                    os.environ[key] = value

_load_dotenv()

# 问答系统 API 配置
QA_API_KEY = os.getenv('QA_API_KEY', 'sk-vsteivroelxxstxgxmbfdtonwtreuwxnrbuufdcgqjznxzny')
QA_BASE_URL = os.getenv('QA_BASE_URL', 'https://api.siliconflow.cn/v1/')
QA_MODEL = os.getenv('QA_MODEL', 'deepseek-ai/DeepSeek-V3.2')

# 数据提取 API 配置
EXTRACT_API_KEY = os.getenv('EXTRACT_API_KEY', 'sk-vsteivroelxxstxgxmbfdtonwtreuwxnrbuufdcgqjznxzny')
EXTRACT_BASE_URL = os.getenv('EXTRACT_BASE_URL', 'https://api.siliconflow.cn/v1/')
EXTRACT_MODEL = os.getenv('EXTRACT_MODEL', 'deepseek-ai/DeepSeek-V3.2')

# Embedding 模型配置
EMBEDDING_API_KEY = os.getenv('EMBEDDING_API_KEY', 'sk-vsteivroelxxstxgxmbfdtonwtreuwxnrbuufdcgqjznxzny')
EMBEDDING_BASE_URL = os.getenv('EMBEDDING_BASE_URL', 'https://api.siliconflow.cn/v1/')
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'BAAI/bge-m3')
EMBEDDING_DIM = int(os.getenv('EMBEDDING_DIM', '1024'))