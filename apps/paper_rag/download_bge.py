import os
# 固定国内镜像加速
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import snapshot_download

# 定义黑名单：过滤所有无用隐藏文件
ignore_files = [
    "**/.DS_Store",
    "**/.git*",
    "**/__pycache__",
    "*.onnx",
    "*.md",
    "*.txt"
]

# 下载 bge-m3
snapshot_download(
    repo_id="BAAI/bge-m3",
    local_dir=r"E:\AI_Agent_Development\paper_RAG\bge-m3",
    ignore_patterns=ignore_files
)

# 下载 bge-reranker-large
snapshot_download(
    repo_id="BAAI/bge-reranker-large",
    local_dir=r"E:\AI_Agent_Development\paper_RAG\bge-reranker-large",
    ignore_patterns=ignore_files
)