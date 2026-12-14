from RAG_application.clients.minio_utils import get_minio_client
from RAG_application.config.minio_config import minio_config

client = get_minio_client()

if client is None:
    print("❌ MinIO 连接失败，请查看 logs/ 下日志")
else:
    print("✅ MinIO 连接成功")
    print(f"Endpoint: {minio_config.endpoint}")
    print(f"Bucket:   {minio_config.bucket_name}")
    buckets = client.list_buckets()
    print("Buckets:", [b.name for b in buckets])
    print(f"Bucket exists: {client.bucket_exists(minio_config.bucket_name)}")