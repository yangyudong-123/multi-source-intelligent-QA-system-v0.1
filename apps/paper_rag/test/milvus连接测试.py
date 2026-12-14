from RAG_application.clients.milvus_utils import get_milvus_client
from RAG_application.config.milvus_config import milvus_config

client = get_milvus_client()

if client is None:
    print(" Milvus 连接失败，请查看 logs/ 下日志")
else:
    print(" Milvus 连接成功")
    print(f"URI: {milvus_config.milvus_url}")

    # 列出所有 collection
    collections = client.list_collections()
    print(f"Collections: {collections}")

    # 检查 .env 里配置的 collection 是否存在
    for name in [milvus_config.chunks_collection, milvus_config.item_name_collection]:
        if name:
            exists = client.has_collection(name)
            print(f"  {name}: {'存在' if exists else '不存在（首次入库时会创建）'}")