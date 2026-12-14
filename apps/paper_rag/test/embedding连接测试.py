from RAG_application.model.embedding_utils import get_bge_m3_ef
from RAG_application.config.embedding_config import embedding_config

print("=== 配置 ===")
print(f"模型路径: {embedding_config.bge_m3_path}")
print(f"设备:     {embedding_config.bge_device}")
print(f"FP16:     {embedding_config.bge_fp16}")

try:
    # 第一步：加载模型
    model = get_bge_m3_ef()
    print("\n BGE-M3 模型加载成功")

    # 第二步：试生成向量（真正验证能用）
    test_text = ["这是一段测试文本，用于验证 embedding 是否正常"]
    result = model.encode_documents(test_text)

    dense_dim = len(result["dense"][0])
    print(f" 向量生成成功")
    print(f"   稠密向量维度: {dense_dim}  （应为 1024）")
    print(f"   稀疏向量:     {'有' if result['sparse'] is not None else '无'}")

except Exception as e:
    print(f"\n 测试失败: {e}")
    print("请查看 logs/ 下详细日志")