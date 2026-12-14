from RAG_application.model.reranker_utils import get_reranker_model
from RAG_application.config.reranker_config import reranker_config

print("=== 配置 ===")
print(f"模型路径: {reranker_config.bge_reranker_large}")
print(f"设备:     {reranker_config.bge_reranker_device}")
print(f"FP16:     {reranker_config.bge_reranker_fp16}")

try:
    # 第一步：加载模型
    reranker = get_reranker_model()
    print("\n BGE-Reranker 模型加载成功")

    # 第二步：试算重排序分数（真正验证推理可用）
    query = "什么是 RAG？"
    docs = [
        "RAG 是检索增强生成，结合向量检索和大模型生成答案。",
        "今天天气很好，适合出去散步。",
        "向量数据库用于存储和检索 embedding。",
    ]

    # FlagReranker 输入格式：[ [query, doc1], [query, doc2], ... ]
    pairs = [[query, doc] for doc in docs]
    scores = reranker.compute_score(pairs)

    # 单条时可能返回 float，多条时返回 list
    if isinstance(scores, float):
        scores = [scores]

    print(" 重排序推理成功")
    print(f"   查询: {query}")
    for i, (doc, score) in enumerate(zip(docs, scores), start=1):
        print(f"   [{i}] score={score:.4f}  {doc[:30]}...")

    best_idx = scores.index(max(scores))
    print(f"\n   最相关文档: [{best_idx + 1}]（分数最高）")

except Exception as e:
    print(f"\n 测试失败: {e}")
    print("请检查：")
    print("  1. .env 中 BGE_RERANKER_LARGE 路径是否正确（不要写 r\"...\"）")
    print("  2. 模型权重是否下载完整（需有 pytorch_model.bin 或 model.safetensors）")
    print("  3. 若报 Torch not compiled with CUDA enabled，把 BGE_RERANKER_DEVICE 改为 cpu")