# 多源问答智能体 — 评测

## 目录

```
eval/
├── run_eval.py          # 统一入口
├── common.py            # 数据集加载、结果比对、报告输出
├── route_eval.py        # 路由分类评测
├── wenshu_eval.py       # Text-to-SQL 评测
├── rag_eval.py          # 文章 RAG 评测
├── e2e_eval.py          # 端到端评测
├── datasets/            # JSONL 测试集（可自行增删）
└── reports/             # 运行后生成的报告
```

## 运行方式

在项目根目录、已配置 `.env` 且依赖服务就绪时：

```bash
# 仅测路由（只需 LLM API，最快）
python eval/run_eval.py route

# 测 wenshu（需 MySQL / Qdrant / ES 等）
python eval/run_eval.py wenshu

# 测 paper_rag（需 Milvus 等）
python eval/run_eval.py rag

# 端到端（路由 + 下游完整执行）
python eval/run_eval.py e2e

# 全部套件
python eval/run_eval.py all

# 调试：只跑前 3 条
python eval/run_eval.py route --limit 3
```

也可单独运行：

```bash
python eval/route_eval.py
```

## 数据集格式（JSONL）

### route.jsonl

```json
{"id": "route_001", "question": "...", "gold_target": "wenshu", "difficulty": "easy", "note": ""}
```

`gold_target`：`wenshu` | `paper_rag`

### wenshu.jsonl

```json
{
  "id": "sql_001",
  "question": "华南的销售量是多少？",
  "gold_tables": ["fact_order", "dim_region"],
  "gold_result": [{"total_sales_quantity": 132}],
  "tolerance": 0
}
```

- `gold_result` 为 `null` 时只检查是否成功执行 SQL
- `gold_tables` 为空则跳过表命中校验

### rag.jsonl

```json
{
  "id": "rag_001",
  "question": "...",
  "min_chunks": 1,
  "answer_keywords": ["高斯"],
  "paper_id": ""
}
```

### e2e.jsonl

```json
{
  "id": "e2e_001",
  "question": "...",
  "gold_target": "wenshu",
  "gold_result": [{"total_sales_quantity": 132}],
  "answer_keywords": []
}
```

## 报告

每次运行会在 `eval/reports/` 生成：

- `{suite}_YYYYMMDD_HHMMSS.json` — 完整明细
- `{suite}_YYYYMMDD_HHMMSS.md` — 汇总 + 表格

## 扩展建议

1. 按业务真实问题持续补充 `datasets/*.jsonl`
2. 为 RAG 用例填写 `answer_keywords` 做弱监督命中
3. 改 prompt / 路由策略后重跑 `route` 与 `e2e` 对比报告