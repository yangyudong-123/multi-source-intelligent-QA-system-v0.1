# 多源问答智能体 — 前端

Vue 3 + Vite 聊天界面，对接项目根目录的 `api_server.py`。

## 启动

1. 在项目根目录启动后端（需先配置 `.env`）：

```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

2. 安装依赖并启动前端：

```bash
cd front
npm install
npm run dev
```

浏览器打开 http://localhost:5173

## 功能

- 自动路由问答（SSE 流式进度）
- 展示路由目标、原因及自动纠正信息
- 业务数据结果表格 + SQL
- 路由反馈（写入错题记忆）