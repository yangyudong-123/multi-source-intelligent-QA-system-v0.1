<template>
  <div class="app-shell">
  <header class="app-header">
    <div class="brand">
      <span class="brand-icon">🧠</span>
      <div>
        <h1>多源问答智能体</h1>
        <p>自动路由至文章 RAG、业务数据或通用对话</p>
      </div>
    </div>
    <div class="header-actions">
      <div class="source-tags">
        <span class="tag tag-paper">文章 RAG</span>
        <span class="tag tag-wenshu">wenshu</span>
        <span class="tag tag-chat">通用对话</span>
      </div>
      <button class="btn-new-chat" :disabled="loading" @click="startNewChat">新对话</button>
    </div>
  </header>

  <div class="chat-page">
    <div ref="messagesEl" class="messages">
      <div v-if="messages.length === 0" class="welcome">
        <h2>你好，我是多源问答智能体</h2>
        <p>直接输入问题，系统会自动判断应查询文章、业务数据，或进行通用对话。</p>
        <ul>
          <li>文章问题：算法原理、研究方法、实验结论等</li>
          <li>数据问题：销售额、订单量、报表统计等</li>
          <li>通用对话：寒暄、系统介绍、与业务/文章无关的闲聊</li>
        </ul>
      </div>

      <div
        v-for="(msg, index) in messages"
        :key="index"
        :class="['message-row', msg.role]"
      >
        <div v-if="msg.role === 'assistant'" class="avatar">🤖</div>

        <div class="bubble">
          <div v-if="msg.type === 'text'" class="text-content">
            {{ msg.content }}
          </div>

          <div v-else-if="msg.type === 'steps'" class="steps">
            <div v-for="(step, sIdx) in msg.steps" :key="sIdx" class="step">
              <span class="dot" :class="step.status"></span>
              <span>{{ formatUiText(step.text) }}</span>
            </div>
          </div>

          <div v-else-if="msg.type === 'route'" class="route-card">
            <div class="route-title">路由决策</div>
            <div v-if="msg.unroutable" class="route-unroutable">需要澄清（领域歧义）</div>
            <div v-else-if="msg.degraded" class="route-degraded">已降级为通用对话</div>
            <div v-else-if="msg.rerouted" class="route-rerouted">
              已自动纠正：{{ formatTargetLabel(msg.original_target_label, msg.original_target) }}
              → {{ formatTargetLabel(msg.target_label, msg.target) }}
            </div>
            <div v-else class="route-target">
              目标：<strong>{{ formatTargetLabel(msg.target_label, msg.target) }}</strong>
            </div>
            <div class="route-reason">{{ formatUiText(msg.route_reason) }}</div>
          </div>

          <div v-else-if="msg.type === 'answer'" class="answer-block">
            <pre class="answer-text">{{ msg.content }}</pre>
            <pre v-if="msg.sql" class="sql-block">SQL:\n{{ msg.sql }}</pre>
          </div>

          <div v-else-if="msg.type === 'table'" class="table-wrap">
            <div class="table-caption">查询结果</div>
            <table class="result-table">
              <thead>
                <tr>
                  <th v-for="col in msg.columns" :key="col">{{ col }}</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="(row, rIdx) in msg.rows" :key="rIdx">
                  <td v-for="col in msg.columns" :key="col">{{ row[col] }}</td>
                </tr>
              </tbody>
            </table>
            <pre v-if="msg.sql" class="sql-block">SQL:\n{{ msg.sql }}</pre>
          </div>

          <div v-else-if="msg.type === 'feedback'" class="feedback-box">
            <span>本次路由是否正确？</span>
            <button class="btn-ok" @click="submitFeedback(msg, true)">正确</button>
            <button class="btn-no" @click="toggleFeedbackForm(msg)">不正确</button>
            <div v-if="msg.showForm" class="feedback-form">
              <label>
                正确路由
                <select v-model="msg.correctTarget">
                  <option value="">请选择</option>
                  <option value="paper_rag">文章 RAG</option>
                  <option value="wenshu">业务数据</option>
                  <option value="general_chat">通用对话</option>
                </select>
              </label>
              <label>
                原因（可选）
                <input v-model="msg.reason" type="text" placeholder="简述路由错误原因" />
              </label>
              <button class="btn-submit" @click="submitFeedback(msg, false)">提交反馈</button>
            </div>
            <div v-if="msg.submitted" class="feedback-done">已记录，将用于优化后续路由。</div>
          </div>

          <div v-else-if="msg.type === 'error'" class="error-text">
            {{ msg.content }}
          </div>
        </div>

        <div v-if="msg.role === 'user'" class="avatar">🧑</div>
      </div>
      <div class="messages-bottom-spacer"></div>
    </div>

    <div class="input-wrapper">
      <div class="input-box">
        <input
          v-model="question"
          :disabled="loading"
          placeholder="请输入你的问题，由模型自动路由..."
          @keyup.enter="sendQuestion"
        />
        <button :disabled="loading" @click="sendQuestion">
          {{ loading ? "处理中..." : "发送" }}
        </button>
      </div>
    </div>
  </div>
  </div>
</template>

<script setup>
import { nextTick, ref } from "vue";

const API_QUERY = "/api/query";
const API_FEEDBACK = "/api/feedback";
const API_SESSION_RESET = "/api/session/reset";
const SESSION_STORAGE_KEY = "mq_agent_session_id";
const USER_STORAGE_KEY = "mq_agent_user_id";

const TARGET_LABELS = {
  paper_rag: "文章 RAG",
  wenshu: "业务数据",
  general_chat: "通用对话",
};

function formatTargetLabel(label, target) {
  if (target && TARGET_LABELS[target]) {
    return TARGET_LABELS[target];
  }
  return formatUiText(label || target || "");
}

function formatUiText(text) {
  return text ? String(text) : "";
}

const question = ref("");
const loading = ref(false);
const messages = ref([]);
const messagesEl = ref(null);
const sessionId = ref(localStorage.getItem(SESSION_STORAGE_KEY) || "");
const userId = ref(localStorage.getItem(USER_STORAGE_KEY) || "");

let lastQueryContext = null;

function ensureUserId() {
  if (!userId.value) {
    userId.value = createLocalSessionId();
    localStorage.setItem(USER_STORAGE_KEY, userId.value);
  }
  return userId.value;
}

function persistSessionId(id) {
  if (!id) return;
  sessionId.value = id;
  localStorage.setItem(SESSION_STORAGE_KEY, id);
}

function createLocalSessionId() {
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return crypto.randomUUID().replace(/-/g, "");
  }
  return `${Date.now()}${Math.random().toString(16).slice(2)}`;
}

async function startNewChat() {
  if (loading.value) return;
  try {
    const resp = await fetch(API_SESSION_RESET, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId.value || null }),
    });
    const data = await resp.json();
    if (data.session_id) {
      persistSessionId(data.session_id);
    } else {
      persistSessionId(createLocalSessionId());
    }
  } catch {
    persistSessionId(createLocalSessionId());
  }
  messages.value = [];
  question.value = "";
}

function scrollToBottom() {
  const el = messagesEl.value;
  if (!el) return;
  el.scrollTop = el.scrollHeight;
}

async function sendQuestion() {
  if (!question.value.trim() || loading.value) return;

  const q = question.value.trim();
  question.value = "";
  loading.value = true;
  lastQueryContext = null;

  messages.value.push({ role: "user", type: "text", content: q });

  const stepIndex =
    messages.value.push({
      role: "assistant",
      type: "steps",
      steps: [],
    }) - 1;

  await nextTick();
  scrollToBottom();

  try {
    ensureUserId();
    const response = await fetch(API_QUERY, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: q,
        session_id: sessionId.value || null,
        user_id: userId.value,
      }),
    });

    if (!response.body) throw new Error("服务器未返回流");

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop() || "";

      for (const evt of events) {
        const line = evt.trim();
        if (!line.startsWith("data:")) continue;

        let data;
        try {
          data = JSON.parse(line.replace(/^data:\s*/, ""));
        } catch {
          continue;
        }

        const steps = messages.value[stepIndex].steps;

        if (data.type === "session" && data.session_id) {
          persistSessionId(data.session_id);
        } else if (data.type === "progress") {
          let step = steps.find((s) => s.text === data.step);
          if (!step) {
            steps.push({ text: data.step, status: data.status });
          } else {
            step.status = data.status;
          }
        } else if (data.type === "route") {
          lastQueryContext = {
            question: q,
            wrong_target: data.rerouted ? data.original_target : data.target,
            target: data.target,
            rerouted: data.rerouted,
            unroutable: data.unroutable,
          };
          messages.value.push({
            role: "assistant",
            type: "route",
            ...data,
          });
        } else if (data.type === "result") {
          if (Array.isArray(data.data) && data.data.length > 0) {
            messages.value.push({
              role: "assistant",
              type: "table",
              columns: Object.keys(data.data[0] || {}),
              rows: data.data,
              sql: data.sql || "",
            });
          } else {
            messages.value.push({
              role: "assistant",
              type: "answer",
              content: data.answer || "无回答内容",
              sql: data.sql || "",
            });
          }
          if (lastQueryContext && !lastQueryContext.unroutable) {
            messages.value.push({
              role: "assistant",
              type: "feedback",
              question: q,
              wrongTarget: lastQueryContext.wrong_target || lastQueryContext.target,
              correctTarget: "",
              reason: "",
              showForm: false,
              submitted: false,
            });
          }
        } else if (data.type === "error") {
          messages.value.push({
            role: "assistant",
            type: "error",
            content: data.message || "发生错误",
          });
        }

        await nextTick();
        scrollToBottom();
      }
    }
  } catch (e) {
    messages.value.push({
      role: "assistant",
      type: "error",
      content: e?.message || "请求失败",
    });
  } finally {
    loading.value = false;
    await nextTick();
    scrollToBottom();
  }
}

function toggleFeedbackForm(msg) {
  msg.showForm = true;
}

async function submitFeedback(msg, isCorrect) {
  if (isCorrect) {
    msg.submitted = true;
    msg.showForm = false;
    return;
  }

  if (!msg.correctTarget) {
    alert("请选择正确的路由目标");
    return;
  }

  try {
    const res = await fetch(API_FEEDBACK, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: msg.question,
        wrong_target: msg.wrongTarget,
        correct_target: msg.correctTarget,
        reason: msg.reason || "用户反馈路由错误",
      }),
    });
    const body = await res.json();
    if (!body.ok) throw new Error(body.message || "反馈失败");
    msg.submitted = true;
    msg.showForm = false;
  } catch (e) {
    alert(e?.message || "反馈提交失败");
  }
}
</script>

<style scoped>
:global(html),
:global(body) {
  height: 100%;
  margin: 0;
}

.app-shell {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

.app-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 16px 8%;
  background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
  color: #fff;
  box-shadow: 0 4px 20px rgba(37, 99, 235, 0.25);
}

.brand {
  display: flex;
  align-items: center;
  gap: 14px;
}

.brand-icon {
  font-size: 2rem;
}

.brand h1 {
  margin: 0;
  font-size: 1.35rem;
  font-weight: 700;
}

.brand p {
  margin: 4px 0 0;
  font-size: 0.85rem;
  opacity: 0.88;
}

.header-actions {
  display: flex;
  align-items: center;
  gap: 12px;
}

.source-tags {
  display: flex;
  gap: 8px;
}

.btn-new-chat {
  padding: 6px 14px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.35);
  background: rgba(255, 255, 255, 0.12);
  color: #fff;
  cursor: pointer;
  font-size: 0.8rem;
  font-weight: 600;
  white-space: nowrap;
}

.btn-new-chat:hover:not(:disabled) {
  background: rgba(255, 255, 255, 0.22);
}

.btn-new-chat:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.tag {
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 600;
  background: rgba(255, 255, 255, 0.15);
}

.tag-paper {
  border: 1px solid rgba(167, 139, 250, 0.6);
}

.tag-wenshu {
  border: 1px solid rgba(52, 211, 153, 0.6);
}

.tag-chat {
  border: 1px solid rgba(96, 165, 250, 0.6);
}

.route-degraded {
  color: #b45309;
  font-weight: 600;
  margin-bottom: 6px;
}

.chat-page {
  flex: 1;
  overflow: hidden;
  background: #f8fafc;
}

.messages {
  height: calc(100vh - 88px - 120px);
  overflow-y: auto;
  padding: 24px 8% 140px;
}

.welcome {
  max-width: 560px;
  margin: 40px auto;
  padding: 28px 32px;
  background: #fff;
  border-radius: 16px;
  box-shadow: 0 4px 24px rgba(0, 0, 0, 0.06);
}

.welcome h2 {
  margin: 0 0 8px;
  font-size: 1.25rem;
  color: #1e40af;
}

.welcome p {
  margin: 0 0 12px;
  color: #64748b;
}

.welcome ul {
  margin: 0;
  padding-left: 1.2em;
  color: #475569;
  font-size: 0.9rem;
}

.message-row {
  display: flex;
  margin-bottom: 14px;
}

.message-row.assistant {
  justify-content: flex-start;
}

.message-row.user {
  justify-content: flex-end;
}

.avatar {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  background: #e2e8f0;
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0 10px;
  flex-shrink: 0;
}

.bubble {
  max-width: min(780px, 75%);
  padding: 12px 16px;
  border-radius: 14px;
  background: #fff;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
}

.message-row.user .bubble {
  background: #dbeafe;
}

.steps {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.step {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 0.9rem;
  color: #475569;
}

.dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  flex-shrink: 0;
}

.dot.running {
  background: #f59e0b;
  animation: pulse 1s infinite;
}

.dot.success {
  background: #22c55e;
}

.dot.error {
  background: #ef4444;
}

@keyframes pulse {
  50% {
    opacity: 0.5;
  }
}

.route-card {
  font-size: 0.9rem;
}

.route-title {
  font-weight: 700;
  color: #1e40af;
  margin-bottom: 6px;
}

.route-target strong {
  color: #2563eb;
}

.route-rerouted {
  color: #b45309;
  font-weight: 600;
}

.route-unroutable {
  color: #dc2626;
  font-weight: 600;
}

.route-reason {
  margin-top: 6px;
  color: #64748b;
  font-size: 0.85rem;
}

.answer-text {
  margin: 0;
  white-space: pre-wrap;
  word-break: break-word;
  font-family: inherit;
  font-size: 0.92rem;
  line-height: 1.6;
}

.sql-block {
  margin: 12px 0 0;
  padding: 10px 12px;
  background: #f1f5f9;
  border-radius: 8px;
  font-size: 0.8rem;
  overflow-x: auto;
  white-space: pre-wrap;
}

.table-caption {
  font-weight: 600;
  margin-bottom: 8px;
  color: #334155;
}

.table-wrap {
  max-width: 100%;
  overflow-x: auto;
}

.result-table {
  width: max-content;
  min-width: 100%;
  border-collapse: collapse;
}

.result-table th,
.result-table td {
  border: 1px solid #e2e8f0;
  padding: 8px 12px;
  white-space: nowrap;
  font-size: 0.85rem;
  text-align: left;
}

.result-table th {
  background: #f8fafc;
  font-weight: 600;
}

.feedback-box {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  font-size: 0.88rem;
}

.feedback-form {
  width: 100%;
  margin-top: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.feedback-form label {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 0.85rem;
}

.feedback-form select,
.feedback-form input {
  padding: 6px 10px;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
}

.btn-ok,
.btn-no,
.btn-submit {
  padding: 6px 14px;
  border-radius: 8px;
  border: none;
  cursor: pointer;
  font-size: 0.85rem;
}

.btn-ok {
  background: #22c55e;
  color: #fff;
}

.btn-no {
  background: #fef3c7;
  color: #92400e;
}

.btn-submit {
  background: #2563eb;
  color: #fff;
  align-self: flex-start;
}

.feedback-done {
  color: #16a34a;
  font-size: 0.85rem;
}

.error-text {
  color: #dc2626;
  font-weight: 600;
}

.input-wrapper {
  position: fixed;
  left: 0;
  right: 0;
  bottom: 20px;
  display: flex;
  justify-content: center;
  padding: 0 16px;
  pointer-events: none;
}

.input-box {
  pointer-events: auto;
  width: 100%;
  max-width: 720px;
  display: flex;
  gap: 12px;
  padding: 14px 18px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.96);
  backdrop-filter: blur(10px);
  border: 1px solid rgba(0, 0, 0, 0.08);
  box-shadow: 0 10px 40px rgba(0, 0, 0, 0.12);
}

.input-box input {
  flex: 1;
  border: none;
  outline: none;
  background: transparent;
  font-size: 15px;
}

.input-box button {
  padding: 8px 20px;
  border-radius: 999px;
  border: none;
  background: linear-gradient(135deg, #2563eb, #3b82f6);
  color: #fff;
  cursor: pointer;
  font-weight: 600;
}

.input-box button:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.messages-bottom-spacer {
  height: 40px;
}
</style>