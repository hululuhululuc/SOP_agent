from __future__ import annotations


def render_v1_page() -> str:
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>On-Call SOP 搜索</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem auto; max-width: 900px; line-height: 1.5; padding: 0 1rem; }
    h1 { margin-bottom: 1rem; }
    form { display: flex; gap: 0.5rem; margin-bottom: 1rem; }
    input[type="text"] { flex: 1; padding: 0.6rem; border: 1px solid #bbb; border-radius: 6px; }
    button { padding: 0.6rem 1rem; border: 1px solid #444; border-radius: 6px; background: #111; color: #fff; cursor: pointer; }
    ul { list-style: none; padding: 0; margin: 0; }
    li { border: 1px solid #ddd; border-radius: 8px; padding: 0.8rem; margin-bottom: 0.7rem; }
    .score { color: #666; font-size: 0.9rem; }
    .snippet { margin-top: 0.4rem; color: #222; }
    .empty { color: #666; }
  </style>
</head>
<body>
  <h1>On-Call SOP 搜索 (Phase 1)</h1>
  <form id="search-form">
    <input id="query" type="text" placeholder="输入关键词，例如 OOM / 故障 / CDN / &" />
    <button type="submit">搜索</button>
  </form>
  <ul id="results"></ul>
  <script>
    const form = document.getElementById("search-form");
    const queryInput = document.getElementById("query");
    const resultsEl = document.getElementById("results");

    function renderResults(data) {
      const results = data.results || [];
      if (results.length === 0) {
        resultsEl.innerHTML = '<li class="empty">无结果</li>';
        return;
      }
      resultsEl.innerHTML = results.map((item) => {
        return `<li>
          <div><strong>${item.title}</strong> <span class="score">(${item.id}, score=${item.score})</span></div>
          <div class="snippet">${item.snippet}</div>
        </li>`;
      }).join("");
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const query = queryInput.value || "";
      const url = `/v1/search?q=${encodeURIComponent(query)}`;
      const response = await fetch(url);
      const data = await response.json();
      renderResults(data);
    });
  </script>
</body>
</html>
"""


def render_v2_page() -> str:
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>On-Call SOP 语义搜索</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem auto; max-width: 980px; line-height: 1.5; padding: 0 1rem; }
    h1 { margin-bottom: 1rem; }
    form { display: grid; grid-template-columns: 1fr auto; gap: 0.5rem; margin-bottom: 1rem; align-items: center; }
    input[type="text"] { padding: 0.6rem; border: 1px solid #bbb; border-radius: 6px; }
    button { padding: 0.6rem 1rem; border: 1px solid #444; border-radius: 6px; background: #111; color: #fff; cursor: pointer; }
    ul { list-style: none; padding: 0; margin: 0; }
    li { border: 1px solid #ddd; border-radius: 8px; padding: 0.8rem; margin-bottom: 0.7rem; }
    .score { color: #666; font-size: 0.9rem; }
    .snippet { margin-top: 0.4rem; color: #222; }
    .empty { color: #666; }
    pre { background: #f6f6f6; border: 1px solid #e4e4e4; border-radius: 8px; padding: 0.7rem; overflow: auto; }
  </style>
</head>
<body>
  <h1>On-Call SOP 语义搜索 (Phase 2)</h1>
  <form id="search-form">
    <input id="query" type="text" placeholder="输入问题，例如：服务器挂了 / 黑客攻击 / 机器学习模型出问题" />
    <button type="submit">搜索</button>
  </form>

  <ul id="results"></ul>

  <script>
    const form = document.getElementById("search-form");
    const queryInput = document.getElementById("query");
    const resultsEl = document.getElementById("results");

    function renderResults(data) {
      const results = data.results || [];
      if (results.length === 0) {
        resultsEl.innerHTML = '<li class="empty">无结果</li>';
      } else {
        resultsEl.innerHTML = results.map((item) => {
          return `<li>
            <div><strong>${item.title}</strong> <span class="score">(${item.id}, score=${item.score})</span></div>
            <div class="snippet">${item.snippet}</div>
          </li>`;
        }).join("");
      }

    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const query = queryInput.value || "";
      const url = `/v2/search?q=${encodeURIComponent(query)}`;
      const response = await fetch(url);
      const data = await response.json();
      renderResults(data);
    });
  </script>
</body>
</html>
"""


def render_v3_page() -> str:
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>On-Call Agent</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem auto; max-width: 980px; line-height: 1.5; padding: 0 1rem; }
    h1 { margin-bottom: 0.8rem; }
    #chat { border: 1px solid #ddd; border-radius: 10px; padding: 1rem; min-height: 260px; margin-bottom: 1rem; background: #fafafa; }
    .msg { margin: 0 0 0.8rem 0; padding: 0.6rem; border-radius: 8px; }
    .user { background: #eef6ff; }
    .assistant { background: #f3fff0; }
    .tools { margin-top: 0.4rem; font-size: 0.92rem; color: #333; }
    form { display: grid; grid-template-columns: 1fr auto auto; gap: 0.5rem; align-items: center; }
    input[type="text"] { padding: 0.6rem; border: 1px solid #bbb; border-radius: 6px; }
    button { padding: 0.6rem 1rem; border: 1px solid #444; border-radius: 6px; background: #111; color: #fff; cursor: pointer; }
    pre { background: #f6f6f6; border: 1px solid #e4e4e4; border-radius: 8px; padding: 0.7rem; overflow: auto; }
  </style>
</head>
<body>
  <h1>On-Call 助手 Agent (Phase 3)</h1>
  <div id="chat"></div>
  <form id="chat-form">
    <input id="message" type="text" placeholder="输入问题，例如：数据库主从延迟超过30秒怎么处理？" />
    <button type="submit">发送</button>
    <label><input id="debug" type="checkbox" /> debug</label>
  </form>
  <pre id="debug-box" style="display:none;"></pre>

  <script>
    const chatEl = document.getElementById("chat");
    const form = document.getElementById("chat-form");
    const msgInput = document.getElementById("message");
    const debugInput = document.getElementById("debug");
    const debugBox = document.getElementById("debug-box");
    let sessionId = null;

    function addMessage(role, text, toolCalls) {
      const div = document.createElement("div");
      div.className = "msg " + (role === "user" ? "user" : "assistant");
      div.innerHTML = `<strong>${role === "user" ? "用户" : "Agent"}：</strong> ${text}`;
      if (toolCalls && toolCalls.length > 0) {
        const tools = document.createElement("div");
        tools.className = "tools";
        tools.innerHTML = "<div><strong>工具调用：</strong></div>" + toolCalls.map((t) => {
          const fname = (t.args && t.args.fname) ? t.args.fname : "";
          return `<div>readFile("${fname}") -> ${t.status}</div>`;
        }).join("");
        div.appendChild(tools);
      }
      chatEl.appendChild(div);
      chatEl.scrollTop = chatEl.scrollHeight;
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const message = (msgInput.value || "").trim();
      if (!message) return;
      addMessage("user", message);
      msgInput.value = "";

      const payload = {
        session_id: sessionId,
        message,
        debug: debugInput.checked
      };
      const response = await fetch("/v3/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) {
        addMessage("assistant", `请求失败：${data.detail || response.statusText}`);
        return;
      }
      sessionId = data.session_id;
      addMessage("assistant", data.answer, data.tool_calls || []);

      if (debugInput.checked) {
        debugBox.style.display = "block";
        debugBox.textContent = JSON.stringify({
          retrieval_candidates: data.retrieval_candidates || [],
          planning: data.planning || {},
          selected_chunks: data.selected_chunks || []
        }, null, 2);
      } else {
        debugBox.style.display = "none";
        debugBox.textContent = "";
      }
    });
  </script>
</body>
</html>
"""
