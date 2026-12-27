const SESSION_KEY = "nova_chatbot_session_id";
const THEME_KEY = "nova_chatbot_theme";

const state = {
  sessionId: localStorage.getItem(SESSION_KEY) || generateSessionId(),
  sending: false,
};

localStorage.setItem(SESSION_KEY, state.sessionId);

const els = {
  sidebar: document.getElementById("sidebar"),
  menuToggleBtn: document.getElementById("menuToggleBtn"),
  messages: document.getElementById("messages"),
  suggestionsBar: document.getElementById("suggestionsBar"),
  chatForm: document.getElementById("chatForm"),
  messageInput: document.getElementById("messageInput"),
  sendBtn: document.getElementById("sendBtn"),
  sessionLabel: document.getElementById("sessionLabel"),
  modeBadge: document.getElementById("modeBadge"),
  kbCount: document.getElementById("kbCount"),
  userNameBadge: document.getElementById("userNameBadge"),
  resetBtn: document.getElementById("resetBtn"),
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  helpQuickBtn: document.getElementById("helpQuickBtn"),
  statsQuickBtn: document.getElementById("statsQuickBtn"),
  openTeachBtn: document.getElementById("openTeachBtn"),
  closeTeachBtn: document.getElementById("closeTeachBtn"),
  teachModal: document.getElementById("teachModal"),
  teachForm: document.getElementById("teachForm"),
  teachQuestion: document.getElementById("teachQuestion"),
  teachAnswer: document.getElementById("teachAnswer"),
  customKbList: document.getElementById("customKbList"),
};

function generateSessionId() {
  return "web-" + Math.random().toString(36).slice(2, 10);
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatRichText(text) {
  const escaped = escapeHtml(text);
  const inline = (line) =>
    line
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  const lines = escaped.split("\n");
  const htmlParts = [];
  let inList = false;

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (trimmed.startsWith("- ")) {
      if (!inList) {
        htmlParts.push("<ul>");
        inList = true;
      }
      htmlParts.push(`<li>${inline(trimmed.slice(2))}</li>`);
    } else {
      if (inList) {
        htmlParts.push("</ul>");
        inList = false;
      }
      if (trimmed) {
        htmlParts.push(`<p>${inline(trimmed)}</p>`);
      }
    }
  }
  if (inList) {
    htmlParts.push("</ul>");
  }
  return htmlParts.join("") || `<p>${escaped}</p>`;
}

function appendMessage({ role, text, source, confidence, timestamp }) {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = formatRichText(text);
  row.appendChild(bubble);

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  const timeText = timestamp ? new Date(timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";

  if (role === "bot") {
    const pct = typeof confidence === "number" ? ` (${Math.round(confidence * 100)}%)` : "";
    const metaLabel = document.createElement("span");
    metaLabel.textContent = `${source || "bot"}${pct}${timeText ? " • " + timeText : ""}`;
    meta.appendChild(metaLabel);

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-btn";
    copyBtn.textContent = "Copy";
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(text);
        copyBtn.textContent = "Copied";
        setTimeout(() => {
          copyBtn.textContent = "Copy";
        }, 1200);
      } catch {
        copyBtn.textContent = "Copy failed";
      }
    });
    meta.appendChild(copyBtn);
  } else if (timeText) {
    const userTime = document.createElement("span");
    userTime.textContent = timeText;
    meta.appendChild(userTime);
  }

  row.appendChild(meta);
  els.messages.appendChild(row);
  els.messages.scrollTop = els.messages.scrollHeight;
}

function showTypingIndicator() {
  const row = document.createElement("div");
  row.className = "msg-row bot";
  row.id = "typingIndicator";
  row.innerHTML = `<div class="bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>`;
  els.messages.appendChild(row);
  els.messages.scrollTop = els.messages.scrollHeight;
}

function removeTypingIndicator() {
  const indicator = document.getElementById("typingIndicator");
  if (indicator) {
    indicator.remove();
  }
}

function renderSuggestions(suggestions) {
  els.suggestionsBar.innerHTML = "";
  (suggestions || []).forEach((item) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "suggestion-chip";
    chip.textContent = item;
    chip.addEventListener("click", () => sendMessage(item));
    els.suggestionsBar.appendChild(chip);
  });
}

async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    els.modeBadge.textContent = data.llm_enabled ? "Hybrid LLM" : "Local NLP";
    els.kbCount.textContent = String(data.total_entries ?? "—");
  } catch {
    // Ignore transient network errors during health check
  }
}

async function loadHistory() {
  els.sessionLabel.textContent = state.sessionId;
  els.messages.innerHTML = "";
  try {
    const res = await fetch(`/api/history?session_id=${encodeURIComponent(state.sessionId)}`);
    if (!res.ok) return;
    const data = await res.json();
    els.userNameBadge.textContent = data.user_name || "Guest";
    if (data.messages && data.messages.length > 0) {
      data.messages.forEach(appendMessage);
      renderSuggestions(["What can you do?", "Calculate 25 * 4", "/stats"]);
      return;
    }
  } catch {
    // Fall through to welcome banner
  }

  appendMessage({
    role: "bot",
    text: "Hi! I'm **Nova**, your Python & Flask chatbot.\nAsk me a question, run safe math like `sqrt(144) + 10`, or teach me new Q&As with `/teach question => answer`.",
    source: "system",
    confidence: 1,
    timestamp: new Date().toISOString(),
  });
  renderSuggestions(["What can you do?", "Calculate (25 * 4) + sqrt(144)", "Roll 2d6", "Tell me a joke"]);
}

async function sendMessage(rawText) {
  const text = rawText.trim();
  if (!text || state.sending) return;

  state.sending = true;
  els.sendBtn.disabled = true;
  els.messageInput.value = "";
  els.messageInput.style.height = "auto";
  els.sidebar.classList.remove("open");

  appendMessage({
    role: "user",
    text,
    timestamp: new Date().toISOString(),
  });
  showTypingIndicator();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: state.sessionId }),
    });
    const data = await res.json();
    removeTypingIndicator();

    if (!res.ok) {
      appendMessage({
        role: "bot",
        text: data.error || "Something went wrong processing your message.",
        source: "error",
        confidence: 0,
      });
      return;
    }

    if (data.session_id) {
      state.sessionId = data.session_id;
      localStorage.setItem(SESSION_KEY, state.sessionId);
      els.sessionLabel.textContent = state.sessionId;
    }
    els.userNameBadge.textContent = data.user_name || "Guest";
    appendMessage({
      role: "bot",
      text: data.reply,
      source: data.source,
      confidence: data.confidence,
      timestamp: data.timestamp,
    });
    renderSuggestions(data.suggestions || []);
    refreshHealth();
  } catch {
    removeTypingIndicator();
    appendMessage({
      role: "bot",
      text: "Network error: unable to reach the Flask server.",
      source: "error",
      confidence: 0,
    });
  } finally {
    state.sending = false;
    els.sendBtn.disabled = false;
    els.messageInput.focus();
  }
}

async function resetSession() {
  try {
    await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId }),
    });
  } catch {
    // Ignore errors and reset UI state anyway
  }
  await loadHistory();
}

async function loadCustomKnowledge() {
  els.customKbList.innerHTML = "<p>Loading...</p>";
  try {
    const res = await fetch("/api/knowledge");
    const data = await res.json();
    const customEntries = (data.entries || []).filter((e) => e.custom);
    els.kbCount.textContent = String(data.stats?.total_entries ?? "—");

    if (customEntries.length === 0) {
      els.customKbList.innerHTML = "<p style='color: var(--text-muted); margin: 0;'>No custom entries yet. Add one above or use <code>/teach</code>.</p>";
      return;
    }

    els.customKbList.innerHTML = "";
    customEntries.forEach((entry) => {
      const card = document.createElement("div");
      card.className = "kb-item";

      const content = document.createElement("div");
      content.innerHTML = `<strong>${escapeHtml(entry.patterns[0] || "")}</strong><br><span style="color: var(--text-muted)">${escapeHtml(entry.responses[0] || "")}</span>`;

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "kb-delete";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        await fetch(`/api/knowledge/${encodeURIComponent(entry.id)}`, { method: "DELETE" });
        await loadCustomKnowledge();
      });

      card.appendChild(content);
      card.appendChild(delBtn);
      els.customKbList.appendChild(card);
    });
  } catch {
    els.customKbList.innerHTML = "<p>Failed to load knowledge entries.</p>";
  }
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem(THEME_KEY, theme);
  els.themeToggleBtn.textContent = theme === "dark" ? "Switch to Light Theme" : "Switch to Dark Theme";
}

els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(els.messageInput.value);
});

els.messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage(els.messageInput.value);
  }
});

els.messageInput.addEventListener("input", () => {
  els.messageInput.style.height = "auto";
  els.messageInput.style.height = Math.min(els.messageInput.scrollHeight, 150) + "px";
});

document.querySelectorAll(".prompt-btn").forEach((btn) => {
  btn.addEventListener("click", () => sendMessage(btn.dataset.prompt || ""));
});

els.helpQuickBtn.addEventListener("click", () => sendMessage("/help"));
els.statsQuickBtn.addEventListener("click", () => sendMessage("/stats"));
els.resetBtn.addEventListener("click", resetSession);
els.menuToggleBtn.addEventListener("click", () => els.sidebar.classList.toggle("open"));

els.themeToggleBtn.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(current === "dark" ? "light" : "dark");
});

els.openTeachBtn.addEventListener("click", () => {
  els.teachModal.classList.remove("hidden");
  loadCustomKnowledge();
});

els.closeTeachBtn.addEventListener("click", () => {
  els.teachModal.classList.add("hidden");
});

els.teachModal.addEventListener("click", (e) => {
  if (e.target === els.teachModal) {
    els.teachModal.classList.add("hidden");
  }
});

els.teachForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = els.teachQuestion.value.trim();
  const answer = els.teachAnswer.value.trim();
  if (!question || !answer) return;

  const res = await fetch("/api/knowledge", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, answer }),
  });
  if (res.ok) {
    els.teachQuestion.value = "";
    els.teachAnswer.value = "";
    await loadCustomKnowledge();
  }
});

applyTheme(localStorage.getItem(THEME_KEY) || "dark");
refreshHealth();
loadHistory();
