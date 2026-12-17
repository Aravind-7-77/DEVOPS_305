/**
 * NLP Knowledge Assistant - Frontend Application Logic
 * --------------------------------------------------------
 * Manages tab switching, theme toggling, real-time chat interactions,
 * pipeline workflow visualization, conversation history management,
 * and dashboard statistics.
 *
 * 100% Offline: Pure Vanilla JavaScript, zero external CDN dependencies.
 */

// Application State
const STATE = {
  conversationId: "conv_" + Date.now(),
  currentTheme: localStorage.getItem("chatbot_theme") || "dark",
  latestPipeline: null,
  knowledgeEntries: [],
  answeringUnansweredQuestion: null,
};

// DOM Elements
const DOM = {
  // Theme
  themeToggleBtn: document.getElementById("theme-toggle-btn"),

  // Navigation
  navTabs: document.querySelectorAll(".nav-tab"),
  tabPanes: document.querySelectorAll(".tab-pane"),

  // Chat Elements
  chatForm: document.getElementById("chat-form"),
  chatInput: document.getElementById("chat-input"),
  chatMessages: document.getElementById("chat-messages"),
  typingIndicator: document.getElementById("typing-indicator"),
  btnNewChat: document.getElementById("btn-new-chat"),
  quickChips: document.getElementById("quick-chips"),
  activeUserLabel: document.getElementById("active-user-label"),

  // Workflow Elements
  inspectorInput: document.getElementById("inspector-input"),
  btnAnalyzePipeline: document.getElementById("btn-analyze-pipeline"),
  pipelineView: document.getElementById("pipeline-view"),

  // History Elements
  statTotalChats: document.getElementById("stat-total-chats"),
  statTotalMessages: document.getElementById("stat-total-messages"),
  statMostAsked: document.getElementById("stat-most-asked"),
  analyticsTotalChats: document.getElementById("analytics-total-chats"),
  analyticsTotalMessages: document.getElementById("analytics-total-messages"),
  analyticsUnanswered: document.getElementById("analytics-unanswered"),
  analyticsUnansweredRate: document.getElementById("analytics-unanswered-rate"),
  analyticsTopics: document.getElementById("analytics-topics"),
  analyticsIntents: document.getElementById("analytics-intents"),
  analyticsUnansweredList: document.getElementById("analytics-unanswered-list"),
  analyticsTrendChart: document.getElementById("analytics-trend-chart"),
  btnRefreshAnalytics: document.getElementById("btn-refresh-analytics"),
  btnAnalyticsHistory: document.getElementById("btn-analytics-history"),
  historyList: document.getElementById("history-list"),
  historySearchInput: document.getElementById("history-search-input"),
  btnClearAllHistory: document.getElementById("btn-clear-all-history"),

  // Train Assistant Elements
  adminPasswordInput: document.getElementById("admin-password-input"),
  btnAdminLogin: document.getElementById("btn-admin-login"),
  kbForm: document.getElementById("kb-form"),
  kbFormHeading: document.getElementById("kb-form-heading"),
  kbId: document.getElementById("kb-id"),
  kbFormError: document.getElementById("kb-form-error"),
  kbTopic: document.getElementById("kb-topic"),
  kbQuestions: document.getElementById("kb-questions"),
  kbAnswer: document.getElementById("kb-answer"),
  kbExample: document.getElementById("kb-example"),
  kbRelatedTopic: document.getElementById("kb-related-topic"),
  kbSearch: document.getElementById("kb-search"),
  kbTableWrap: document.getElementById("kb-table-wrap"),
  kbEntryCount: document.getElementById("kb-entry-count"),
  kbListTabButton: document.getElementById("kb-list-tab-button"),
  kbFormTabButton: document.getElementById("kb-form-tab-button"),
  btnAddKbEntry: document.getElementById("btn-add-kb-entry"),
  trainAdminContent: document.getElementById("train-admin-content"),
  unansweredList: document.getElementById("unanswered-list"),
  intentSelect: document.getElementById("intent-select"),
  intentExamplesList: document.getElementById("intent-examples-list"),
  intentExampleInput: document.getElementById("intent-example-input"),
  btnAddIntentExample: document.getElementById("btn-add-intent-example"),
  btnRetrainModel: document.getElementById("btn-retrain-model"),
  trainingStatus: document.getElementById("training-status"),
  evaluationMetrics: document.getElementById("evaluation-metrics"),
  confusionMatrix: document.getElementById("confusion-matrix"),
  trainTestInput: document.getElementById("train-test-input"),
  btnTrainTest: document.getElementById("btn-train-test"),
  trainTestResults: document.getElementById("train-test-results"),

  // Modal Elements
  historyModal: document.getElementById("history-modal"),
  modalChatTitle: document.getElementById("modal-chat-title"),
  modalChatMeta: document.getElementById("modal-chat-meta"),
  modalChatBody: document.getElementById("modal-chat-body"),
  btnCloseModal: document.getElementById("btn-close-modal"),
  btnModalCloseAction: document.getElementById("btn-modal-close-action"),
};

/* ==========================================================================
   Theme Management (Dark / Light Mode)
   ========================================================================== */
function initTheme() {
  document.body.setAttribute("data-theme", STATE.currentTheme);
  DOM.themeToggleBtn.addEventListener("click", () => {
    STATE.currentTheme = STATE.currentTheme === "dark" ? "light" : "dark";
    document.body.setAttribute("data-theme", STATE.currentTheme);
    localStorage.setItem("chatbot_theme", STATE.currentTheme);
  });
}

/* ==========================================================================
   Tab Navigation
   ========================================================================== */
function initTabs() {
  DOM.navTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const targetTabId = tab.getAttribute("data-tab");

      // Update active nav button
      DOM.navTabs.forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");

      // Update visible tab pane
      DOM.tabPanes.forEach((pane) => {
        pane.classList.toggle("active", pane.id === targetTabId);
      });

      // Tab specific refresh actions
      if (targetTabId === "history-tab") {
        loadHistory();
        loadStats();
      } else if (targetTabId === "analytics-tab") {
        loadAnalytics();
      } else if (targetTabId === "train-tab") {
        loadTrainAssistant();
      } else if (targetTabId === "chat-tab") {
        DOM.chatInput.focus();
      }
    });
  });
}

/* ==========================================================================
   Chat Management
   ========================================================================== */
function formatTime(isoString = null) {
  const date = isoString ? new Date(isoString) : new Date();
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function escapeAttribute(text) {
  return escapeHtml(text).replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function parseMarkdownSnippet(text) {
  let html = escapeHtml(text);
  // Bold **text**
  html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
  // Bullet lines
  html = html.replace(/\n•\s*(.*?)/g, "<br>&bull; $1");
  html = html.replace(/\n\d+\.\s*(.*?)/g, "<br>&bull; $1");
  // Linebreaks
  html = html.replace(/\n\n/g, "<br><br>");
  html = html.replace(/\n/g, "<br>");
  return html;
}

function scrollChatToBottom() {
  DOM.chatMessages.scrollTop = DOM.chatMessages.scrollHeight;
}

function appendUserMessage(text) {
  const row = document.createElement("div");
  row.className = "message-row user";
  row.innerHTML = `
    <div class="message-avatar">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
        <circle cx="12" cy="7" r="4"></circle>
      </svg>
    </div>
    <div class="message-bubble">
      <div class="message-meta">
        <span class="message-time">${formatTime()}</span>
      </div>
      <div class="message-text">${parseMarkdownSnippet(text)}</div>
    </div>
  `;
  DOM.chatMessages.appendChild(row);
  scrollChatToBottom();
}

function appendBotMessage(data) {
  const row = document.createElement("div");
  row.className = "message-row bot";

  const intentClass = `badge-${data.intent || "domain_question"}`;
  const intentName = (data.intent || "Unknown").replace("_", " ");
  const confidencePct = Math.round((data.confidence || 0) * 100);

  let badgeLabel = `${intentName} &bull; ${confidencePct}%`;
  if (data.topic) {
    badgeLabel += ` &bull; ${escapeHtml(data.topic)}`;
  }

  row.innerHTML = `
    <div class="message-avatar">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <rect x="3" y="11" width="18" height="10" rx="2"></rect>
        <circle cx="12" cy="5" r="2"></circle>
        <path d="M12 7v4"></path>
        <line x1="8" y1="16" x2="8.01" y2="16"></line>
        <line x1="16" y1="16" x2="16.01" y2="16"></line>
      </svg>
    </div>
    <div class="message-bubble">
      <div class="message-meta">
        <span class="intent-badge ${intentClass}">${badgeLabel}</span>
        <span class="message-time">${formatTime()}</span>
      </div>
      <div class="message-text">${parseMarkdownSnippet(data.reply)}</div>
    </div>
  `;
  DOM.chatMessages.appendChild(row);
  scrollChatToBottom();
}

async function sendChatMessage(messageText) {
  const text = messageText.trim();
  if (!text) return;

  // Append user bubble
  appendUserMessage(text);
  DOM.chatInput.value = "";
  DOM.chatInput.focus();

  // Show typing indicator
  DOM.typingIndicator.style.display = "flex";
  scrollChatToBottom();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        conversation_id: STATE.conversationId,
        message: text,
      }),
    });

    const data = await response.json();
    DOM.typingIndicator.style.display = "none";

    appendBotMessage(data);

    // Synchronize latest pipeline to the workflow view
    if (data.pipeline_steps) {
      STATE.latestPipeline = data.pipeline_steps;
      renderPipelineTimeline(data.pipeline_steps);
    }
  } catch (error) {
    DOM.typingIndicator.style.display = "none";
    appendBotMessage({
      reply: "Sorry, an internal error occurred while communicating with the NLP server.",
      intent: "error",
      confidence: 0,
    });
  }
}

function initChat() {
  DOM.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatMessage(DOM.chatInput.value);
  });

  // Quick Chips click handler
  DOM.quickChips.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (btn) {
      const query = btn.getAttribute("data-query");
      sendChatMessage(query);
    }
  });

  // New Chat action
  DOM.btnNewChat.addEventListener("click", () => {
    STATE.conversationId = "conv_" + Date.now();
    DOM.chatMessages.innerHTML = `
      <div class="message-row bot">
        <div class="message-avatar">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="3" y="11" width="18" height="10" rx="2"></rect>
            <circle cx="12" cy="5" r="2"></circle>
            <path d="M12 7v4"></path>
            <line x1="8" y1="16" x2="8.01" y2="16"></line>
            <line x1="16" y1="16" x2="16.01" y2="16"></line>
          </svg>
        </div>
        <div class="message-bubble">
          <div class="message-meta">
            <span class="intent-badge badge-greeting">New Session &bull; Initialized</span>
            <span class="message-time">${formatTime()}</span>
          </div>
          <div class="message-text">
            Fresh conversation started! Ask me any question on <strong>AI, Machine Learning, or NLP</strong>.
          </div>
        </div>
      </div>
    `;
    DOM.chatInput.focus();
  });
}

/* ==========================================================================
   Tab 2: Workflow & Pipeline Visualization
   ========================================================================== */
function renderPipelineTimeline(steps) {
  if (!steps) return;

  const container = DOM.pipelineView;
  container.innerHTML = ""; // Clear empty state or previous run

  const stages = [
    {
      num: 1,
      title: "Original User Input",
      desc: "Raw, unmodified text received from the user interface.",
      render: () => `<div class="token-chip" style="color:var(--text-primary); font-size:0.9rem;">"${escapeHtml(steps.original)}"</div>`,
    },
    {
      num: 2,
      title: "Cleaned & Normalized Text",
      desc: "Lowercased string with special characters and punctuation stripped.",
      render: () => `<div class="token-chip" style="color:var(--accent-cyan); font-size:0.9rem;">${escapeHtml(steps.cleaned || "None")}</div>`,
    },
    {
      num: 3,
      title: "Word Tokenization (NLTK)",
      desc: "Discrete lexical tokens separated via NLTK word tokenizer.",
      render: () => {
        if (!steps.tokens || !steps.tokens.length) return `<span class="text-muted">No tokens</span>`;
        return `<div class="token-chips-wrap">${steps.tokens.map((t) => `<span class="token-chip">${escapeHtml(t)}</span>`).join("")}</div>`;
      },
    },
    {
      num: 4,
      title: "Stop-Word Removal (NLTK)",
      desc: "Filtered non-informative grammatical stop words (e.g., 'is', 'the', 'what').",
      render: () => {
        if (!steps.no_stopwords || !steps.no_stopwords.length) return `<span class="text-muted">All words were common stop-words</span>`;
        return `<div class="token-chips-wrap">${steps.no_stopwords.map((t) => `<span class="token-chip">${escapeHtml(t)}</span>`).join("")}</div>`;
      },
    },
    {
      num: 5,
      title: "Lemmatization (WordNet)",
      desc: "Morphological reduction to dictionary base lemmas.",
      render: () => {
        if (!steps.lemmas || !steps.lemmas.length) return `<span class="text-muted">No lemmas extracted</span>`;
        return `<div class="token-chips-wrap">${steps.lemmas.map((l) => `<span class="token-chip lemma">${escapeHtml(l)}</span>`).join("")}</div>`;
      },
    },
    {
      num: 6,
      title: "TF-IDF Feature Weights",
      desc: "Top weighted terms computed through Term Frequency-Inverse Document Frequency.",
      render: () => {
        if (!steps.tfidf_terms || !steps.tfidf_terms.length) {
          return `<span class="text-muted">No non-zero TF-IDF vocabulary terms in query</span>`;
        }
        return `
          <div class="token-chips-wrap">
            ${steps.tfidf_terms.map((item) => `
              <span class="token-chip tfidf">
                <span>${escapeHtml(item.term)}</span>
                <span class="tfidf-weight">${item.weight}</span>
              </span>
            `).join("")}
          </div>
        `;
      },
    },
    {
      num: 7,
      title: "Intent Classification (Logistic Regression)",
      desc: "Softmax probability distribution across top predicted intent categories.",
      render: () => {
        const intentObj = steps.intent_prediction || {};
        const top3 = intentObj.top_3 || [];
        return `
          <div style="margin-bottom:0.4rem; font-weight:700; color:var(--primary);">
            Predicted Intent: <span style="text-transform:uppercase;">${escapeHtml(intentObj.intent || "Unknown")}</span> (${Math.round((intentObj.confidence || 0) * 100)}%)
          </div>
          <div class="progress-bar-group">
            ${top3.map((item) => `
              <div class="bar-row">
                <span class="bar-label">${escapeHtml(item.intent)}</span>
                <div class="bar-track">
                  <div class="bar-fill" style="width: ${Math.round(item.confidence * 100)}%;"></div>
                </div>
                <span class="bar-value">${Math.round(item.confidence * 100)}%</span>
              </div>
            `).join("")}
          </div>
        `;
      },
    },
    {
      num: 8,
      title: "Knowledge Base Cosine Similarity Matching",
      desc: "Vector cosine similarity score against curated AI/ML/NLP knowledge base.",
      render: () => {
        const ret = steps.retrieval || {};
        const simPct = Math.round((ret.similarity || 0) * 100);
        const isMatched = (ret.similarity || 0) >= 0.3;
        return `
          <div style="margin-bottom:0.4rem;">
            <strong>Target Topic:</strong> ${escapeHtml(ret.topic || "N/A")}<br>
            <strong>Closest Question:</strong> "${escapeHtml(ret.matched_question || "N/A")}"
          </div>
          <div class="bar-row">
            <span class="bar-label">Cosine Similarity:</span>
            <div class="bar-track">
              <div class="bar-fill" style="width: ${simPct}%; background: ${isMatched ? "linear-gradient(90deg, #10b981, #06b6d4)" : "#f43f5e"};"></div>
            </div>
            <span class="bar-value">${simPct}%</span>
          </div>
          <div style="font-size:0.75rem; color:${isMatched ? "var(--accent-emerald)" : "var(--accent-rose)"}; margin-top:0.35rem;">
            ${isMatched ? "&check; Confidence above 30% threshold (Valid match)" : "&cross; Confidence below 30% threshold (Marked unanswered)"}
          </div>
        `;
      },
    },
    {
      num: 9,
      title: "Final Response Generation",
      desc: "Assembled dialogue response incorporating answers, examples, or follow-ups.",
      render: () => `<div class="message-bubble" style="background:var(--bg-primary);">${parseMarkdownSnippet(steps.final_response || "")}</div>`,
    },
    {
      num: 10,
      title: "Database Persistence (SQLite)",
      desc: "Storage state for message logging, memory query tracking, and statistics.",
      render: () => {
        return steps.saved_to_history
          ? `<span class="intent-badge badge-greeting">&check; Committed to SQLite (chatbot.db)</span>`
          : `<span class="intent-badge badge-small_talk">&bull; Dry Run Inspection (Not saved to chat history)</span>`;
      },
    },
  ];

  stages.forEach((stage, idx) => {
    const card = document.createElement("div");
    card.className = "timeline-step-card";
    card.style.animationDelay = `${idx * 65}ms`;

    card.innerHTML = `
      <div class="step-card-header">
        <div class="step-badge-group">
          <span class="step-number">${stage.num}</span>
          <div>
            <div class="step-title">${stage.title}</div>
            <div class="step-subtext">${stage.desc}</div>
          </div>
        </div>
      </div>
      <div class="step-content">
        ${stage.render()}
      </div>
    `;

    container.appendChild(card);
  });
}

function initWorkflow() {
  DOM.btnAnalyzePipeline.addEventListener("click", async () => {
    const text = DOM.inspectorInput.value.trim();
    if (!text) return;

    DOM.btnAnalyzePipeline.disabled = true;
    DOM.btnAnalyzePipeline.innerHTML = `<span>Analyzing...</span>`;

    try {
      const response = await fetch("/api/process_text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });

      const data = await response.json();
      if (data.pipeline_steps) {
        renderPipelineTimeline(data.pipeline_steps);
      }
    } catch (err) {
      alert("Error processing sentence through NLP pipeline.");
    } finally {
      DOM.btnAnalyzePipeline.disabled = false;
      DOM.btnAnalyzePipeline.innerHTML = `
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <circle cx="11" cy="11" r="8"></circle>
          <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
        </svg>
        <span>Analyze Pipeline</span>
      `;
    }
  });

  DOM.inspectorInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      DOM.btnAnalyzePipeline.click();
    }
  });
}

/* ==========================================================================
   Tab 3: History & Analytics Management
   ========================================================================== */
async function loadStats() {
  try {
    const response = await fetch("/api/stats");
    if (!response.ok) throw new Error("Statistics request failed.");
    const stats = await response.json();
    DOM.statTotalChats.textContent = stats.total_chats || 0;
    DOM.statTotalMessages.textContent = stats.total_messages || 0;
    DOM.statMostAsked.textContent = stats.most_asked_topic || "None yet";
    return stats;
  } catch (err) {
    console.error("Failed to load statistics:", err);
    return null;
  }
}

function renderAnalyticsBars(container, items, labelKey) {
  if (!items.length) {
    container.innerHTML = `<div class="analytics-empty">No interaction data yet.</div>`;
    return;
  }

  const maxCount = Math.max(...items.map((item) => item.count));
  container.innerHTML = items.map((item) => {
    const label = escapeHtml(item[labelKey]);
    const accessibleLabel = escapeAttribute(item[labelKey]);
    const count = Number(item.count) || 0;
    const width = maxCount ? Math.max(4, (count / maxCount) * 100) : 0;
    return `
      <div class="analytics-bar-row">
        <span class="analytics-bar-label" title="${accessibleLabel}">${label}</span>
        <div class="bar-track" role="img" aria-label="${accessibleLabel}: ${count}">
          <div class="bar-fill" style="width:${width}%"></div>
        </div>
        <span class="bar-value">${count}</span>
      </div>
    `;
  }).join("");
}

function renderAnalytics(stats) {
  DOM.analyticsTotalChats.textContent = stats.total_chats || 0;
  DOM.analyticsTotalMessages.textContent = stats.total_messages || 0;
  DOM.analyticsUnanswered.textContent = stats.unanswered_questions || 0;
  DOM.analyticsUnansweredRate.textContent = `${Math.round((stats.unanswered_rate || 0) * 100)}%`;
  renderAnalyticsBars(DOM.analyticsTopics, stats.topics || [], "topic");
  renderAnalyticsBars(DOM.analyticsIntents, stats.intents || [], "intent");
  renderDailyUsageChart(stats.daily_activity || []);

  const unanswered = stats.unanswered || [];
  DOM.analyticsUnansweredList.innerHTML = unanswered.length
    ? unanswered.map((item) => `
      <div class="analytics-unanswered-row">
        <span class="analytics-question">${escapeHtml(item.question)}</span>
        <span class="analytics-frequency">${item.count} ${item.count === 1 ? "time" : "times"}</span>
      </div>
    `).join("")
    : `<div class="analytics-empty">No unanswered questions have been recorded. Keep chatting to build interaction insights.</div>`;
}

function renderDailyUsageChart(activity) {
  if (!activity.length) {
    DOM.analyticsTrendChart.innerHTML = `<div class="analytics-empty">No daily activity data is available.</div>`;
    return;
  }

  const width = 720;
  const height = 260;
  const left = 48;
  const right = 704;
  const top = 20;
  const bottom = 198;
  const maxValue = Math.max(1, ...activity.map((day) => Math.max(day.user_messages, day.unanswered)));
  const x = (index) => left + (activity.length === 1 ? 0 : (index / (activity.length - 1)) * (right - left));
  const y = (value) => bottom - (value / maxValue) * (bottom - top);
  const linePoints = (key) => activity.map((day, index) => `${x(index)},${y(day[key])}`).join(" ");
  const tickIndexes = activity
    .map((_, index) => index)
    .filter((index) => index % 3 === 0 || index === activity.length - 1);
  const grid = [0, Math.ceil(maxValue / 2), maxValue]
    .filter((value, index, values) => values.indexOf(value) === index)
    .map((value) => `
      <g>
        <line x1="${left}" y1="${y(value)}" x2="${right}" y2="${y(value)}" class="chart-grid-line"></line>
        <text x="${left - 10}" y="${y(value) + 4}" text-anchor="end" class="chart-axis-label">${value}</text>
      </g>
    `).join("");
  const labels = tickIndexes.map((index) => `
    <text x="${x(index)}" y="${bottom + 24}" text-anchor="middle" class="chart-axis-label">${escapeHtml(activity[index].date.slice(5))}</text>
  `).join("");
  const points = (key, seriesLabel, seriesClass) => activity.map((day, index) => `
    <circle cx="${x(index)}" cy="${y(day[key])}" r="3.5" class="chart-point ${seriesClass}">
      <title>${escapeHtml(day.date)}: ${day[key]} ${seriesLabel}</title>
    </circle>
  `).join("");

  DOM.analyticsTrendChart.innerHTML = `
    <svg class="usage-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Daily user questions and unanswered questions for the last 14 days">
      ${grid}
      <polyline points="${linePoints("user_messages")}" class="chart-line messages-line"></polyline>
      <polyline points="${linePoints("unanswered")}" class="chart-line unanswered-line"></polyline>
      ${points("user_messages", "user questions", "messages-point")}
      ${points("unanswered", "unanswered questions", "unanswered-point")}
      ${labels}
    </svg>
  `;
}

async function loadAnalytics() {
  const stats = await loadStats();
  if (stats) renderAnalytics(stats);
  else {
    DOM.analyticsTopics.innerHTML = `<div class="analytics-empty">Analytics could not be loaded. Please refresh and try again.</div>`;
    DOM.analyticsIntents.innerHTML = `<div class="analytics-empty">Analytics could not be loaded.</div>`;
    DOM.analyticsUnansweredList.innerHTML = `<div class="analytics-empty">Analytics could not be loaded.</div>`;
  }
}

async function loadHistory(searchQuery = "") {
  try {
    let url = "/api/history";
    if (searchQuery) {
      url += `&search=${encodeURIComponent(searchQuery)}`;
    }

    const response = await fetch(url);
    const data = await response.json();
    renderHistoryList(data.history || {});
  } catch (err) {
    console.error("Failed to load history:", err);
  }
}

function renderHistoryList(groupedHistory) {
  const container = DOM.historyList;
  container.innerHTML = "";

  const dateKeys = Object.keys(groupedHistory);

  if (!dateKeys.length) {
    container.innerHTML = `
      <div class="empty-state">
        <div class="empty-icon">
          <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
            <circle cx="12" cy="12" r="10"></circle>
            <polyline points="12 6 12 12 16 14"></polyline>
          </svg>
        </div>
        <div class="empty-title">No Conversations Found</div>
        <div class="empty-subtitle">No chats match your current filter. Start chatting in the Chat tab!</div>
      </div>
    `;
    return;
  }

  dateKeys.forEach((dateLabel) => {
    const groupEl = document.createElement("div");
    groupEl.className = "history-date-group";

    const headerEl = document.createElement("div");
    headerEl.className = "history-date-header";
    headerEl.textContent = dateLabel;
    groupEl.appendChild(headerEl);

    const convs = groupedHistory[dateLabel];
    convs.forEach((conv) => {
      const itemEl = document.createElement("div");
      itemEl.className = "conversation-item";
      itemEl.innerHTML = `
        <div class="conv-info">
          <div class="conv-title">${escapeHtml(conv.title || "Conversation")}</div>
          <div class="conv-meta">
            <span>${conv.message_count} messages</span>
            <span>&bull;</span>
            <span>${conv.updated_at}</span>
          </div>
        </div>
        <div class="conv-actions">
          <button class="btn btn-secondary btn-sm" data-action="view" data-id="${conv.id}">
            View
          </button>
          <button class="btn-icon-danger" data-action="delete" data-id="${conv.id}" title="Delete Conversation">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <polyline points="3 6 5 6 21 6"></polyline>
              <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
            </svg>
          </button>
        </div>
      `;

      // Click to view
      itemEl.addEventListener("click", (e) => {
        const deleteBtn = e.target.closest('[data-action="delete"]');
        if (deleteBtn) {
          e.stopPropagation();
          deleteConversation(conv.id);
          return;
        }
        openConversationModal(conv.id, conv.title, conv.updated_at);
      });

      groupEl.appendChild(itemEl);
    });

    container.appendChild(groupEl);
  });
}

async function deleteConversation(conversationId) {
  if (!confirm("Are you sure you want to delete this conversation?")) return;

  try {
    await fetch(`/api/history/${encodeURIComponent(conversationId)}`, {
      method: "DELETE",
    });
    loadHistory(DOM.historySearchInput.value.trim());
    loadStats();
  } catch (err) {
    alert("Failed to delete conversation.");
  }
}

async function openConversationModal(conversationId, title, date) {
  DOM.modalChatTitle.textContent = title || "Conversation Transcript";
  DOM.modalChatMeta.textContent = `Last active: ${date}`;
  DOM.modalChatBody.innerHTML = `<div style="text-align:center; padding:1.5rem; color:var(--text-muted);">Loading transcript...</div>`;
  DOM.historyModal.style.display = "flex";

  try {
    const response = await fetch(`/api/history/${encodeURIComponent(conversationId)}`);
    const data = await response.json();
    const messages = data.messages || [];

    if (!messages.length) {
      DOM.modalChatBody.innerHTML = `<div style="text-align:center; color:var(--text-muted);">No messages in this chat.</div>`;
      return;
    }

    DOM.modalChatBody.innerHTML = messages
      .map((msg) => {
        const isUser = msg.sender === "user";
        const intentBadge = msg.intent
          ? `<span class="intent-badge badge-${msg.intent}">${msg.intent}</span>`
          : "";
        return `
          <div class="message-row ${isUser ? "user" : "bot"}" style="max-width:92%;">
            <div class="message-bubble">
              <div class="message-meta">
                ${intentBadge}
                <span class="message-time">${msg.timestamp || ""}</span>
              </div>
              <div class="message-text">${parseMarkdownSnippet(msg.message_text)}</div>
            </div>
          </div>
        `;
      })
      .join("");
  } catch (err) {
    DOM.modalChatBody.innerHTML = `<div style="color:var(--accent-rose);">Failed to load messages.</div>`;
  }
}

function initHistory() {
  DOM.btnRefreshAnalytics.addEventListener("click", loadAnalytics);
  DOM.btnAnalyticsHistory.addEventListener("click", () => {
    document.getElementById("tab-btn-history").click();
  });

  // Live search debounce
  let searchTimer;
  DOM.historySearchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      loadHistory(DOM.historySearchInput.value.trim());
    }, 250);
  });

  // Clear all history
  DOM.btnClearAllHistory.addEventListener("click", async () => {
    if (!confirm("Are you sure you want to clear ALL past chat conversations? This cannot be undone.")) return;

    try {
      await fetch("/api/history", {
        method: "DELETE",
      });
      loadHistory();
      loadStats();
    } catch (err) {
      alert("Failed to clear history.");
    }
  });

  // Modal close handlers
  const closeModal = () => {
    DOM.historyModal.style.display = "none";
  };
  DOM.btnCloseModal.addEventListener("click", closeModal);
  DOM.btnModalCloseAction.addEventListener("click", closeModal);
  DOM.historyModal.addEventListener("click", (e) => {
    if (e.target === DOM.historyModal) closeModal();
  });
}

/* ==========================================================================
   Train Assistant
   ========================================================================= */
function getAdminHeaders() {
  const password = sessionStorage.getItem("chatbot_admin_password") || "";
  return {
    "Content-Type": "application/json",
    "X-Admin-Password": password,
  };
}

function setTrainAssistantLocked(locked, message = "Admin password required.") {
  DOM.trainAdminContent.querySelectorAll("button, input, textarea, select").forEach((control) => {
    control.disabled = locked;
  });
  if (!locked) return;

  STATE.knowledgeEntries = [];
  DOM.kbEntryCount.textContent = "0 entries";
  DOM.kbTableWrap.innerHTML = "";
  DOM.unansweredList.innerHTML = "";
  DOM.intentSelect.innerHTML = "";
  DOM.intentExamplesList.innerHTML = "";
  DOM.trainingStatus.textContent = message;
  DOM.evaluationMetrics.innerHTML = "";
  DOM.confusionMatrix.innerHTML = `<div class="analytics-empty">${escapeHtml(message)}</div>`;
  DOM.trainTestResults.innerHTML = "";
}

async function fetchAdminJson(url, options = {}) {
  const headers = { ...getAdminHeaders(), ...(options.headers || {}) };
  const response = await fetch(url, { ...options, headers });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401) {
      sessionStorage.removeItem("chatbot_admin_password");
      setTrainAssistantLocked(true, "Admin session expired or invalid. Enter your password to unlock.");
      throw new Error("Admin session expired or invalid. Enter your password to unlock.");
    }
    throw new Error(payload.error || "Request failed.");
  }
  return payload;
}

function setAdminPassword() {
  const password = DOM.adminPasswordInput.value.trim();
  if (!password) {
    alert("Please enter the admin password.");
    return;
  }
  sessionStorage.setItem("chatbot_admin_password", password);
  DOM.adminPasswordInput.value = "";
  loadTrainAssistant();
}

function renderRelatedTopicOptions(entries) {
  const options = ["<option value=''>Select related topic</option>"];
  (entries || []).forEach((entry) => {
    options.push(`<option value="${escapeHtml(entry.topic)}">${escapeHtml(entry.topic)}</option>`);
  });
  DOM.kbRelatedTopic.innerHTML = options.join("");
}

function switchKnowledgePanel(panelId) {
  const panels = {
    "kb-list-panel": DOM.kbListTabButton,
    "kb-form-panel": DOM.kbFormTabButton,
  };
  if (!Object.prototype.hasOwnProperty.call(panels, panelId)) return;

  Object.entries(panels).forEach(([id, button]) => {
    const isActive = id === panelId;
    document.getElementById(id).hidden = !isActive;
    button.classList.toggle("active", isActive);
    button.setAttribute("aria-selected", String(isActive));
    button.tabIndex = isActive ? 0 : -1;
  });
}

function resetKbForm() {
  DOM.kbForm.reset();
  STATE.answeringUnansweredQuestion = null;
  DOM.kbId.value = "";
  DOM.kbFormHeading.textContent = "Add Knowledge Entry";
  DOM.kbFormError.textContent = "";
  DOM.btnKbCancel.hidden = true;
  document.querySelectorAll(".error-text").forEach((el) => { el.textContent = ""; });
}

function validateKbForm() {
  const topic = DOM.kbTopic.value.trim();
  const questions = DOM.kbQuestions.value.trim().split(/\r?\n/);
  const answer = DOM.kbAnswer.value.trim();
  const errors = {
    topic: !topic ? "Topic is required." : "",
    questions: questions.length < 3 || questions.some((question) => question.trim().length < 5)
      ? "Enter at least three non-empty questions, each at least five characters long."
      : "",
    answer: answer.length < 20 ? "Answer must be at least 20 characters." : "",
    example: !DOM.kbExample.value.trim() ? "Example is required." : "",
    related: !DOM.kbRelatedTopic.value ? "Select a related topic." : "",
  };
  document.getElementById("kb-topic-error").textContent = errors.topic;
  document.getElementById("kb-questions-error").textContent = errors.questions;
  document.getElementById("kb-answer-error").textContent = errors.answer;
  document.getElementById("kb-example-error").textContent = errors.example;
  document.getElementById("kb-related-error").textContent = errors.related;
  const error = Object.values(errors).find(Boolean);
  DOM.kbFormError.textContent = error || "";
  return !error;
}

async function loadKnowledgeBase() {
  try {
    const data = await fetchAdminJson("/api/kb");
    STATE.knowledgeEntries = data.entries || [];
    renderRelatedTopicOptions(data.entries || []);
    renderKnowledgeBaseTable(data.entries || []);
  } catch (err) {
    DOM.kbTableWrap.innerHTML = `<div class="empty-state"><div class="empty-subtitle">${escapeHtml(err.message)}</div></div>`;
  }
}

function renderKnowledgeBaseTable(entries) {
  const list = entries || [];
  DOM.kbEntryCount.textContent = `${list.length} entr${list.length === 1 ? "y" : "ies"}`;
  DOM.kbTableWrap.innerHTML = "";
  if (!list.length) {
    DOM.kbTableWrap.innerHTML = '<div class="empty-subtitle">No entries yet.</div>';
    return;
  }

  const filtered = list.filter((entry) => {
    const q = (DOM.kbSearch.value || "").toLowerCase();
    if (!q) return true;
    return `${entry.topic || ""} ${entry.answer || ""}`.toLowerCase().includes(q);
  });

  const rows = filtered.map((entry) => `
    <tr>
      <td>${escapeHtml(entry.topic || "")}</td>
      <td>${(entry.questions || []).length}</td>
      <td>${escapeHtml((entry.answer || "").slice(0, 60))}</td>
      <td>
        <button class="btn btn-secondary btn-sm" data-edit-id="${escapeHtml(entry.id)}">Edit</button>
        <button class="btn btn-danger btn-sm" data-delete-id="${escapeHtml(entry.id)}">Delete</button>
      </td>
    </tr>
  `).join("");

  DOM.kbTableWrap.innerHTML = `
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Topic</th><th>Questions</th><th>Answer</th><th>Actions</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;

  DOM.kbTableWrap.querySelectorAll("[data-edit-id]").forEach((button) => {
    button.addEventListener("click", () => {
      populateEntryForm(button.getAttribute("data-edit-id"));
      switchKnowledgePanel("kb-form-panel");
    });
  });
  DOM.kbTableWrap.querySelectorAll("[data-delete-id]").forEach((button) => {
    button.addEventListener("click", () => deleteKnowledgeEntry(button.getAttribute("data-delete-id")));
  });
}

async function populateEntryForm(entryId) {
  const entry = STATE.knowledgeEntries.find((item) => String(item.id) === String(entryId));
  if (!entry) return;
  STATE.answeringUnansweredQuestion = null;
  DOM.kbId.value = entry.id;
  DOM.kbFormHeading.textContent = "Edit Knowledge Entry";
  DOM.btnKbCancel.hidden = false;
  DOM.kbTopic.value = entry.topic || "";
  DOM.kbQuestions.value = (entry.questions || []).join("\n");
  DOM.kbAnswer.value = entry.answer || "";
  DOM.kbExample.value = entry.example || "";
  DOM.kbRelatedTopic.value = entry.related_topic || "";
}

async function deleteKnowledgeEntry(entryId) {
  if (!confirm("Delete this knowledge-base entry?")) return;
  try {
    await fetchAdminJson(`/api/kb/${encodeURIComponent(entryId)}`, { method: "DELETE" });
    resetKbForm();
    loadKnowledgeBase();
  } catch (err) {
    alert(err.message);
  }
}

async function submitKnowledgeEntry(event) {
  event.preventDefault();
  if (!validateKbForm()) return;
  DOM.kbFormError.textContent = "";
  const payload = {
    topic: DOM.kbTopic.value,
    question_variations: DOM.kbQuestions.value,
    answer: DOM.kbAnswer.value,
    example: DOM.kbExample.value,
    related_topic: DOM.kbRelatedTopic.value,
  };

  const answeredQuestion = STATE.answeringUnansweredQuestion;
  try {
    if (DOM.kbId.value) {
      await fetchAdminJson(`/api/kb/${encodeURIComponent(DOM.kbId.value)}`, {
        method: "PUT",
        body: JSON.stringify(payload),
      });
    } else {
      await fetchAdminJson("/api/kb", {
        method: "POST",
        body: JSON.stringify(payload),
      });
    }
    if (answeredQuestion) {
      try {
        await fetchAdminJson("/api/unanswered/dismiss", {
          method: "POST",
          body: JSON.stringify({ question: answeredQuestion }),
        });
      } catch (err) {
        alert(`The answer was saved, but the unanswered question could not be cleared: ${err.message}`);
      }
    }
    STATE.answeringUnansweredQuestion = null;
    resetKbForm();
    switchKnowledgePanel("kb-list-panel");
    await loadKnowledgeBase();
    await loadUnansweredQuestions();
  } catch (err) {
    DOM.kbFormError.textContent = err.message;
  }
}

async function loadUnansweredQuestions() {
  try {
    const data = await fetchAdminJson("/api/unanswered");
    const items = data.items || [];
    if (!items.length) {
      DOM.unansweredList.innerHTML = '<div class="empty-subtitle">No unanswered questions.</div>';
      return;
    }
    DOM.unansweredList.innerHTML = items.map((item) => `
      <div class="unanswered-row">
        <div>
          <strong>${escapeHtml(item.question || "")}</strong>
          <div class="small-meta">${item.is_sample ? "Sample question" : `Asked ${item.count} time(s)`}</div>
        </div>
        <div class="row-actions">
          <button class="btn btn-secondary btn-sm" data-add-answer="${escapeHtml(item.question)}">Add answer</button>
          <button class="btn btn-danger btn-sm" data-dismiss-question="${escapeHtml(item.question)}">Dismiss</button>
        </div>
      </div>
    `).join("");

    DOM.unansweredList.querySelectorAll("[data-add-answer]").forEach((button) => {
      button.addEventListener("click", () => {
        const question = button.getAttribute("data-add-answer");
        resetKbForm();
        DOM.kbQuestions.value = question;
        STATE.answeringUnansweredQuestion = question;
        switchKnowledgePanel("kb-form-panel");
        DOM.kbTopic.focus();
      });
    });

    DOM.unansweredList.querySelectorAll("[data-dismiss-question]").forEach((button) => {
      button.addEventListener("click", async () => {
        const question = button.getAttribute("data-dismiss-question");
        try {
          await fetchAdminJson("/api/unanswered/dismiss", {
            method: "POST",
            body: JSON.stringify({ question }),
          });
          loadUnansweredQuestions();
        } catch (err) {
          alert(err.message);
        }
      });
    });
  } catch (err) {
    DOM.unansweredList.innerHTML = `<div class="empty-subtitle">${escapeHtml(err.message)}</div>`;
  }
}

async function loadIntentOptions() {
  try {
    const payload = await fetchAdminJson("/api/intents");
    const intents = payload.intents || {};
    localStorage.setItem("chatbot_intent_cache", JSON.stringify(intents));
    const keys = Object.keys(intents);
    DOM.intentSelect.innerHTML = keys.map((tag) => `<option value="${escapeHtml(tag)}">${escapeHtml(tag)}</option>`).join("");
    renderIntentExamples();
  } catch (err) {
    DOM.trainingStatus.textContent = err.message;
  }
}

function renderIntentExamples() {
  const tag = DOM.intentSelect.value;
  const payload = JSON.parse(localStorage.getItem("chatbot_intent_cache") || "{}");
  const examples = payload[tag] || [];
  DOM.intentExamplesList.innerHTML = examples.length
    ? examples.map((example) => `
        <div class="example-row">
          <span>${escapeHtml(example)}</span>
          <button class="btn btn-danger btn-sm" data-remove-example="${escapeHtml(example)}">Remove</button>
        </div>
      `).join("")
    : '<div class="empty-subtitle">No examples yet.</div>';

  DOM.intentExamplesList.querySelectorAll("[data-remove-example]").forEach((button) => {
    button.addEventListener("click", async () => {
      const example = button.getAttribute("data-remove-example");
      try {
        await fetchAdminJson(`/api/intents/${encodeURIComponent(tag)}/examples`, {
          method: "DELETE",
          body: JSON.stringify({ example }),
        });
        loadIntentOptions();
      } catch (err) {
        alert(err.message);
      }
    });
  });
}

async function addIntentExample() {
  const tag = DOM.intentSelect.value;
  const example = DOM.intentExampleInput.value.trim();
  if (!example) return;
  try {
    await fetchAdminJson(`/api/intents/${encodeURIComponent(tag)}/examples`, {
      method: "POST",
      body: JSON.stringify({ example }),
    });
    DOM.intentExampleInput.value = "";
    loadIntentOptions();
  } catch (err) {
    alert(err.message);
  }
}

async function retrainIntentModel() {
  DOM.trainingStatus.textContent = "Retraining model...";
  DOM.btnRetrainModel.disabled = true;
  try {
    const response = await fetchAdminJson("/api/retrain", { method: "POST" });
    DOM.trainingStatus.innerHTML = `
      <div>Validation completed (${response.evaluation_examples} examples). Last run: ${escapeHtml(response.timestamp)}</div>
    `;
    renderTrainingEvaluation(response);
  } catch (err) {
    DOM.trainingStatus.textContent = err.message;
  } finally {
    DOM.btnRetrainModel.disabled = !sessionStorage.getItem("chatbot_admin_password");
  }
}

function renderTrainingEvaluation(metrics) {
  const labels = metrics.labels || [];
  const matrix = metrics.confusion_matrix || [];
  if (!labels.length || matrix.length !== labels.length) {
    DOM.evaluationMetrics.innerHTML = "";
    DOM.confusionMatrix.innerHTML = `<div class="analytics-empty">No validation confusion matrix is available yet.</div>`;
    return;
  }

  DOM.evaluationMetrics.innerHTML = [
    ["Accuracy", metrics.accuracy],
    ["Precision", metrics.precision],
    ["Recall", metrics.recall],
    ["F1-score", metrics.f1_score],
  ].map(([label, value]) => `
    <div class="evaluation-metric">
      <span>${label}</span>
      <strong>${Math.round((Number(value) || 0) * 100)}%</strong>
    </div>
  `).join("");

  const maxCount = Math.max(1, ...matrix.flat());
  const headerCells = labels.map((label) => `<th scope="col">${escapeHtml(label)}</th>`).join("");
  const rows = matrix.map((row, rowIndex) => `
    <tr>
      <th scope="row">${escapeHtml(labels[rowIndex])}</th>
      ${row.map((count) => {
        const strength = 0.06 + (Number(count) / maxCount) * 0.62;
        return `<td style="--matrix-strength:${strength}" aria-label="${count}">${count}</td>`;
      }).join("")}
    </tr>
  `).join("");

  DOM.confusionMatrix.innerHTML = `
    <table>
      <caption>Actual intent by predicted intent</caption>
      <thead><tr><th scope="col">Actual \\ Predicted</th>${headerCells}</tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

async function loadTrainStatus() {
  try {
    const payload = await fetchAdminJson("/api/train_status");
    const last = payload.last_training || null;
    if (last) {
      DOM.trainingStatus.textContent = `Last training: ${last.timestamp}`;
      renderTrainingEvaluation(last);
    } else {
      DOM.trainingStatus.textContent = "No training has run yet.";
      renderTrainingEvaluation({});
    }
  } catch (err) {
    DOM.trainingStatus.textContent = err.message;
  }
}

async function testTrainAssistantQuestion() {
  const text = DOM.trainTestInput.value.trim();
  if (!text) return;
  try {
    const response = await fetch("/api/process_text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json();
    const retrieval = data.pipeline_steps && data.pipeline_steps.retrieval ? data.pipeline_steps.retrieval : {};
    DOM.trainTestResults.innerHTML = `
      <div><strong>Intent:</strong> ${escapeHtml(data.intent || "N/A")}</div>
      <div><strong>Matched topic:</strong> ${escapeHtml(retrieval.topic || "N/A")}</div>
      <div><strong>Similarity:</strong> ${retrieval.similarity || 0}</div>
    `;
  } catch (err) {
    DOM.trainTestResults.textContent = err.message;
  }
}

async function loadTrainAssistant() {
  const password = sessionStorage.getItem("chatbot_admin_password") || "";
  if (!password) {
    setTrainAssistantLocked(true);
    return;
  }
  setTrainAssistantLocked(true, "Checking admin access...");
  try {
    const data = await fetchAdminJson("/api/kb");
    setTrainAssistantLocked(false);
    STATE.knowledgeEntries = data.entries || [];
    renderRelatedTopicOptions(data.entries || []);
    renderKnowledgeBaseTable(data.entries || []);
    await loadUnansweredQuestions();
    await loadIntentOptions();
    await loadTrainStatus();
  } catch (err) {
    DOM.trainingStatus.textContent = err.message;
  }
}

function initTrainAssistant() {
  DOM.btnAdminLogin.addEventListener("click", setAdminPassword);
  [DOM.kbListTabButton, DOM.kbFormTabButton].forEach((button) => {
    button.addEventListener("click", () => switchKnowledgePanel(button.dataset.trainPanel));
  });
  DOM.btnAddKbEntry.addEventListener("click", () => {
    STATE.answeringUnansweredQuestion = null;
    resetKbForm();
    switchKnowledgePanel("kb-form-panel");
    DOM.kbTopic.focus();
  });
  DOM.kbForm.addEventListener("submit", submitKnowledgeEntry);
  DOM.btnKbCancel = document.getElementById("btn-kb-cancel");
  DOM.btnKbCancel.addEventListener("click", () => {
    resetKbForm();
    switchKnowledgePanel("kb-list-panel");
  });
  DOM.btnKbCancel.hidden = true;
  DOM.btnAddIntentExample.addEventListener("click", addIntentExample);
  DOM.btnRetrainModel.addEventListener("click", retrainIntentModel);
  DOM.intentSelect.addEventListener("change", renderIntentExamples);
  DOM.btnTrainTest.addEventListener("click", testTrainAssistantQuestion);
  DOM.kbSearch.addEventListener("input", () => renderKnowledgeBaseTable(STATE.knowledgeEntries));
  switchKnowledgePanel("kb-list-panel");
  loadTrainAssistant();
}

/* ==========================================================================
   Application Initialization
   ========================================================================= */
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  document.getElementById("btn-logout").addEventListener("click", async () => {
    try {
      await fetch("/api/auth/logout", { method: "POST" });
      window.location.assign("/login");
    } catch (error) {
      alert("Could not sign out. Please try again.");
    }
  });
  initTabs();
  initChat();
  initWorkflow();
  initHistory();
  initTrainAssistant();
});
