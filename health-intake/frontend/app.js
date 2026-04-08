/**
 * MedIntake — Frontend Application
 * Manages the full patient intake flow via RL-powered API
 */

'use strict';

// ── Config ──────────────────────────────────────────────────────────────────
const API_BASE = window.location.origin + '/api';

// ── State ───────────────────────────────────────────────────────────────────
let sessionId     = null;
let currentAction = null;   // action_index pending answer
let currentQId    = null;
let stepCount     = 0;
let maxSteps      = 15;
let isWaiting     = false;
let recognition   = null;
let isRecording   = false;

// ── DOM refs ────────────────────────────────────────────────────────────────
const screens = {
  intake:   document.getElementById('screen-intake'),
  chat:     document.getElementById('screen-chat'),
  results:  document.getElementById('screen-results'),
};
const $       = id => document.getElementById(id);

// ── Screen management ────────────────────────────────────────────────────────
function showScreen(name) {
  Object.entries(screens).forEach(([k, el]) => {
    el.classList.toggle('active', k === name);
  });
}

// ── Intake form ──────────────────────────────────────────────────────────────
$('btn-start').addEventListener('click', async () => {
  const age    = parseInt($('inp-age').value);
  const gender = document.querySelector('input[name="gender"]:checked')?.value;
  const complaint = $('inp-complaint').value.trim();

  if (!age || age < 1 || age > 120) { shakeField('inp-age'); return; }
  if (!gender) { alert('Please select your biological sex.'); return; }

  $('btn-start').textContent = 'Starting…';
  $('btn-start').disabled = true;

  try {
    const resp = await apiPost('/start-session', { age, gender, chief_complaint: complaint });
    sessionId = resp.session_id;

    // Set up patient info sidebar
    $('sidebar-patient').innerHTML = `
      <strong>${age} yr old · ${capitalize(gender)}</strong><br/>
      Age group: ${capitalize(resp.age_group)}<br/>
      ${complaint ? `"${complaint}"` : ''}
    `;
    applyAgeGroupStyling(resp.age_group);
    showScreen('chat');
    await startChat(complaint);
  } catch (e) {
    console.error(e);
    alert('Could not connect to server. Make sure the backend is running.');
    $('btn-start').textContent = 'Begin Assessment →';
    $('btn-start').disabled = false;
  }
});

// ── Chat flow ─────────────────────────────────────────────────────────────────
async function startChat(complaint) {
  addBotMessage("Hello! I'm your AI health intake assistant. I'll ask you a series of questions to understand your symptoms — please answer as accurately as you can.");
  if (complaint) {
    await sleep(800);
    addBotMessage(`You mentioned: <em>"${escHtml(complaint)}"</em>. Let me gather more details.`);
  }
  await sleep(900);
  await fetchAndAskNextQuestion();
}

async function fetchAndAskNextQuestion() {
  if (!sessionId) return;
  showTypingIndicator();
  await sleep(600);

  try {
    const data = await apiGet(`/next-question/${sessionId}`);
    removeTypingIndicator();

    if (data.done) {
      await finishIntake();
      return;
    }

    currentAction = data.action_index;
    currentQId    = data.question_id;

    addBotMessage(data.question_text, data.category);
    setQuickReplies(data.question_id, data.category);
    enableInput(true);
  } catch (e) {
    removeTypingIndicator();
    addBotMessage('Sorry, I encountered an issue. Please refresh the page.');
    console.error(e);
  }
}

async function submitAnswer(answer) {
  if (isWaiting || !sessionId || currentAction === null) return;
  isWaiting = true;
  enableInput(false);
  clearQuickReplies();

  addUserMessage(answer);
  stepCount++;

  try {
    const state = await apiPost('/submit-answer', {
      session_id:   sessionId,
      action_index: currentAction,
      answer:       answer,
    });

    updateSidebar(state);

    if (state.risk_level === 'critical') {
      showEmergencyBanner();
    }

    if (state.done) {
      await sleep(500);
      await finishIntake();
    } else {
      await fetchAndAskNextQuestion();
    }
  } catch (e) {
    console.error(e);
    addBotMessage('Something went wrong recording your answer. Please try again.');
    enableInput(true);
  } finally {
    isWaiting = false;
  }
}

async function finishIntake() {
  addBotMessage("Thank you for answering all my questions. Let me compile your assessment…");
  showTypingIndicator();
  await sleep(1500);
  removeTypingIndicator();

  const diagnosis = await apiGet(`/final-diagnosis/${sessionId}`);
  renderResults(diagnosis);
  showScreen('results');
}

// ── Message rendering ─────────────────────────────────────────────────────────
function addBotMessage(html, category = null) {
  const msgs = $('chat-messages');
  const wrap = document.createElement('div');
  wrap.className = 'msg bot';

  const categoryBadge = category ? `<span style="font-size:.68rem;background:var(--accent-light);color:var(--accent-dark);padding:.1rem .4rem;border-radius:4px;text-transform:uppercase;letter-spacing:.05em;font-weight:600;margin-right:.4rem">${category}</span>` : '';

  wrap.innerHTML = `
    <div class="msg-avatar">AI</div>
    <div>
      <div class="msg-bubble">${categoryBadge}${html}</div>
      <div class="msg-meta">${timeNow()}</div>
    </div>`;
  msgs.appendChild(wrap);
  scrollBottom(msgs);
}

function addUserMessage(text) {
  const msgs = $('chat-messages');
  const wrap = document.createElement('div');
  wrap.className = 'msg user';
  wrap.innerHTML = `
    <div>
      <div class="msg-bubble">${escHtml(text)}</div>
      <div class="msg-meta">${timeNow()}</div>
    </div>
    <div class="msg-avatar">You</div>`;
  msgs.appendChild(wrap);
  scrollBottom(msgs);
}

let typingEl = null;
function showTypingIndicator() {
  const msgs = $('chat-messages');
  typingEl = document.createElement('div');
  typingEl.className = 'msg bot typing-indicator';
  typingEl.innerHTML = `
    <div class="msg-avatar">AI</div>
    <div class="msg-bubble">
      <div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>
    </div>`;
  msgs.appendChild(typingEl);
  scrollBottom(msgs);
}
function removeTypingIndicator() {
  if (typingEl) { typingEl.remove(); typingEl = null; }
}

// ── Quick replies ─────────────────────────────────────────────────────────────
const QUICK_REPLY_MAP = {
  q_fever:              ['Yes', 'No', 'Not sure'],
  q_cough:              ['Yes, dry', 'Yes, with mucus', 'No'],
  q_shortness_breath:   ['Yes, at rest', 'Only with activity', 'No'],
  q_chest_pain:         ['Yes, sharp', 'Yes, dull/pressure', 'No'],
  q_headache:           ['Yes, mild', 'Yes, severe', 'No'],
  q_nausea:             ['Yes, nauseous', 'Yes, vomited', 'No'],
  q_abdominal_pain:     ['Yes, sharp', 'Yes, cramping', 'No'],
  q_diarrhea:           ['Yes', 'No'],
  q_fatigue:            ['Yes, very tired', 'Slightly', 'No'],
  q_sore_throat:        ['Yes', 'No'],
  q_runny_nose:         ['Yes, runny', 'Yes, blocked', 'No'],
  q_rash:               ['Yes', 'No'],
  q_joint_pain:         ['Yes', 'No'],
  q_urination:          ['Yes, burning', 'More frequent', 'No changes'],
  q_dizziness:          ['Yes', 'No'],
  q_weight_loss:        ['Yes', 'No'],
  q_night_sweats:       ['Yes', 'No'],
  q_chest_pain_radiation: ['Yes', 'No'],
  q_bp_high:            ['Yes', 'No', 'Not sure'],
  q_diabetes:           ['Yes', 'No', 'Pre-diabetic'],
  q_allergies:          ['Yes', 'No', 'Not sure'],
  q_medications:        ['Yes', 'No'],
  q_travel:             ['Yes', 'No'],
  q_contact_sick:       ['Yes', 'No'],
  q_smoking:            ['Yes', 'No', 'Ex-smoker'],
  q_fever_duration:     ['< 1 day', '1–3 days', '3–7 days', '> 1 week'],
  q_headache_severity:  ['1–3 (mild)', '4–6 (moderate)', '7–10 (severe)'],
  q_cough_type:         ['Dry', 'Productive (mucus)', 'Both'],
};

function setQuickReplies(qId, category) {
  const container = $('quick-replies');
  container.innerHTML = '';
  const opts = QUICK_REPLY_MAP[qId] || ['Yes', 'No', 'Not sure'];
  opts.forEach(opt => {
    const btn = document.createElement('button');
    btn.className = 'quick-reply-btn';
    btn.textContent = opt;
    btn.addEventListener('click', () => submitAnswer(opt));
    container.appendChild(btn);
  });
}

function clearQuickReplies() {
  $('quick-replies').innerHTML = '';
}

// ── Sidebar updates ───────────────────────────────────────────────────────────
function updateSidebar(state) {
  // Progress
  const progress = Math.min(100, (state.step_count / maxSteps) * 100);
  $('progress-fill').style.width = `${progress}%`;
  $('progress-label').textContent = `${state.step_count} / ${maxSteps} questions`;

  // Risk
  const riskEl   = $('risk-badge');
  const riskDot  = $('risk-dot');
  const riskText = $('risk-text');
  riskEl.className = `risk-badge ${state.risk_level}`;
  riskText.textContent = capitalize(state.risk_level) + ' Risk';

  // Symptoms
  const tagsEl = $('symptom-tags');
  if (state.symptoms && Object.keys(state.symptoms).length > 0) {
    tagsEl.innerHTML = '';
    Object.entries(state.symptoms)
      .filter(([, v]) => v > 0.3)
      .sort((a, b) => b[1] - a[1])
      .forEach(([sym]) => {
        const tag = document.createElement('span');
        tag.className = 'symptom-tag';
        tag.textContent = formatSymptom(sym);
        tagsEl.appendChild(tag);
      });
  }
}

// ── Emergency banner ──────────────────────────────────────────────────────────
function showEmergencyBanner() {
  if ($('emergency-banner')) return;
  const banner = document.createElement('div');
  banner.id = 'emergency-banner';
  banner.className = 'emergency-banner';
  banner.innerHTML = `<svg viewBox="0 0 20 20" fill="currentColor" width="18"><path fill-rule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clip-rule="evenodd"/></svg>
    <span><strong>High Risk Detected.</strong> Based on your symptoms, please seek immediate medical attention or call emergency services.</span>`;
  $('input-area').before(banner);
}

// ── Results rendering ─────────────────────────────────────────────────────────
function renderResults(data) {
  // Risk gauge
  const riskScore = data.risk_score || 0;
  const riskLevel = data.risk_level || 'low';
  const riskColors = { low: '#16a34a', medium: '#d97706', high: '#dc2626', critical: '#7c3aed' };
  const color = riskColors[riskLevel] || '#e5e7eb';

  document.documentElement.style.setProperty('--risk-color', color);
  $('gauge-risk-text').textContent = capitalize(riskLevel);
  $('gauge-score-text').textContent = `${Math.round(riskScore * 100)}% risk score`;

  // Animate gauge arc (157 = half-circle circumference)
  const offset = 157 - (riskScore * 157);
  setTimeout(() => {
    $('gauge-arc').style.strokeDashoffset = offset;
  }, 200);

  // Diagnoses
  const dxList = $('dx-list');
  dxList.innerHTML = '';
  (data.diagnoses || []).forEach((dx, i) => {
    const div = document.createElement('div');
    div.className = 'dx-item';
    div.style.animationDelay = `${i * 0.08}s`;
    div.innerHTML = `
      <div class="dx-bar-wrap">
        <div class="dx-name">${escHtml(dx.condition)}</div>
        <div class="dx-bar-track"><div class="dx-bar" style="width:0%" data-pct="${dx.probability}"></div></div>
      </div>
      <div class="dx-pct">${dx.probability.toFixed(1)}%</div>`;
    dxList.appendChild(div);
  });
  // Animate bars
  setTimeout(() => {
    document.querySelectorAll('.dx-bar').forEach(bar => {
      bar.style.width = bar.dataset.pct + '%';
    });
  }, 300);

  // Symptoms
  const symList = $('result-symptoms');
  symList.innerHTML = '';
  const syms = data.symptoms || {};
  if (Object.keys(syms).length === 0) {
    symList.innerHTML = '<span style="color:var(--text-light);font-size:.85rem">No specific symptoms recorded.</span>';
  } else {
    Object.entries(syms).sort((a, b) => b[1] - a[1]).forEach(([sym, sev]) => {
      const div = document.createElement('div');
      div.className = 'sym-item';
      const sevLabel = sev > 0.7 ? 'high' : sev > 0.4 ? 'med' : 'low';
      div.innerHTML = `
        <span>${formatSymptom(sym)}</span>
        <span class="sym-sev ${sevLabel}">${sevLabel}</span>`;
      symList.appendChild(div);
    });
  }

  // Disclaimer
  $('results-disclaimer-text').textContent = data.disclaimer || '';
}

// ── Voice input ───────────────────────────────────────────────────────────────
$('btn-mic').addEventListener('click', () => {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) { alert('Voice input not supported in this browser.'); return; }

  if (isRecording) {
    recognition?.stop();
    return;
  }

  recognition = new SpeechRecognition();
  recognition.lang = 'en-US';
  recognition.continuous = false;
  recognition.interimResults = false;

  recognition.onstart = () => {
    isRecording = true;
    $('btn-mic').classList.add('recording');
  };
  recognition.onresult = (e) => {
    const transcript = e.results[0][0].transcript;
    $('chat-input').value = transcript;
  };
  recognition.onend = () => {
    isRecording = false;
    $('btn-mic').classList.remove('recording');
  };
  recognition.start();
});

// ── Text input ────────────────────────────────────────────────────────────────
$('btn-send').addEventListener('click', sendText);
$('chat-input').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendText();
  }
});

function sendText() {
  const val = $('chat-input').value.trim();
  if (!val) return;
  $('chat-input').value = '';
  submitAnswer(val);
}

function enableInput(on) {
  $('chat-input').disabled = !on;
  $('btn-send').disabled = !on;
  $('chat-input').placeholder = on ? 'Type your answer…' : 'Waiting…';
}

// ── Restart ────────────────────────────────────────────────────────────────────
function restartSession() {
  sessionId = null;
  currentAction = null;
  stepCount = 0;
  isWaiting = false;

  $('chat-messages').innerHTML = '';
  $('quick-replies').innerHTML = '';
  $('symptom-tags').innerHTML = '<span class="no-symptoms">None yet</span>';
  $('progress-fill').style.width = '0%';
  $('progress-label').textContent = '0 / 15 questions';
  $('risk-badge').className = 'risk-badge';
  $('risk-text').textContent = 'Assessing…';
  $('inp-age').value = '';
  $('inp-complaint').value = '';
  document.querySelector('input[name="gender"]:checked')?.click();

  document.getElementById('emergency-banner')?.remove();
  showScreen('intake');
}
window.restartSession = restartSession;

// ── Helpers ────────────────────────────────────────────────────────────────────
async function apiGet(path) {
  const r = await fetch(API_BASE + path);
  if (!r.ok) throw new Error(`API ${path}: ${r.status}`);
  return r.json();
}

async function apiPost(path, body) {
  const r = await fetch(API_BASE + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`API ${path}: ${r.status}`);
  return r.json();
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }
function scrollBottom(el) { el.scrollTop = el.scrollHeight; }
function timeNow() {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}
function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function capitalize(s) { return s ? s.charAt(0).toUpperCase() + s.slice(1) : ''; }
function formatSymptom(s) {
  return s.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}
function shakeField(id) {
  const el = $(id);
  el.style.animation = 'none';
  el.offsetHeight; // reflow
  el.style.animation = 'shake .4s ease';
}

function applyAgeGroupStyling(ageGroup) {
  if (ageGroup === 'child') {
    document.body.style.setProperty('--font-body', "'DM Sans', system-ui, sans-serif");
    document.body.style.fontSize = '1.05rem';
  } else if (ageGroup === 'elderly') {
    document.body.style.fontSize = '1.1rem';
  }
}

// Shake animation
const style = document.createElement('style');
style.textContent = `@keyframes shake {
  0%,100%{transform:translateX(0)}
  20%{transform:translateX(-6px)} 40%{transform:translateX(6px)}
  60%{transform:translateX(-4px)} 80%{transform:translateX(4px)}
}`;
document.head.appendChild(style);
