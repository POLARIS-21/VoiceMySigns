const toggleBtn = document.getElementById('toggle-asl');
const logBtn = document.getElementById('toggle-logging');
const video = document.getElementById('video');
const recognizedTextEl = document.getElementById('recognized-text');
const barFill = document.getElementById('bar-fill');
const barPercent = document.getElementById('bar-percent');
const topkContainer = document.getElementById('topk');
const statusText = document.getElementById('status-text');
const speakBtn = document.getElementById('speak-btn');
const copyBtn = document.getElementById('copy-btn');
const clearBtn = document.getElementById('clear-btn');

// ============= API CALLS =============
async function callApi(path, method = 'GET') {
  try {
    const r = await fetch(path, { method });
    return r.json();
  } catch (e) {
    console.error('API call failed:', e);
    return {};
  }
}

// ============= TOGGLE BUTTONS =============
toggleBtn.addEventListener('click', async () => {
  const res = await callApi('/toggle_asl');
  updateToggleButtons(res);
});

logBtn.addEventListener('click', async () => {
  const res = await callApi('/toggle_logging');
  updateToggleButtons(res);
});

function updateToggleButtons(res) {
  if (res.show_asl_ui !== undefined) {
    toggleBtn.innerHTML = (res.show_asl_ui ? '<span class="btn-icon">👁️</span> ASL' : '<span class="btn-icon">👁️</span> ASL');
  }
  if (res.logging_enabled !== undefined) {
    logBtn.innerHTML = (res.logging_enabled ? '<span class="btn-icon">📝</span> Log' : '<span class="btn-icon">📝</span> Log');
  }
}

// ============= KEYBOARD SHORTCUTS =============
window.addEventListener('keydown', async (e) => {
  if (e.key === 'a' || e.key === 'A') {
    const res = await callApi('/toggle_asl');
    updateToggleButtons(res);
  }
  if (e.key === 'l' || e.key === 'L') {
    const res = await callApi('/toggle_logging');
    updateToggleButtons(res);
  }
  if ((e.key === 't' || e.key === 'T') && e.ctrlKey) {
    await fetch('/toggle_render_text');
  }
});

// ============= INITIALIZE =============
(async () => {
  const res = await callApi('/status');
  updateToggleButtons(res);
})();

// ============= POLLING FOR ASL STATUS =============
let _lastConf = 0.0;
let currentText = '';

async function pollAslStatus() {
  try {
    const res = await callApi('/api/asl_status');
    const frameConf = (res.conf !== undefined) ? parseFloat(res.conf || 0.0) : parseFloat(res.avg_conf || 0.0);
    const conf = Math.max(0, Math.min(1, (_lastConf * 0.15) + (frameConf * 0.85)));
    _lastConf = conf;
    
    const recent = res.recent || '';
    currentText = recent;
    recognizedTextEl.innerHTML = recent === '' ? 'Position your hands in the frame.<br/>Translated text will appear here as you sign.' : escapeHtml(recent);
    
    barFill.style.width = Math.round(conf * 100) + '%';
    barPercent.textContent = Math.round(conf * 100) + '%';
    
    if (Array.isArray(res.topk)) {
      renderTopK(res.topk.slice(0, 3));
    }
  } catch (e) {
    console.error('Poll error:', e);
  }
}

setInterval(pollAslStatus, 80);

// ============= RENDER TOP-K PREDICTIONS =============
function renderTopK(topk) {
  while (topkContainer.children.length < topk.length) {
    const el = document.createElement('div');
    el.className = 'item';
    el.innerHTML = `<div class="label">A</div><div class="bar-mini"><div class="fill-mini"></div></div><div class="percent">0%</div>`;
    topkContainer.appendChild(el);
  }
  
  while (topkContainer.children.length > topk.length) {
    topkContainer.removeChild(topkContainer.lastChild);
  }
  
  for (let i = 0; i < topk.length; i++) {
    const item = topkContainer.children[i];
    const labEl = item.querySelector('.label');
    const fill = item.querySelector('.fill-mini');
    const pctEl = item.querySelector('.percent');
    const obj = topk[i];
    
    labEl.textContent = obj.label;
    const p = Math.round(obj.prob * 100);
    fill.style.width = p + '%';
    pctEl.textContent = p + '%';
  }
}

// ============= HTML ESCAPE =============
function escapeHtml(s) {
  return s.replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\n/g, '<br/>');
}

// ============= ACTION BUTTONS =============

// SPEAK BUTTON
if ('speechSynthesis' in window) {
  speakBtn.addEventListener('click', () => {
    const text = currentText.trim();
    if (text && text !== '') {
      // Cancel any previous speech
      window.speechSynthesis.cancel();
      
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 0.9;
      utter.pitch = 1.0;
      utter.volume = 1.0;
      
      speakBtn.textContent = '⏹️ Speaking...';
      utter.onend = () => {
        speakBtn.innerHTML = '<span class="btn-icon">🔊</span> Speak';
      };
      
      window.speechSynthesis.speak(utter);
    }
  });
}

// COPY BUTTON
copyBtn.addEventListener('click', async () => {
  try {
    const text = currentText.trim();
    if (text) {
      await navigator.clipboard.writeText(text);
      const originalText = copyBtn.innerHTML;
      copyBtn.innerHTML = '<span class="btn-icon">✓</span> Copied!';
      setTimeout(() => {
        copyBtn.innerHTML = originalText;
      }, 1500);
      statusText.textContent = 'Copied to clipboard';
      setTimeout(() => {
        statusText.textContent = 'Ready';
      }, 2000);
    }
  } catch (e) {
    console.error('Copy failed:', e);
    statusText.textContent = 'Copy failed';
    setTimeout(() => {
      statusText.textContent = 'Ready';
    }, 2000);
  }
});

// CLEAR BUTTON
clearBtn.addEventListener('click', async () => {
  try {
    await fetch('/api/clear_asl', { method: 'POST' });
    currentText = '';
    recognizedTextEl.innerHTML = 'Position your hands in the frame.<br/>Translated text will appear here as you sign.';
    barFill.style.width = '0%';
    barPercent.textContent = '0%';
    statusText.textContent = 'Cleared';
    setTimeout(() => {
      statusText.textContent = 'Ready';
    }, 1500);
  } catch (e) {
    console.error('Clear failed:', e);
    statusText.textContent = 'Clear failed';
    setTimeout(() => {
      statusText.textContent = 'Ready';
    }, 2000);
  }
});

