/* ============================================================
   LYNX — Shared JavaScript Utilities
   Used across all pages: login, dashboard, demo, monitoring, audit
   ============================================================ */

// ── Auth Helpers ──────────────────────────────────────────────────────────────

async function lynxFetch(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    credentials: 'include',
  });
  if (res.status === 401) {
    window.location.href = '/';
    throw new Error('Unauthorized');
  }
  return res;
}

// ── Escape HTML ────────────────────────────────────────────────────────────────

function escapeHtml(str) {
  if (str === null || str === undefined) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// ── Number / Date Formatting ─────────────────────────────────────────────────

function fmtMoney(val) {
  if (val === null || val === undefined) return '—';
  return '$' + Number(val).toFixed(2);
}

function fmtDate(dateStr, locale = 'id-ID') {
  if (!dateStr) return '—';
  return new Date(dateStr).toLocaleString(locale, {
    day: '2-digit', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit',
  });
}

// ── Risk Badge Class ──────────────────────────────────────────────────────────

function riskBadgeClass(riskLevel) {
  return { high: 'badge--high', medium: 'badge--medium', low: 'badge--low' }[riskLevel] || 'badge--null';
}

// ── Toast Notifications ──────────────────────────────────────────────────────

function showToast(message, type = 'info', duration = 4000) {
  let container = document.getElementById('lynx-toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'lynx-toast-container';
    container.style.cssText = 'position:fixed;bottom:24px;right:24px;z-index:99999;display:flex;flex-direction:column;gap:10px;align-items:flex-end;pointer-events:none';
    document.body.appendChild(container);
  }

  const toast = document.createElement('div');
  toast.className = `toast toast--${type}`;
  toast.innerHTML = `
    <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
      ${type === 'success' ? '<path stroke-linecap="round" stroke-linejoin="round" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/>' :
        type === 'error'   ? '<path stroke-linecap="round" stroke-linejoin="round" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/>' :
        type === 'warning' ? '<path stroke-linecap="round" stroke-linejoin="round" d="M12 9v2m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/>' :
        '<path stroke-linecap="round" stroke-linejoin="round" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/>'}
    </svg>
    <span>${escapeHtml(message)}</span>
  `;
  container.appendChild(toast);

  toast.addEventListener('click', () => toast.remove());
  setTimeout(() => {
    toast.style.animation = 'toastIn 0.25s ease reverse both';
    setTimeout(() => toast.remove(), 250);
  }, duration);
}

// ── Init Chart.js defaults ────────────────────────────────────────────────────

if (typeof Chart !== 'undefined') {
  Chart.defaults.font.family = "'DM Sans', system-ui, sans-serif";
  Chart.defaults.color = '#94A3B8';
}

// ── Init on DOM ready ─────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  // Close dropdowns on outside click
  document.addEventListener('click', (e) => {
    document.querySelectorAll('.notif-dropdown, [data-dropdown]').forEach(d => {
      if (!d.contains(e.target) && !e.target.closest('[data-dropdown-trigger]')) {
        d.classList.add('hidden');
      }
    });
  });
});
