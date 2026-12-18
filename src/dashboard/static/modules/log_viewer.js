
import { escapeHtml } from './html_utils.js?v=1.0';
import { getApiBase, getMarketId } from './market_context.js?v=1.1';
let cachedPrompt = null;
let cachedResponse = null;
let stale = true;
let systemPromptOpen = false;

const TAB_ID = 'tab-model';

export function initLogViewer() {
    document.addEventListener('dashboard:invalidate', (event) => {
        const channels = (event.detail && event.detail.channels) || [];
        if (!channels.includes('last_prompt') && !channels.includes('last_response')) return;
        stale = true;
        refreshIfStale();
    });
    document.addEventListener('tab-activated', (event) => {
        if (event.detail && event.detail.target === TAB_ID) refreshIfStale();
    });
    document.addEventListener('dashboard:market-changed', () => {
        cachedPrompt = null;
        cachedResponse = null;
    });
}

function isActive() {
    const tab = document.getElementById(TAB_ID);
    return Boolean(tab && tab.classList.contains('active'));
}

function refreshIfStale() {
    if (!stale || !isActive()) return;
    stale = false;
    updateLogs();
}

export async function updateLogs() {
    await updatePromptTab();
    await updateResponseTab();
}

export async function updatePromptTab() {
    const viewer = document.getElementById('prompt-viewer');
    const meta = document.getElementById('prompt-meta');
    if (!viewer) return;
    const requestedMarket = getMarketId();
    try {
        const response = await fetch(`${getApiBase()}/api/monitor/last_prompt`);
        const data = await response.json();
        if (requestedMarket !== getMarketId()) return;
        const content = data.prompt || 'No prompt available';
        const systemPrompt = data.system_prompt || '';
        const timestamp = data.timestamp ? new Intl.DateTimeFormat(navigator.language, { dateStyle: 'short', timeStyle: 'short' }).format(new Date(data.timestamp)) : 'N/A';
        const source = data.source === 'disk' ? 'from disk' : 'from memory';
        const sections = [];
        if (systemPrompt) {
            const details = renderSection(
                'System prompt',
                systemPrompt,
                systemPromptDetail(data.metadata),
                systemPromptOpen,
            );
            details.addEventListener('toggle', () => { systemPromptOpen = details.open; });
            sections.push(details);
        }
        sections.push(renderSection('Trading context', content, null, true));
        const total = systemPrompt.length + content.length;
        if (meta) meta.textContent = `${timestamp} · ${source} · ${countLabel(total)}`;
        viewer.replaceChildren(...sections);
        cachedPrompt = systemPrompt ? `${systemPrompt}\n\n${content}` : content;
    } catch (e) {
        if (requestedMarket !== getMarketId()) return;
        viewer.textContent = "Error fetching prompt: " + e.message;
    }
}

function countLabel(value) {
    return `${value.toLocaleString(navigator.language)} characters`;
}

function systemPromptDetail(metadata) {
    if (!metadata || !metadata.prompt_version) return null;
    const parts = [metadata.prompt_version, metadata.model_verbosity].filter(Boolean);
    return parts.join(' · ');
}

function renderSection(title, text, detail, open) {
    const details = document.createElement('details');
    details.className = 'model-section';
    details.open = open;
    const summary = document.createElement('summary');
    const count = countLabel(text.length);
    summary.textContent = detail ? `${title} · ${detail} · ${count}` : `${title} · ${count}`;
    const body = document.createElement('div');
    body.className = 'model-section-body';
    if (window.marked && window.DOMPurify) {
        body.innerHTML = DOMPurify.sanitize(marked.parse(escapeHtml(text), { breaks: true }));
        body.classList.add('console-content');
    } else {
        const pre = document.createElement('pre');
        pre.textContent = text;
        body.appendChild(pre);
    }
    details.append(summary, body);
    return details;
}

export async function updateResponseTab() {
    const viewer = document.getElementById('response-viewer');
    const meta = document.getElementById('response-meta');
    if (!viewer) return;
    const requestedMarket = getMarketId();
    try {
        const response = await fetch(`${getApiBase()}/api/monitor/last_response`);
        const data = await response.json();
        if (requestedMarket !== getMarketId()) return;
        const content = data.response || 'No response available';
        const timestamp = data.timestamp ? new Intl.DateTimeFormat(navigator.language, { dateStyle: 'short', timeStyle: 'short' }).format(new Date(data.timestamp)) : 'N/A';
        const source = data.source === 'disk' ? 'from disk' : 'from memory';
        if (meta) meta.textContent = `${timestamp} · ${source}`;
        if (content && window.marked) {
            let processed = content;
            processed = processed.replace(/```json[\s\S]*?```/g, '');
            processed = processed.replace(/\n*\{\s*"analysis"[\s\S]*?\n\}\s*$/g, '');
            processed = processed.replace(/⚠️\s*([^.]+\.\s*)/g, '<div class="warning-banner">$1</div>');
            processed = processed.replace(/\n{3,}/g, '\n\n');
            if (window.DOMPurify) {
                viewer.innerHTML = DOMPurify.sanitize(marked.parse(processed.trim()));
            } else {
                console.warn('DOMPurify not loaded. Rendering as safe text.');
                viewer.textContent = processed.trim();
            }
        } else {
            if (window.DOMPurify) {
                viewer.innerHTML = DOMPurify.sanitize(`<pre>${escapeHtml(content)}</pre>`);
            } else {
                viewer.textContent = content;
            }
        }
        cachedResponse = content;
    } catch (e) {
        if (requestedMarket !== getMarketId()) return;
        viewer.textContent = "Error fetching response: " + e.message;
    }
}

window.copyPromptContent = function() {
    if (!cachedPrompt) return;
    navigator.clipboard.writeText(cachedPrompt).then(() => {
        flashCopyButton('prompt');
    }).catch(err => console.error('Failed to copy:', err));
};

window.copyResponseContent = function() {
    if (!cachedResponse) return;
    navigator.clipboard.writeText(cachedResponse).then(() => {
        flashCopyButton('response');
    }).catch(err => console.error('Failed to copy:', err));
};

function flashCopyButton(type) {
    const btn = document.getElementById(`btn-copy-${type}`);
    if (btn) {
        const originalHTML = btn.innerHTML;
        const originalAria = btn.getAttribute('aria-label');

        btn.textContent = 'Copied';
        btn.setAttribute('aria-label', 'Copied successfully');
        btn.disabled = true;

        let announcer = document.getElementById('a11y-announcer');
        if (!announcer) {
            announcer = document.createElement('div');
            announcer.id = 'a11y-announcer';
            announcer.setAttribute('aria-live', 'polite');
            announcer.className = 'sr-only';
            document.body.appendChild(announcer);
        }
        announcer.textContent = '';
        setTimeout(() => {
            announcer.textContent = 'Copied to clipboard';
        }, 50);

        setTimeout(() => {
            btn.innerHTML = DOMPurify.sanitize(originalHTML);
            if (originalAria) {
                btn.setAttribute('aria-label', originalAria);
            } else {
                btn.removeAttribute('aria-label');
            }
            btn.disabled = false;
        }, 1500);
    }
}
