
import { escapeHtml } from './html_utils.js?v=1.0';
import { getSelection } from './dashboard_stream.js?v=1.2';

let ws = null;
let reconnectTimer = null;
let wsGeneration = 0;
let activeView = 'live';
let todayDate = null;
let pendingDate = null;
let currentRange = null;
let rangeList = [];
let activeTerm = '';
const MAX_VISIBLE_LINES = 2000;

const container = () => document.getElementById('console-container');
const badge = () => document.getElementById('console-connection-badge');
const filter = () => document.getElementById('console-filter');
const search = () => document.getElementById('console-search');
const searchCount = () => document.getElementById('console-search-count');
const searchPrev = () => document.getElementById('console-search-prev');
const searchNext = () => document.getElementById('console-search-next');
const autoscroll = () => document.getElementById('console-autoscroll');
const pageNav = () => document.getElementById('console-page-nav');


function connect() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;

    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const market = getSelection().market_id;
    const query = market ? `?market=${encodeURIComponent(market)}` : '';
    const url = `${protocol}//${location.host}/api/console/live${query}`;
    const generation = ++wsGeneration;

    try {
        ws = new WebSocket(url);
    } catch (e) {
        scheduleReconnect();
        return;
    }
    const socket = ws;

    socket.onopen = () => {
        if (generation !== wsGeneration) return;
        updateBadge('connected', 'Connected');
        if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
        if (pendingDate) {
            sendPageRequest(pendingDate);
        } else if (activeView !== 'live') {
            sendPageRequest(activeView);
        }
    };

    socket.onmessage = (event) => {
        if (generation !== wsGeneration) return;
        try {
            handleMessage(JSON.parse(event.data));
        } catch (e) {  }
    };

    socket.onclose = () => {
        if (generation !== wsGeneration) return;
        ws = null;
        updateBadge('disconnected', 'Disconnected');
        scheduleReconnect();
    };

    socket.onerror = () => {
        if (generation === wsGeneration) socket.close();
    };
}

function resetConnection() {
    wsGeneration++;
    if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
    }
    if (ws) {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onclose = null;
        ws.onerror = null;
        ws.close();
        ws = null;
    }
}

function handleMessage(msg) {
    if (msg.type === 'pages') {
        todayDate = msg.today || null;
        renderPageButtons(msg.days || []);
    } else if (msg.type === 'page') {
        pendingDate = null;
        if (msg.date !== activeView) return;
        renderDay(msg);
    } else if (msg.type === 'log') {
        if (activeView === 'live' || activeView === todayDate) appendLine(msg.line);
    }
}

function scheduleReconnect() {
    if (reconnectTimer) return;
    updateBadge('disconnected', 'Reconnecting…');
    reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        connect();
    }, 5000);
}

function updateBadge(cls, text) {
    const el = badge();
    if (!el) return;
    el.className = `lifecycle-badge ${cls}`;
    el.textContent = text;
}


function levelClass(line) {
    if (line.includes('[CRITICAL]')) return 'lvl-critical';
    if (line.includes('[ERROR]')) return 'lvl-error';
    if (line.includes('[WARNING]')) return 'lvl-warning';
    if (line.includes('[DEBUG]')) return 'lvl-debug';
    if (line.includes('[INFO]')) return 'lvl-info';
    return 'lvl-other';
}

function marketTone(label) {
    let total = 0;
    for (const char of label) total = (total + char.codePointAt(0)) % 4;
    return `market-tone-${total}`;
}

function lineSpan(className, text) {
    const span = document.createElement('span');
    span.className = className;
    span.textContent = text;
    return span;
}

function createLineElement(line) {
    const div = document.createElement('div');
    div.className = `console-line ${levelClass(line)}`;
    const head = line.match(/^(\d{2}:\d{2}:\d{2}) \[([A-Z]+)\] ([^:]+): ([\s\S]*)$/);
    if (!head) {
        div.textContent = line;
        return div;
    }
    const [, stamp, , source, body] = head;
    const tagged = body.match(/^(?:([^ ]+ - )?)\[([^\]]+)\] ([\s\S]*)$/);
    const knownTag = tagged && (/^(?:[A-Z0-9]+\/[A-Z0-9]+(?::[A-Z0-9]+)? \S+|system)$/).test(tagged[2]);
    const location = knownTag && tagged[1] ? tagged[1] : '';
    const tag = knownTag ? tagged[2] : '';
    const message = knownTag ? tagged[3] : body;
    div.append(
        lineSpan('console-time', stamp),
        document.createTextNode(' '),
        lineSpan('console-level', `[${head[2]}]`),
        document.createTextNode(' '),
        lineSpan('console-source', `${source}:`),
        document.createTextNode(' '),
    );
    if (location) {
        div.append(lineSpan('console-location', location));
    }
    if (tag) {
        const tone = tag === 'system' ? 'market-system' : marketTone(tag);
        div.classList.add(tone);
        div.append(lineSpan(`console-market ${tone}`, `[${tag}]`), document.createTextNode(' '));
    }
    div.append(lineSpan('console-message', message));
    return div;
}

function appendLine(line) {
    if (!passesLevelFilter(line)) return;

    const el = container();
    if (!el) return;

    const empty = el.querySelector('.empty-state');
    if (empty) empty.remove();

    const element = createLineElement(line);
    el.appendChild(element);

    while (el.children.length > MAX_VISIBLE_LINES) {
        el.firstElementChild.remove();
    }

    const term = searchTerm();
    if (term) {
        addLineRanges(element, new RegExp(escapeRegExp(term), 'gi'));
        rangeList = rangeList.filter(range => range.startContainer.parentElement?.isConnected);
        updateFindState();
    } else if (autoscroll()?.checked) {
        el.scrollTop = el.scrollHeight;
    }
}

function passesLevelFilter(line) {
    const level = filter()?.value || 'all';
    if (level === 'all') return true;
    if (level === 'ERROR') return line.includes('[ERROR]') || line.includes('[CRITICAL]');
    if (level === 'WARNING') return line.includes('[WARNING]') || line.includes('[ERROR]') || line.includes('[CRITICAL]');
    if (level === 'INFO') return !line.includes('[DEBUG]');
    return true;
}

function escapeRegExp(text) {
    return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function searchTerm() {
    return (search()?.value || '').trim();
}

function textNodesOf(line) {
    const walker = document.createTreeWalker(line, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    return nodes;
}

function lineOf(range) {
    return range.startContainer.parentElement?.closest('.console-line') || range.startContainer.parentElement;
}

function addLineRanges(line, regex) {
    for (const node of textNodesOf(line)) {
        for (const match of node.nodeValue.matchAll(regex)) {
            const range = document.createRange();
            range.setStart(node, match.index);
            range.setEnd(node, match.index + match[0].length);
            rangeList.push(range);
        }
    }
}

function visibleRanges() {
    return rangeList.filter(range => {
        const line = lineOf(range);
        return line && line.isConnected && line.style.display !== 'none';
    });
}

function paintHighlights(visible) {
    if (!CSS.highlights || typeof Highlight !== 'function') return;
    const all = new Highlight();
    visible.forEach(range => {
        if (range !== currentRange) all.add(range);
    });
    CSS.highlights.set('console-find', all);
    const current = new Highlight();
    if (currentRange) current.add(currentRange);
    CSS.highlights.set('console-find-current', current);
}

function updateFindState() {
    const visible = visibleRanges();
    if (!visible.includes(currentRange)) currentRange = visible[0] || null;

    const term = searchTerm();
    const count = searchCount();
    if (count) {
        count.textContent = !term
            ? ''
            : (visible.length ? `${visible.indexOf(currentRange) + 1} / ${visible.length}` : 'No results');
    }

    const prev = searchPrev();
    const next = searchNext();
    if (prev) prev.disabled = !visible.length;
    if (next) next.disabled = !visible.length;
    paintHighlights(visible);
}

function refreshFind() {
    const wasActive = activeTerm;
    const term = searchTerm();
    activeTerm = term;
    rangeList = [];
    currentRange = null;

    const el = container();
    if (!el || !term) {
        updateFindState();
        if (!term && wasActive && (activeView === 'live' || activeView === todayDate)
            && autoscroll()?.checked && el) {
            el.scrollTop = el.scrollHeight;
        }
        return;
    }

    const regex = new RegExp(escapeRegExp(term), 'gi');
    el.querySelectorAll('.console-line').forEach(line => {
        if (line.style.display !== 'none') addLineRanges(line, regex);
    });

    updateFindState();

    const line = currentRange ? lineOf(currentRange) : null;
    if (line) {
        const box = el.getBoundingClientRect();
        const rect = line.getBoundingClientRect();
        if (rect.top < box.top || rect.bottom > box.bottom) {
            line.scrollIntoView({ block: 'center' });
        }
    }
}

function stepMatch(delta) {
    const visible = visibleRanges();
    if (!visible.length) return;

    const index = currentRange ? visible.indexOf(currentRange) : -1;
    const next = index < 0
        ? (delta > 0 ? 0 : visible.length - 1)
        : (index + delta + visible.length) % visible.length;

    currentRange = visible[next];
    lineOf(currentRange).scrollIntoView({ block: 'center' });
    updateFindState();
}

function applyFilter() {
    const el = container();
    if (!el) return;
    el.querySelectorAll('.console-line').forEach(ln => {
        ln.style.display = passesLevelFilter(ln.textContent || '') ? '' : 'none';
    });
    refreshFind();
}


function sendPageRequest(date) {
    if (!date) return;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
        pendingDate = date;
        connect();
        return;
    }
    pendingDate = null;
    ws.send(JSON.stringify({ type: 'page', date }));
}

function renderPageButtons(days) {
    const nav = pageNav();
    if (!nav) return;

    nav.querySelectorAll('.console-page-btn:not([data-page="live"])').forEach(b => b.remove());

    days.forEach(day => {
        const btn = document.createElement('button');
        btn.className = 'toolbar-btn console-page-btn';
        btn.dataset.page = day.date;
        btn.title = day.date.replace(/_/g, '-');
        btn.textContent = day.label === 'Today' ? 'Today' : day.date.slice(5).replace('_', '-');
        btn.classList.toggle('active', day.date === activeView);
        btn.addEventListener('click', () => switchView(day.date));
        nav.appendChild(btn);
    });
}

function renderDay(msg) {
    const el = container();
    if (!el) return;
    if (msg.error) {
        el.innerHTML = `<div class="empty-state"><div class="empty-state-text">${escapeHtml(msg.error)}</div></div>`;
        rangeList = [];
        currentRange = null;
        updateFindState();
        return;
    }
    el.innerHTML = '';
    (msg.lines || []).forEach(line => el.appendChild(createLineElement(line)));
    applyFilter();
    if (!searchTerm()) el.scrollTop = el.scrollHeight;
}

function switchView(view) {
    activeView = view;

    pageNav()?.querySelectorAll('.console-page-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.page === activeView);
    });

    if (view === 'live') {
        connect();
        return;
    }

    const el = container();
    if (!el) return;
    el.innerHTML = '<div class="empty-state"><div class="spinner"></div><div class="empty-state-text">Loading…</div></div>';
    rangeList = [];
    currentRange = null;
    updateFindState();
    sendPageRequest(view);
}


export function initConsolePanel() {
    connect();

    let lastMarket = getSelection().market_id;
    const reconnectForMarket = () => {
        const market = getSelection().market_id;
        if (market === lastMarket) return;
        lastMarket = market;
        resetConnection();
        activeView = 'live';
        todayDate = null;
        pendingDate = null;
        currentRange = null;
        rangeList = [];
        activeTerm = '';
        pageNav()?.querySelectorAll('.console-page-btn').forEach(button => {
            button.classList.toggle('active', button.dataset.page === 'live');
        });
        const el = container();
        if (el) el.innerHTML = '<div class="empty-state"><div class="spinner"></div><div class="empty-state-text">Loading console…</div></div>';
        updateFindState();
        connect();
    };
    document.addEventListener('dashboard:selection', reconnectForMarket);
    document.addEventListener('dashboard:bootstrap', reconnectForMarket);

    filter()?.addEventListener('change', applyFilter);
    search()?.addEventListener('input', refreshFind);
    search()?.addEventListener('search', refreshFind);
    search()?.addEventListener('keydown', (e) => {
        if (e.isComposing) return;
        if (e.key === 'Enter') {
            e.preventDefault();
            stepMatch(e.shiftKey ? -1 : 1);
        } else if (e.key === 'Escape') {
            e.preventDefault();
            if (search()) search().value = '';
            refreshFind();
        }
    });
    searchPrev()?.addEventListener('click', () => stepMatch(-1));
    searchNext()?.addEventListener('click', () => stepMatch(1));

    document.addEventListener('keydown', (e) => {
        const tab = document.getElementById('tab-console');
        if (!tab || !tab.classList.contains('active')) return;
        if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === 'f') {
            e.preventDefault();
            search()?.focus();
            search()?.select();
            return;
        }
        if (e.key === 'F3') {
            e.preventDefault();
            stepMatch(e.shiftKey ? -1 : 1);
        }
    });

    document.getElementById('console-clear')?.addEventListener('click', () => {
        if (!window.confirm('Clear the console? Lines keep streaming in.')) return;
        const el = container();
        if (el) el.innerHTML = '';
        rangeList = [];
        currentRange = null;
        updateFindState();
    });

    updateFindState();

    const observer = new MutationObserver(() => {
        const tab = document.getElementById('tab-console');
        if (tab && tab.classList.contains('active') && activeView === 'live') {
            connect();
        }
    });
    const tab = document.getElementById('tab-console');
    if (tab) {
        observer.observe(tab, { attributes: true, attributeFilter: ['class'] });
    }
}
