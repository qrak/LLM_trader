import { activateTab, tabForTarget } from './ui.js?v=6.1';

const TABS = ['trading', 'brain', 'model', 'console'];
const FRAMES = ['1h', '4h', '1d'];
const state = {
    tab: 'trading',
    market_id: '',
    frame: '',
    markets: [],
    portfolio: null,
    market: null,
    view: null,
    serverOffsetMs: 0,
    connected: false,
};

let ws = null;
let reconnectTimer = null;
let reconnectAttempts = 0;
let requestId = 0;
let connectedOnce = false;
const pendingQueries = new Map();

function pageUrl(params) {
    const query = params.toString();
    return `${window.location.pathname}${query ? `?${query}` : ''}${window.location.hash}`;
}

function readUrl() {
    const params = new URLSearchParams(window.location.search);
    const tab = params.get('tab');
    const market = params.get('market') || '';
    const frame = params.get('frame') || '';
    return {
        tab: TABS.includes(tab) ? tab : 'trading',
        market_id: market,
        frame: FRAMES.includes(frame) ? frame : '',
    };
}

function writeUrl({ push = false } = {}) {
    const params = new URLSearchParams(window.location.search);
    params.set('tab', state.tab);
    if (state.market_id) params.set('market', state.market_id);
    else params.delete('market');
    if (state.frame) params.set('frame', state.frame);
    else params.delete('frame');
    const method = push ? 'pushState' : 'replaceState';
    history[method]({ tab: state.tab, market: state.market_id, frame: state.frame }, '', pageUrl(params));
}

function setSelection(next, { push = false } = {}) {
    state.tab = TABS.includes(next.tab) ? next.tab : state.tab;
    if (typeof next.market_id === 'string' && next.market_id) state.market_id = next.market_id;
    if (FRAMES.includes(next.frame)) state.frame = next.frame;
    writeUrl({ push });
    syncNavLinks();
    if (state.market_id) document.documentElement.dataset.marketId = state.market_id;
}

function syncNavLinks() {
    document.querySelectorAll('.sidebar-nav .tab-btn[data-target]').forEach((link) => {
        const tab = tabForTarget(link.dataset.target);
        if (!tab) return;
        const params = new URLSearchParams(window.location.search);
        params.set('tab', tab);
        if (state.market_id) params.set('market', state.market_id);
        else params.delete('market');
        if (state.frame) params.set('frame', state.frame);
        else params.delete('frame');
        link.setAttribute('href', `?${params.toString()}`);
    });
}

function socketUrl() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const params = new URLSearchParams({ tab: state.tab });
    if (state.market_id) params.set('market', state.market_id);
    if (state.frame) params.set('frame', state.frame);
    return `${protocol}//${location.host}/ws?${params.toString()}`;
}

function send(payload) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return false;
    ws.send(JSON.stringify(payload));
    return true;
}

function connect() {
    if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
    }
    if (ws) {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onclose = null;
        ws.onerror = null;
        try { ws.close(); } catch { ws = null; }
        ws = null;
    }
    const socket = new WebSocket(socketUrl());
    ws = socket;
    socket.onopen = () => {
        if (ws !== socket) return;
        state.connected = true;
        reconnectAttempts = 0;
        updateConnection(true);
        if (connectedOnce) dispatch('dashboard:reconnected');
        connectedOnce = true;
    };
    socket.onmessage = (event) => {
        if (ws !== socket) return;
        try {
            handleMessage(JSON.parse(event.data));
        } catch (error) {
            console.error('Dashboard message failed', error);
        }
    };
    socket.onclose = () => {
        if (ws !== socket) return;
        state.connected = false;
        updateConnection(false);
        scheduleReconnect();
    };
    socket.onerror = () => console.error('Dashboard WebSocket error');
}

function scheduleReconnect() {
    if (reconnectTimer !== null) return;
    reconnectAttempts += 1;
    const delay = Math.min(1000 * reconnectAttempts, 30000);
    reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        connect();
    }, delay);
}

function handleMessage(message) {
    if (!message || typeof message.type !== 'string') return;
    const data = message.data;
    switch (message.type) {
        case 'bootstrap':
            applyBootstrap(data || {});
            break;
        case 'portfolio':
            state.portfolio = data || null;
            if (data && data.server_now) setServerNow(data.server_now);
            updateLastUpdated(data && data.generated_at);
            dispatch('dashboard:portfolio', state.portfolio);
            break;
        case 'market':
            state.market = data || null;
            dispatch('dashboard:market', state.market);
            break;
        case 'view':
            state.view = data || null;
            if (data && data.view === 'trading' && FRAMES.includes(data.frame)) state.frame = data.frame;
            dispatch('dashboard:view', state.view);
            break;
        case 'selection':
            applyServerSelection(data || {});
            break;
        case 'query_result':
            resolveQuery(data || {});
            break;
        case 'unavailable':
            showUnavailable(data || {});
            break;
        default:
            console.warn('Unknown dashboard message', message.type);
    }
}

function applyBootstrap(data) {
    if (Array.isArray(data.markets)) state.markets = data.markets;
    if (data.server_now) setServerNow(data.server_now);
    const next = {
        tab: TABS.includes(data.tab) ? data.tab : state.tab,
        market_id: data.market_id || state.market_id,
        frame: FRAMES.includes(data.frame) ? data.frame : state.frame,
    };
    setSelection(next);
    activateTab(state.tab, { emit: false });
    dispatch('dashboard:bootstrap', data);
    clearBanner();
}

function applyServerSelection(data) {
    const next = {
        tab: TABS.includes(data.tab) ? data.tab : state.tab,
        market_id: data.market_id || state.market_id,
        frame: FRAMES.includes(data.frame) ? data.frame : state.frame,
    };
    setSelection(next);
    dispatch('dashboard:selection', { ...next });
}

function setServerNow(value) {
    const parsed = Date.parse(value);
    if (Number.isFinite(parsed)) state.serverOffsetMs = parsed - Date.now();
}

function updateConnection(connected) {
    const indicator = document.getElementById('connection-status');
    const dot = document.querySelector('.status-dot');
    if (indicator) {
        indicator.textContent = connected ? 'Connected' : 'Offline';
        indicator.classList.toggle('connected', connected);
        indicator.classList.toggle('disconnected', !connected);
    }
    if (dot) {
        dot.classList.toggle('connected', connected);
        dot.classList.toggle('disconnected', !connected);
    }
    dispatch('dashboard:connection', { connected });
}

function updateLastUpdated(value) {
    const element = document.getElementById('last-updated');
    if (!element) return;
    const parsed = Date.parse(value);
    if (!Number.isFinite(parsed)) return;
    element.textContent = `Updated ${new Intl.DateTimeFormat(navigator.language, { timeStyle: 'medium' }).format(new Date(parsed))}`;
}

function showUnavailable(data) {
    const banner = document.getElementById('stream-banner');
    if (!banner) return;
    banner.hidden = false;
    banner.textContent = `Data unavailable (${data.section || 'stream'}): ${data.message || 'unknown error'}`;
    dispatch('dashboard:unavailable', data);
}

function clearBanner() {
    const banner = document.getElementById('stream-banner');
    if (banner) {
        banner.hidden = true;
        banner.textContent = '';
    }
}

function dispatch(name, detail) {
    document.dispatchEvent(new CustomEvent(name, { detail }));
}

function resolveQuery(data) {
    const id = data.request_id;
    const pending = pendingQueries.get(id);
    if (!pending) return;
    pendingQueries.delete(id);
    clearTimeout(pending.timer);
    if (data.error) pending.reject(new Error(data.error));
    else pending.resolve(data.data);
}

export function requestQuery(panel, params = {}) {
    return new Promise((resolve, reject) => {
        if (!state.connected) {
            reject(new Error('stream offline'));
            return;
        }
        const id = ++requestId;
        const timer = setTimeout(() => {
            pendingQueries.delete(id);
            reject(new Error('query timed out'));
        }, 15000);
        pendingQueries.set(id, { resolve, reject, timer });
        if (!send({ type: 'query', request_id: id, panel, params })) {
            clearTimeout(timer);
            pendingQueries.delete(id);
            reject(new Error('stream offline'));
        }
    });
}

export function selectDashboard(next, options = {}) {
    const previousTab = state.tab;
    const selection = {
        tab: next.tab && TABS.includes(next.tab) ? next.tab : state.tab,
        market_id: next.market_id || state.market_id,
        frame: next.frame && FRAMES.includes(next.frame) ? next.frame : state.frame,
    };
    setSelection(selection, { push: options.push !== false });
    if (next.tab && selection.tab !== previousTab) activateTab(selection.tab, { emit: false });
    dispatch('dashboard:selection', { ...selection });
    if (!send({ type: 'select', tab: selection.tab, market: selection.market_id, frame: selection.frame })) {
        connect();
    }
}

export function getSelection() {
    return { tab: state.tab, market_id: state.market_id, frame: state.frame };
}

export function getPortfolio() {
    return state.portfolio;
}

export function getPortfolioRow(marketId = state.market_id) {
    const rows = state.portfolio && Array.isArray(state.portfolio.markets) ? state.portfolio.markets : [];
    return rows.find((row) => row.market_id === marketId) || null;
}

export function formatDuration(seconds) {
    if (seconds < 0) seconds = 0;
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    const secs = Math.floor(seconds % 60);
    if (hours > 0) return `${hours}h ${minutes}m`;
    if (minutes > 0) return `${minutes}m ${secs}s`;
    return `${secs}s`;
}

export function startCountdownLoop() {
    setInterval(updateCountdown, 1000);
    updateCountdown();
}

function updateCountdown() {
    const element = document.getElementById('next-analysis');
    if (!element) return;
    const row = getPortfolioRow();
    if (!state.connected || !row || !row.next_check_utc) {
        element.textContent = '--:--';
        return;
    }
    const target = Date.parse(row.next_check_utc);
    if (!Number.isFinite(target)) {
        element.textContent = '--:--';
        return;
    }
    const remaining = (target - (Date.now() + state.serverOffsetMs)) / 1000;
    element.textContent = remaining <= 0 ? 'soon' : formatDuration(remaining);
}

function bindEvents() {
    document.addEventListener('tab-activated', (event) => {
        const detail = event.detail || {};
        const tab = detail.tab || tabForTarget(detail.target);
        if (!tab || tab === state.tab) return;
        selectDashboard({ tab });
    });
    window.addEventListener('popstate', () => {
        const next = readUrl();
        setSelection(next);
        activateTab(next.tab, { emit: false });
        dispatch('dashboard:selection', { ...next });
        if (!send({ type: 'select', tab: next.tab, market: state.market_id, frame: state.frame })) connect();
    });
    document.addEventListener('visibilitychange', () => {
        if (!document.hidden && !state.connected) connect();
    });
}

export function initDashboardStream() {
    const initial = readUrl();
    state.tab = initial.tab;
    state.market_id = initial.market_id;
    state.frame = initial.frame;
    activateTab(state.tab, { emit: false });
    syncNavLinks();
    bindEvents();
    connect();
}
