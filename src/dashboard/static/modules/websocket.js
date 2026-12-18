
import { getApiBase } from './market_context.js?v=1.1';

let ws = null;
let reconnectAttempts = 0;
let hasConnectedBefore = false;
let reconnectTimer = null;
let wsGeneration = 0;
const reconnectDelay = 3000;
const maxReconnectDelay = 30000;

const HEAVY_CHANNELS = [
    'history', 'price', 'last_prompt', 'last_response', 'news', 'vectors', 'post_mortems'
];

export function initWebSocket() {
    document.addEventListener('dashboard:market-changed', () => {
        hasConnectedBefore = false;
        reconnectAttempts = 0;
        if (reconnectTimer !== null) {
            clearTimeout(reconnectTimer);
            reconnectTimer = null;
        }
        window._nextCheckUTC = null;
        const countdown = document.getElementById('next-analysis');
        if (countdown) countdown.textContent = '--:--';
        connect();
        invalidateAll();
    });
    connect();
    document.addEventListener('visibilitychange', () => {
        if (document.hidden) return;
        if (ws && ws.readyState === WebSocket.OPEN) requestSnapshot();
        else connect();
    });
}

function connect() {
    const generation = ++wsGeneration;
    if (ws) {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onclose = null;
        ws.onerror = null;
        ws.close();
        ws = null;
    }
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const socket = new WebSocket(`${protocol}//${location.host}${getApiBase()}/ws`);
    ws = socket;
    socket.onopen = () => {
        if (generation !== wsGeneration) return;
        const isReconnect = hasConnectedBefore;
        hasConnectedBefore = true;
        reconnectAttempts = 0;
        updateConnectionStatus('connected');
        if (isReconnect) invalidateAll();
        console.log('WebSocket connected');
    };
    socket.onmessage = (event) => {
        if (generation !== wsGeneration) return;
        try {
            const data = JSON.parse(event.data);
            handleUpdate(data);
        } catch (e) {
            console.error('WebSocket message parse error:', e);
        }
    };
    socket.onclose = () => {
        if (generation !== wsGeneration) return;
        updateConnectionStatus('disconnected');
        scheduleReconnect();
    };
    socket.onerror = () => {
        console.error('WebSocket error');
    };
}

function requestSnapshot() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ type: 'snapshot' }));
}

function invalidateAll() {
    dispatchInvalidation(HEAVY_CHANNELS);
}

function scheduleReconnect() {
    if (reconnectTimer !== null) return;
    reconnectAttempts++;
    const delay = Math.min(reconnectDelay * reconnectAttempts, maxReconnectDelay);
    reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        connect();
    }, delay);
}

function dispatch(name, detail) {
    document.dispatchEvent(new CustomEvent(name, { detail }));
}

function dispatchInvalidation(channels) {
    dispatch('dashboard:invalidate', { channels });
}

function handleUpdate(data) {
    switch (data.type) {
        case 'snapshot':
            applySnapshot(data.data || {});
            break;
        case 'countdown':
            updateCountdownFromWS(data);
            break;
        case 'status':
        case 'position':
        case 'costs':
        case 'stats':
        case 'decision':
        case 'rules':
            dispatch(`dashboard:${data.type}`, data.data);
            break;
        case 'price':
            dispatch('dashboard:price', data.data || {});
            break;
        case 'invalidate':
            dispatchInvalidation(Array.isArray(data.channels) ? data.channels : []);
            break;
        case 'brain_rebuild_started':
        case 'brain_rebuild_completed':
        case 'brain_rebuild_failed':
            dispatch('brain-lifecycle-update', data.data);
            break;
        default:
            console.log('Unknown WS message type:', data.type);
    }
}

function applySnapshot(data) {
    if (data.countdown) updateCountdownFromWS(data.countdown);
    ['status', 'position', 'costs', 'stats', 'decision', 'rules'].forEach((kind) => {
        if (data[kind] !== undefined) dispatch(`dashboard:${kind}`, data[kind]);
    });
}

function updateCountdownFromWS(data) {
    if (!data.next_check_utc) return;
    window._nextCheckUTC = new Date(data.next_check_utc);
}

function updateConnectionStatus(status) {
    const indicator = document.getElementById('connection-status');
    const statusDot = document.querySelector('.status-dot');
    if (!indicator) return;

    if (status === 'connected') {
        indicator.textContent = 'Connected';
        indicator.classList.remove('status-text', 'disconnected');
        indicator.classList.add('status-text', 'connected');
        indicator.style.color = '';
        if (statusDot) {
            statusDot.classList.remove('disconnected');
            statusDot.classList.add('connected');
        }
    } else {
        indicator.textContent = 'Disconnected';
        indicator.classList.remove('status-text', 'connected');
        indicator.classList.add('status-text', 'disconnected');
        indicator.style.color = '';
        if (statusDot) {
            statusDot.classList.remove('connected');
            statusDot.classList.add('disconnected');
        }
    }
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
    setInterval(updateCountdownDisplay, 1000);
}

function updateCountdownDisplay() {
    const element = document.getElementById('next-analysis');
    if (!element) return;
    if (!window._nextCheckUTC) {
        element.textContent = '--:--';
        return;
    }
    const now = new Date();
    const remaining = (window._nextCheckUTC.getTime() - now.getTime()) / 1000;
    if (remaining <= 0) {
        element.textContent = 'soon...';
    } else {
        element.textContent = formatDuration(remaining);
    }
}
