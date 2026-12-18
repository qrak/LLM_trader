import { initPerformanceChart } from './modules/performance_chart.js?v=6.6';
import { initDecisionPanel } from './modules/decision_panel.js?v=3.6';
import { initRulesPanel } from './modules/rules_panel.js?v=1.6';
import { initLogViewer } from './modules/log_viewer.js?v=5.5';
import { initPriceChart } from './modules/price_chart.js?v=3.2';
import { initVectorPanel } from './modules/vector_panel.js?v=6.3';
import { initFullscreen } from './modules/fullscreen.js?v=5.3';
import { initWebSocket, startCountdownLoop } from './modules/websocket.js?v=5.2';
import { initPositionPanel, renderPosition, updatePositionPrice } from './modules/position_panel.js?v=4.22';
import { initLifecyclePanel, updateLifecyclePanel } from './modules/lifecycle_panel.js?v=2.0';
import { initUI } from './modules/ui.js?v=5.3';
import { initStatisticsPanel } from './modules/statistics_panel.js?v=6.1';
import { initNewsPanel } from './modules/news_panel.js?v=5.4';
import { initLessonsPanel } from './modules/lessons_panel.js?v=1.5';
import { initConsolePanel } from './modules/console_panel.js?v=1.6';
import { initMarketBar } from './modules/market_bar.js?v=1.7';

const state = {
    isConnected: false,
    lastUpdateTime: null
};

function formatCost(cost) {
    if (cost === 0 || cost === null || cost === undefined) return '$0.00';
    if (cost < 0.0001) return `$${cost.toFixed(8)}`;
    if (cost < 0.01) return `$${cost.toFixed(6)}`;
    if (cost < 1) return `$${cost.toFixed(4)}`;
    return `$${cost.toFixed(2)}`;
}

function formatExecutionPolicy(policy, prefix) {
    if (!policy) return '--';
    const type = policy[`${prefix}_type`] || 'unknown';
    const interval = policy[`${prefix}_check_interval`] || 'unknown';
    return `${type} / ${interval}`;
}

function updateRiskPolicyDisplay(exitManagement) {
    const slEl = document.getElementById('overview-sl-policy');
    const tpEl = document.getElementById('overview-tp-policy');
    if (!slEl || !tpEl) return;
    slEl.textContent = `SL: ${formatExecutionPolicy(exitManagement, 'stop_loss')}`;
    tpEl.textContent = `TP: ${formatExecutionPolicy(exitManagement, 'take_profit')}`;
}

function updateLifecycleDisplay(lifecycle) {
    const badge = document.getElementById('brain-lifecycle-badge');
    if (!badge || !lifecycle) return;
    const status = lifecycle.status || 'idle';
    const labels = {
        idle: 'Brain idle',
        updating: 'Brain updating',
        rebuilt: 'Brain rebuilt',
        error: 'Brain error'
    };
    badge.textContent = labels[status] || `Brain ${status}`;
    badge.title = lifecycle.message || '';
    badge.className = `lifecycle-badge ${status}`;
}

function renderCosts(data) {
    const el = document.getElementById('overview-cost');
    if (!el) return;
    el.textContent = `model spend ${formatCost((data && data.total_session_cost) || 0)}`;
}

function titleCase(value) {
    const text = String(value || '').toLowerCase();
    return text ? text[0].toUpperCase() + text.slice(1) : '';
}

function updateLastUpdated() {
    const el = document.getElementById('last-updated');
    if (el && state.lastUpdateTime) {
        el.textContent = `Updated ${new Intl.DateTimeFormat(navigator.language, { timeStyle: 'medium' }).format(state.lastUpdateTime)}`;
    }
}

function renderBrainStatus(data) {
    if (!data) return;
    updateRiskPolicyDisplay(data.exit_management);
    updateLifecycleDisplay(data.brain_lifecycle);

    const rulesCountEl = document.getElementById('overview-rules-count');
    if (rulesCountEl && typeof data.rule_count === 'number') {
        rulesCountEl.textContent = `${data.rule_count} active ${data.rule_count === 1 ? 'rule' : 'rules'}`;
    }

    const trendEl = document.getElementById('overview-trend');
    if (trendEl) {
        trendEl.textContent = data.trend ? titleCase(data.trend) : '—';
        trendEl.className = data.trend === 'BULLISH' ? 'is-up' : data.trend === 'BEARISH' ? 'is-down' : '';
    }

    const confEl = document.getElementById('overview-conf');
    if (confEl) {
        const hasScore = data.confidence !== null && data.confidence !== undefined && data.confidence !== '--';
        confEl.textContent = hasScore ? `confidence ${data.confidence}/100` : '—';
    }

    const actionEl = document.getElementById('overview-action');
    if (actionEl) {
        actionEl.textContent = data.action || 'Waiting';
    }

    state.lastUpdateTime = new Date();
    updateLastUpdated();
}

async function initApp() {
    console.log('Initializing Dashboard App...');

    let proceed = true;
    try {
        proceed = await initMarketBar();
    } catch (e) { console.error('initMarketBar init failed:', e); }
    if (!proceed) return;

    try {
        const btnCopyPrompt = document.getElementById('btn-copy-prompt');
        if (btnCopyPrompt && window.copyPromptContent) {
            btnCopyPrompt.addEventListener('click', window.copyPromptContent);
        }
    } catch (e) { console.error('btn-copy-prompt setup failed:', e); }

    try {
        const btnCopyResponse = document.getElementById('btn-copy-response');
        if (btnCopyResponse && window.copyResponseContent) {
            btnCopyResponse.addEventListener('click', window.copyResponseContent);
        }
    } catch (e) { console.error('btn-copy-response setup failed:', e); }

    const _safeInit = (name, fn) => { try { fn(); } catch (e) { console.error(name + ' init failed:', e); } };

    _safeInit('initPerformanceChart', initPerformanceChart);
    _safeInit('initPriceChart', initPriceChart);
    _safeInit('initDecisionPanel', initDecisionPanel);
    _safeInit('initRulesPanel', initRulesPanel);
    _safeInit('initVectorPanel', initVectorPanel);
    _safeInit('initFullscreen', initFullscreen);
    _safeInit('initPositionPanel', initPositionPanel);
    _safeInit('initLifecyclePanel', initLifecyclePanel);
    _safeInit('initStatisticsPanel', initStatisticsPanel);
    _safeInit('initNewsPanel', initNewsPanel);
    _safeInit('initLessonsPanel', initLessonsPanel);
    _safeInit('initLogViewer', initLogViewer);
    _safeInit('initConsolePanel', initConsolePanel);
    _safeInit('initUI', initUI);
    _safeInit('startCountdownLoop', startCountdownLoop);

    document.addEventListener('dashboard:status', (event) => renderBrainStatus(event.detail));
    document.addEventListener('dashboard:costs', (event) => renderCosts(event.detail));
    document.addEventListener('dashboard:position', (event) => {
        renderPosition(event.detail);
        updateLifecyclePanel();
    });
    document.addEventListener('dashboard:price', (event) => {
        updatePositionPrice(Number(event.detail && event.detail.current_price));
    });
    document.addEventListener('brain-lifecycle-update', (event) => {
        updateLifecycleDisplay(event.detail);
    });
    document.addEventListener('dashboard:market-changed', () => {
        state.lastUpdateTime = null;
        const updated = document.getElementById('last-updated');
        if (updated) updated.textContent = 'Updated --';
        updateLifecyclePanel();
    });

    _safeInit('initWebSocket', initWebSocket);

    console.log('Dashboard App Initialized');
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initApp);
} else {
    initApp();
}
