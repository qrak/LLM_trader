import { initPriceChart } from './modules/price_chart.js?v=4.4';
import { initDecisionPanel } from './modules/decision_panel.js?v=4.0';
import { initRulesPanel } from './modules/rules_panel.js?v=2.0';
import { initLogViewer } from './modules/log_viewer.js?v=6.0';
import { initVectorPanel } from './modules/vector_panel.js?v=7.3';
import { initFullscreen } from './modules/fullscreen.js?v=5.5';
import { initPositionPanel } from './modules/position_panel.js?v=5.4';
import { initLifecyclePanel, updateLifecyclePanel } from './modules/lifecycle_panel.js?v=2.4';
import { initUI } from './modules/ui.js?v=6.1';
import { initStatisticsPanel } from './modules/statistics_panel.js?v=7.3';
import { initNewsPanel } from './modules/news_panel.js?v=6.0';
import { initLessonsPanel } from './modules/lessons_panel.js?v=2.4';
import { initConsolePanel } from './modules/console_panel.js?v=2.0';
import { initPortfolioPanel } from './modules/portfolio_panel.js?v=1.4';
import { initDashboardStream, startCountdownLoop } from './modules/dashboard_stream.js?v=1.3';

const LIFECYCLE_LABELS = {
    idle: 'Brain idle',
    updating: 'Brain updating',
    rebuilt: 'Brain rebuilt',
    error: 'Brain error',
};

function updateLifecycleBadge(lifecycle) {
    const badge = document.getElementById('brain-lifecycle-badge');
    if (!badge || !lifecycle) return;
    const status = lifecycle.status || 'idle';
    badge.textContent = LIFECYCLE_LABELS[status] || `Brain ${status}`;
    badge.title = lifecycle.message || '';
    badge.className = `lifecycle-badge ${status}`;
}

function titleCase(value) {
    const text = String(value || '').toLowerCase();
    return text ? text[0].toUpperCase() + text.slice(1) : '';
}

function renderStatus(status) {
    if (!status) return;
    updateLifecycleBadge(status.brain_lifecycle);
    const rules = document.getElementById('overview-rules-count');
    if (rules && typeof status.rule_count === 'number') {
        rules.textContent = `${status.rule_count} active ${status.rule_count === 1 ? 'rule' : 'rules'}`;
    }
    const trend = document.getElementById('overview-trend');
    if (trend) {
        trend.textContent = status.trend ? titleCase(status.trend) : '—';
        trend.className = status.trend === 'BULLISH' ? 'is-up' : status.trend === 'BEARISH' ? 'is-down' : '';
    }
    const conf = document.getElementById('overview-conf');
    if (conf) {
        const hasScore = status.confidence !== null && status.confidence !== undefined && status.confidence !== '--';
        conf.textContent = hasScore ? `confidence ${status.confidence}/100` : '—';
    }
    const action = document.getElementById('overview-action');
    if (action) action.textContent = status.action && status.action !== '--' ? status.action : 'Waiting';
}

function resetStatus() {
    const action = document.getElementById('overview-action');
    if (action) action.textContent = 'Loading…';
    ['overview-conf', 'overview-trend', 'overview-rules-count'].forEach((id) => {
        const element = document.getElementById(id);
        if (element) element.textContent = '—';
    });
}

function initApp() {
    const safeInit = (name, fn) => {
        try { fn(); } catch (error) { console.error(`${name} init failed:`, error); }
    };
    safeInit('initUI', initUI);
    safeInit('initPortfolioPanel', initPortfolioPanel);
    safeInit('initPriceChart', initPriceChart);
    safeInit('initDecisionPanel', initDecisionPanel);
    safeInit('initRulesPanel', initRulesPanel);
    safeInit('initVectorPanel', initVectorPanel);
    safeInit('initFullscreen', initFullscreen);
    safeInit('initPositionPanel', initPositionPanel);
    safeInit('initLifecyclePanel', initLifecyclePanel);
    safeInit('initStatisticsPanel', initStatisticsPanel);
    safeInit('initNewsPanel', initNewsPanel);
    safeInit('initLessonsPanel', initLessonsPanel);
    safeInit('initLogViewer', initLogViewer);
    safeInit('initConsolePanel', initConsolePanel);

    document.addEventListener('dashboard:view', (event) => {
        const data = event.detail || {};
        if (data.status) renderStatus(data.status);
    });
    document.addEventListener('dashboard:market', (event) => {
        const data = event.detail || {};
        if (data.status) renderStatus(data.status);
    });
    document.addEventListener('dashboard:selection', resetStatus);
    document.addEventListener('dashboard:position-rendered', updateLifecyclePanel);

    safeInit('initDashboardStream', initDashboardStream);
    safeInit('startCountdownLoop', startCountdownLoop);
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initApp);
} else {
    initApp();
}
