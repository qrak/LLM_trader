import { escapeHtml } from './html_utils.js?v=1.0';
import { getApiBase, getMarketId } from './market_context.js?v=1.1';

const DAY = 86400;

let chart;
let series;
let legend;
let points = [];
let byTime = new Map();
let activeRange = 'all';
let lastSignature = null;

function token(name, fallback) {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value || fallback;
}

function withAlpha(color, alpha) {
    return /^#[0-9a-f]{6}$/i.test(color) ? `${color}${alpha}` : color;
}

function finite(value) {
    if (value === null || value === undefined || typeof value === 'boolean') return false;
    if (typeof value === 'string' && value.trim() === '') return false;
    return Number.isFinite(Number(value));
}

function formatPct(value, digits = 2) {
    if (!finite(value)) return '—';
    const rounded = Number(Number(value).toFixed(digits));
    if (!rounded) return '0%';
    return `${rounded > 0 ? '+' : '−'}${Math.abs(rounded).toFixed(digits)}%`;
}

const money = new Intl.NumberFormat(navigator.language, {
    style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2
});

const wholeMoney = new Intl.NumberFormat(navigator.language, {
    style: 'currency', currency: 'USD', maximumFractionDigits: 0
});

function formatStamp(seconds) {
    return new Intl.DateTimeFormat(navigator.language, { dateStyle: 'medium', timeStyle: 'short' })
        .format(new Date(seconds * 1000));
}

function tickLabel(seconds) {
    return new Intl.DateTimeFormat(navigator.language, { day: 'numeric', month: 'short' })
        .format(new Date(seconds * 1000));
}

function buildPoints(history) {
    const first = Number((history[0] || {}).value);
    if (!Number.isFinite(first) || first === 0) return [];
    const unique = new Map();
    for (const entry of history) {
        const value = Number(entry.value);
        const time = Math.floor(Date.parse(entry.time) / 1000);
        if (!Number.isFinite(value) || !Number.isFinite(time)) continue;
        unique.set(time, { time, value: (value / first - 1) * 100, capital: value });
    }
    return [...unique.values()].sort((a, b) => a.time - b.time);
}

function renderLegend(point) {
    if (!legend) return;
    if (!point) {
        legend.innerHTML = '';
        return;
    }
    const tone = point.value > 0 ? 'is-up' : point.value < 0 ? 'is-down' : '';
    legend.innerHTML = `<span class="price-legend-date">${escapeHtml(formatStamp(point.time))}</span>
        <span class="price-legend-item ${tone}">${escapeHtml(formatPct(point.value))}</span>
        <span class="price-legend-item">Capital <b>${escapeHtml(money.format(point.capital))}</b></span>`;
}

function resetLegend() {
    renderLegend(points[points.length - 1]);
}

function applyRange() {
    if (!chart || !points.length) return;
    const timeScale = chart.timeScale();
    const span = Number(activeRange);
    const last = points[points.length - 1].time;
    if (!span || last - points[0].time <= span * DAY) {
        timeScale.fitContent();
        return;
    }
    timeScale.setVisibleRange({ from: last - span * DAY, to: last });
}

function updateRangeButtons() {
    document.querySelectorAll('.chart-range [data-range]').forEach((button) => {
        const active = button.dataset.range === activeRange;
        button.classList.toggle('is-active', active);
        button.setAttribute('aria-pressed', String(active));
    });
}

function bindRangeButtons() {
    document.querySelectorAll('.chart-range [data-range]').forEach((button) => {
        button.addEventListener('click', () => {
            activeRange = button.dataset.range;
            updateRangeButtons();
            applyRange();
        });
    });
}

function renderSeries(history) {
    points = buildPoints(history);
    byTime = new Map(points.map((point) => [point.time, point]));
    series.setData(points.map(({ time, value }) => ({ time, value })));
    applyRange();
    resetLegend();
}

function kpiCell(label, value, tone, title) {
    return `<div class="kpi-cell" title="${escapeHtml(title)}">
        <span class="kpi-label">${escapeHtml(label)}</span>
        <span class="kpi-value ${tone}">${escapeHtml(value)}</span>
    </div>`;
}

function toneOf(value) {
    const number = Number(value) || 0;
    if (number > 0) return 'is-up';
    if (number < 0) return 'is-down';
    return '';
}

function renderStats(stats) {
    const element = document.getElementById('stats-summary');
    if (!element || !stats || !Object.keys(stats).length) return;
    const pnl = Number(stats.total_pnl_pct) || 0;
    const drawdown = Number(stats.max_drawdown_pct) || 0;
    const profitFactor = finite(stats.profit_factor) ? Number(stats.profit_factor).toFixed(2) : '—';
    element.innerHTML = [
        kpiCell('Return', formatPct(pnl), toneOf(pnl), 'Change of the paper account since the first trade, before fees and model costs.'),
        kpiCell('Capital', wholeMoney.format(Number(stats.current_capital) || 0), '', `Paper account: ${money.format(Number(stats.current_capital) || 0)}, started at ${money.format(Number(stats.initial_capital) || 0)}.`),
        kpiCell('Win rate', `${(Number(stats.win_rate) || 0).toFixed(1)}%`, '', `${stats.winning_trades || 0} won, ${stats.losing_trades || 0} lost.`),
        kpiCell('Profit factor', profitFactor, '', 'Gross profit divided by gross loss; above 1 is profitable.'),
        kpiCell('Max drawdown', formatPct(drawdown), toneOf(drawdown), 'Largest peak-to-trough fall of the account.'),
        kpiCell('Trades', String(stats.total_trades || 0), '', 'Closed trades.')
    ].join('');
}

export function initPerformanceChart() {
    document.addEventListener('dashboard:stats', (event) => renderStats(event.detail));
    document.addEventListener('dashboard:invalidate', (event) => {
        const channels = (event.detail && event.detail.channels) || [];
        if (channels.includes('history')) fetchPerformanceHistory();
    });
    document.addEventListener('dashboard:market-changed', () => {
        lastSignature = null;
        points = [];
        byTime = new Map();
        if (series) series.setData([]);
        if (legend) legend.innerHTML = '';
    });
    const container = document.getElementById('performance-chart');
    const library = window.LightweightCharts;
    if (!container || !library) return;
    const up = token('--accent-success', '#3fb68b');
    const down = token('--accent-danger', '#f0616d');
    legend = document.getElementById('performance-legend');
    chart = library.createChart(container, {
        autoSize: true,
        layout: {
            attributionLogo: false,
            background: { type: 'solid', color: 'transparent' },
            textColor: token('--text-muted', '#8f97a1'),
            fontSize: 11,
            fontFamily: token('--font-mono', 'monospace')
        },
        grid: { vertLines: { visible: false }, horzLines: { color: token('--border-subtle', 'rgba(255,255,255,0.07)') } },
        crosshair: {
            vertLine: { color: token('--text-muted', '#8f97a1'), labelBackgroundColor: token('--bg-dark-3', '#1b1f24') },
            horzLine: { color: token('--text-muted', '#8f97a1'), labelBackgroundColor: token('--bg-dark-3', '#1b1f24') }
        },
        rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.1, bottom: 0.1 } },
        timeScale: { borderVisible: false, timeVisible: false, tickMarkFormatter: tickLabel },
        localization: { locale: navigator.language, priceFormatter: (value) => formatPct(value), timeFormatter: formatStamp }
    });
    series = chart.addSeries(library.BaselineSeries, {
        baseValue: { type: 'price', price: 0 },
        topLineColor: up,
        topFillColor1: withAlpha(up, '33'),
        topFillColor2: withAlpha(up, '05'),
        bottomLineColor: down,
        bottomFillColor1: withAlpha(down, '05'),
        bottomFillColor2: withAlpha(down, '33'),
        lineWidth: 2,
        priceLineVisible: false
    });
    chart.subscribeCrosshairMove((param) => {
        const point = param.time === undefined ? null : byTime.get(param.time);
        if (point) renderLegend(point);
        else resetLegend();
    });
    bindRangeButtons();
    updateRangeButtons();
    fetchPerformanceHistory();
}

export async function fetchPerformanceHistory() {
    const requestedMarket = getMarketId();
    try {
        const historyResponse = await fetch(`${getApiBase()}/api/performance/history`);
        const historyData = await historyResponse.json();
        if (!chart || requestedMarket !== getMarketId()) return;
        const history = Array.isArray(historyData.history) ? historyData.history : [];
        const last = history[history.length - 1] || {};
        const signature = history.length ? `${requestedMarket}|${history.length}|${last.time}|${last.value}` : `${requestedMarket}|0`;
        if (signature === lastSignature) return;
        lastSignature = signature;
        renderSeries(history);
    } catch (error) {
        console.error('Failed to update performance chart', error);
    }
}
