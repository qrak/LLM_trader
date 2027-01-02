import { escapeHtml } from './html_utils.js?v=1.0';

const usd = new Intl.NumberFormat(navigator.language, {
    style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2,
});
const wholeUsd = new Intl.NumberFormat(navigator.language, {
    style: 'currency', currency: 'USD', maximumFractionDigits: 0,
});
const priceFormat = new Intl.NumberFormat(navigator.language, { minimumFractionDigits: 2, maximumFractionDigits: 6 });
const DAY = 86400;

let activeRange = 'all';
let charts = null;
let equityPoints = [];
let drawdownPoints = [];
let equityByTime = new Map();
let drawdownByTime = new Map();
let latestView = null;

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

function tone(value) {
    const number = Number(value) || 0;
    if (number > 0) return 'is-up';
    if (number < 0) return 'is-down';
    return '';
}

function formatPct(value, digits = 2) {
    if (!finite(value)) return '—';
    const number = Number(value);
    const rounded = Number(number.toFixed(digits));
    if (!rounded) return '0%';
    return `${rounded > 0 ? '+' : '−'}${Math.abs(rounded).toFixed(digits)}%`;
}

function formatSignedMoney(value) {
    if (!finite(value)) return '—';
    const rounded = Number(Number(value).toFixed(2));
    if (!rounded) return usd.format(0);
    return `${rounded > 0 ? '+' : '−'}${usd.format(Math.abs(rounded))}`;
}

function formatPrice(value) {
    const number = Number(value);
    return finite(value) && number > 0 ? priceFormat.format(number) : '—';
}

function formatTime(value) {
    const time = Date.parse(value);
    if (!Number.isFinite(time)) return '—';
    return new Intl.DateTimeFormat(navigator.language, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(time));
}

function tickLabel(seconds) {
    return new Intl.DateTimeFormat(navigator.language, { day: 'numeric', month: 'short' })
        .format(new Date(seconds * 1000));
}

function formatStamp(seconds) {
    return new Intl.DateTimeFormat(navigator.language, { dateStyle: 'medium', timeStyle: 'short' })
        .format(new Date(seconds * 1000));
}

function formatCost(cost) {
    const number = Number(cost) || 0;
    if (number === 0) return '$0.00';
    if (number < 0.0001) return `$${number.toFixed(8)}`;
    if (number < 0.01) return `$${number.toFixed(6)}`;
    if (number < 1) return `$${number.toFixed(4)}`;
    return `$${number.toFixed(2)}`;
}

function isActive() {
    const tab = document.getElementById('tab-overview');
    return !!tab && tab.classList.contains('active');
}

function formatDuration(seconds) {
    if (!finite(seconds) || Number(seconds) < 0) return '—';
    const total = Math.floor(Number(seconds));
    const days = Math.floor(total / 86400);
    const hours = Math.floor((total % 86400) / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    if (days) return hours ? `${days}d ${hours}h` : `${days}d`;
    if (hours) return minutes ? `${hours}h ${String(minutes).padStart(2, '0')}m` : `${hours}h`;
    if (minutes) return `${minutes}m`;
    return `${total}s`;
}

function formatPlainPct(value, digits = 1) {
    return finite(value) ? `${Number(value).toFixed(digits)}%` : '—';
}

function formatRatio(value) {
    return finite(value) ? Number(value).toFixed(2) : '—';
}

function tradeAmountRow(label, usd, pct, closed) {
    if (!closed) return [label, '—', ''];
    if (finite(usd)) return [label, formatSignedMoney(usd), formatPct(pct)];
    return [label, formatPct(pct), 'return on entry'];
}

function renderMetrics(stats, costs) {
    const container = document.getElementById('stats-metrics-content');
    if (!container) return;
    const meta = document.getElementById('stats-metrics-meta');
    if (meta) meta.textContent = stats.last_updated ? `Updated ${formatTime(stats.last_updated)}` : '';
    const closed = Number(stats.total_trades) || 0;
    if (!closed) {
        container.innerHTML = '<p class="empty-state-text">No closed trades yet.</p>';
        return;
    }
    const wins = Number(stats.winning_trades) || 0;
    const losses = Number(stats.losing_trades) || 0;
    const initial = finite(stats.initial_capital) ? Number(stats.initial_capital) : null;
    const profitFactor = finite(stats.profit_factor) ? ` · PF ${formatRatio(stats.profit_factor)}` : '';
    const rows = [
        ['Start', formatTime(stats.first_entry_at), ''],
        ['End', formatTime(stats.last_exit_at), ''],
        ['Duration', formatDuration(stats.trading_span_seconds), 'first entry → last exit'],
        ['Exposure time', formatPlainPct(stats.exposure_pct, 1), 'union of trade intervals / period'],
        ['Final equity', finite(stats.current_capital) ? usd.format(Number(stats.current_capital)) : '—', initial !== null ? `initial ${usd.format(initial)}` : 'realized capital'],
        ['Equity peak', finite(stats.equity_peak) ? usd.format(Number(stats.equity_peak)) : '—', 'highest realized equity'],
        ['Return', formatPct(stats.total_pnl_pct), finite(stats.total_pnl_quote) ? formatSignedMoney(stats.total_pnl_quote) : ''],
        ['Trades', String(closed), `${wins} win · ${losses} loss${profitFactor}`],
        ['Win rate', formatPlainPct(stats.win_rate, 1), ''],
        tradeAmountRow('Best trade', stats.best_trade_usd, stats.best_trade_pct, closed),
        tradeAmountRow('Worst trade', stats.worst_trade_usd, stats.worst_trade_pct, closed),
        tradeAmountRow('Avg trade', stats.avg_trade_usd, stats.avg_trade_pct, closed),
        ['Avg duration', formatDuration(stats.avg_trade_duration_seconds), 'per closed trade'],
        ['Max drawdown', formatPct(stats.max_drawdown_pct), 'peak to trough'],
        ['Avg drawdown', formatPct(stats.avg_drawdown_pct), 'mean of negative drawdowns'],
        ['Sharpe', closed >= 2 ? formatRatio(stats.sharpe_ratio) : '—', 'per trade'],
        ['Sortino', closed >= 2 ? formatRatio(stats.sortino_ratio) : '—', 'downside only'],
    ];
    const cost = costs && finite(costs.total_session_cost) ? Number(costs.total_session_cost) : null;
    if (cost !== null) rows.push(['Model spend (session)', formatCost(cost), 'all markets · all providers']);
    container.innerHTML = `<table class="stats-table"><tbody>${rows.map(([name, value, sub]) => `
        <tr><td class="stats-metric" data-label="Metric">${escapeHtml(name)}</td>
        <td class="num" data-label="Value">${escapeHtml(value)}</td>
        <td class="stats-note" data-label="Note">${escapeHtml(sub)}</td></tr>`).join('')}</tbody></table>`;
}

function renderTrades(trades, totalClosed) {
    const body = document.getElementById('stats-trades-body');
    if (!body) return;
    const shown = (Array.isArray(trades) ? trades : []).slice(0, 10);
    const total = Number.isFinite(Number(totalClosed)) && Number(totalClosed) >= trades.length ? Number(totalClosed) : trades.length;
    const meta = document.getElementById('stats-trades-meta');
    if (meta) meta.textContent = shown.length ? `Latest ${shown.length} of ${total}` : '';
    const table = body.closest('table');
    const wrap = table ? table.closest('.table-wrap') : null;
    const empty = document.getElementById('stats-trades-empty');
    if (!shown.length) {
        if (wrap) wrap.hidden = true;
        if (empty) empty.hidden = false;
        body.innerHTML = '';
        return;
    }
    if (wrap) wrap.hidden = false;
    if (empty) empty.hidden = true;
    body.innerHTML = shown.map((trade) => {
        const pnl = Number(trade.pnl_quote) || 0;
        const pnlPct = finite(trade.pnl_pct) ? `${formatPct(trade.pnl_pct)} on this trade` : '';
        const side = String(trade.direction || '').toUpperCase();
        const sideClass = side === 'LONG' ? 'is-long' : side === 'SHORT' ? 'is-short' : 'is-flat';
        const provider = trade.provider ? ` · ${trade.provider}` : '';
        const hasSize = finite(trade.quote_amount) && Number(trade.quote_amount) > 0;
        const sizeValue = hasSize ? usd.format(Number(trade.quote_amount)) : '—';
        const capitalPct = finite(trade.capital_pct) && Number(trade.capital_pct) > 0
            ? `${Number(trade.capital_pct).toFixed(1)}% capital` : '—';
        const quantity = finite(trade.quantity) && Number(trade.quantity) > 0
            ? `${Number(trade.quantity)} ${String(trade.pair || '').split('/')[0] || ''}`.trim() : '';
        const sizeTitle = quantity ? ` title="${escapeHtml(quantity)}"` : '';
        return `<tr>
            <td class="stats-trade-time" data-label="Closed"><span class="stats-cell-value">${escapeHtml(formatTime(trade.time))}</span></td>
            <td data-label="Market"><span class="stats-cell-value"><span class="stats-pair-name">${escapeHtml(trade.pair || '—')}</span><span class="stats-sub">${escapeHtml(`${trade.timeframe || '—'}${provider}`)}</span></span></td>
            <td data-label="Side"><span class="stats-cell-value"><span class="stats-side ${sideClass}">${escapeHtml(side || '—')}</span></span></td>
            <td class="num" data-label="Size"${sizeTitle}><span class="stats-cell-value"><span>${escapeHtml(sizeValue)}</span><span class="stats-sub">${escapeHtml(capitalPct)}</span></span></td>
            <td class="num" data-label="Entry → exit"><span class="stats-cell-value">${escapeHtml(`${formatPrice(trade.entry_price)} → ${formatPrice(trade.exit_price)}`)}</span></td>
            <td class="num" data-label="Realized P&amp;L"><span class="stats-cell-value"><span class="stats-pnl-value ${tone(pnl)}">${escapeHtml(formatSignedMoney(pnl))}</span><span class="stats-sub">${escapeHtml(pnlPct)}</span></span></td>
        </tr>`;
    }).join('');
}

function chartOptions(priceFormatter) {
    const muted = token('--text-muted', '#8f97a1');
    return {
        autoSize: true,
        layout: {
            attributionLogo: false,
            background: { type: 'solid', color: 'transparent' },
            textColor: muted,
            fontSize: 11,
            fontFamily: token('--font-mono', 'monospace'),
        },
        grid: {
            vertLines: { visible: false },
            horzLines: { color: token('--border-subtle', 'rgba(255,255,255,0.07)') },
        },
        crosshair: {
            vertLine: { color: muted, labelBackgroundColor: token('--bg-dark-3', '#1b1f24') },
            horzLine: { color: muted, labelBackgroundColor: token('--bg-dark-3', '#1b1f24') },
        },
        rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.1, bottom: 0.1 } },
        timeScale: { borderVisible: false, timeVisible: false, tickMarkFormatter: tickLabel },
        localization: {
            locale: navigator.language,
            priceFormatter,
            timeFormatter: formatStamp,
        },
    };
}

function ensureCharts(initial) {
    if (charts) return charts;
    const library = window.LightweightCharts;
    const equityContainer = document.getElementById('stats-equity-chart');
    const drawdownContainer = document.getElementById('stats-drawdown-chart');
    if (!library || !equityContainer || !drawdownContainer) return null;
    const up = token('--accent-success', '#3fb68b');
    const down = token('--accent-danger', '#f0616d');
    const equityChart = library.createChart(equityContainer, chartOptions((value) => wholeUsd.format(value)));
    const equitySeries = equityChart.addSeries(library.BaselineSeries, {
        baseValue: { type: 'price', price: initial },
        topLineColor: up,
        topFillColor1: withAlpha(up, '33'),
        topFillColor2: withAlpha(up, '05'),
        bottomLineColor: down,
        bottomFillColor1: withAlpha(down, '05'),
        bottomFillColor2: withAlpha(down, '33'),
        lineWidth: 2,
        priceLineVisible: false,
    });
    const drawdownChart = library.createChart(drawdownContainer, chartOptions((value) => `${Number(value).toFixed(1)}%`));
    const drawdownSeries = drawdownChart.addSeries(library.BaselineSeries, {
        baseValue: { type: 'price', price: 0 },
        topLineColor: down,
        topFillColor1: withAlpha(down, '0a'),
        topFillColor2: withAlpha(down, '0a'),
        bottomLineColor: down,
        bottomFillColor1: withAlpha(down, '33'),
        bottomFillColor2: withAlpha(down, '05'),
        lineWidth: 2,
        priceLineVisible: false,
    });
    const equityLegend = document.getElementById('stats-equity-legend');
    const drawdownLegend = document.getElementById('stats-drawdown-legend');
    equityChart.subscribeCrosshairMove((param) => {
        const point = param.time === undefined ? null : equityByTime.get(param.time);
        resetLegend(equityLegend, point || equityPoints[equityPoints.length - 1], initial, 'equity');
    });
    drawdownChart.subscribeCrosshairMove((param) => {
        const point = param.time === undefined ? null : drawdownByTime.get(param.time);
        resetLegend(drawdownLegend, point || drawdownPoints[drawdownPoints.length - 1], initial, 'drawdown');
    });
    charts = { equityChart, equitySeries, drawdownChart, drawdownSeries, initial };
    return charts;
}

function destroyCharts() {
    if (charts) {
        charts.equityChart.remove();
        charts.drawdownChart.remove();
    }
    charts = null;
    equityPoints = [];
    drawdownPoints = [];
    equityByTime = new Map();
    drawdownByTime = new Map();
}

function resetLegend(element, point, initial, mode) {
    if (!element) return;
    if (!point) {
        element.innerHTML = '';
        return;
    }
    if (mode === 'drawdown') {
        element.innerHTML = `<span class="price-legend-date">${escapeHtml(formatStamp(point.time))}</span>
            <span class="price-legend-item ${point.value < 0 ? 'is-down' : ''}">Drawdown <b>${escapeHtml(formatPct(point.value))}</b></span>`;
        return;
    }
    const toneClass = point.value > initial ? 'is-up' : point.value < initial ? 'is-down' : '';
    const pair = point.pair ? ` · ${escapeHtml(point.pair)}` : '';
    element.innerHTML = `<span class="price-legend-date">${escapeHtml(formatStamp(point.time))}</span>
        <span class="price-legend-item ${toneClass}">Return <b>${escapeHtml(formatPct(point.return_pct))}</b></span>
        <span class="price-legend-item">Capital <b>${escapeHtml(usd.format(point.value))}</b>${pair}</span>`;
}

function buildPoints(equity, drawdown) {
    const unique = new Map();
    for (const point of equity || []) {
        const time = Math.floor(Date.parse(point.time) / 1000);
        const value = Number(point.value);
        if (!Number.isFinite(time) || !Number.isFinite(value)) continue;
        unique.set(time, {
            time,
            value,
            return_pct: finite(point.return_pct) ? Number(point.return_pct) : null,
            pair: point.pair || '',
        });
    }
    equityPoints = [...unique.values()].sort((a, b) => a.time - b.time);
    equityByTime = new Map(equityPoints.map((point) => [point.time, point]));
    const drawUnique = new Map();
    for (const point of drawdown || []) {
        const time = Math.floor(Date.parse(point.time) / 1000);
        const value = Number(point.value);
        if (!Number.isFinite(time) || !Number.isFinite(value)) continue;
        drawUnique.set(time, { time, value });
    }
    drawdownPoints = [...drawUnique.values()].sort((a, b) => a.time - b.time);
    drawdownByTime = new Map(drawdownPoints.map((point) => [point.time, point]));
}

function applyRange() {
    if (!charts || !equityPoints.length) return;
    const last = equityPoints[equityPoints.length - 1].time;
    const first = equityPoints[0].time;
    const span = Number(activeRange);
    for (const chart of [charts.equityChart, charts.drawdownChart]) {
        const scale = chart.timeScale();
        if (!span || last - first <= span * DAY) scale.fitContent();
        else scale.setVisibleRange({ from: last - span * DAY, to: last });
    }
}

function updateRangeButtons() {
    document.querySelectorAll('[data-stats-range]').forEach((button) => {
        const active = button.dataset.statsRange === activeRange;
        button.classList.toggle('is-active', active);
        button.setAttribute('aria-pressed', String(active));
    });
}

function renderCharts(report, initial) {
    const equityContainer = document.getElementById('stats-equity-chart');
    const drawdownContainer = document.getElementById('stats-drawdown-chart');
    const equityEmpty = document.getElementById('stats-equity-empty');
    const drawdownEmpty = document.getElementById('stats-drawdown-empty');
    const equityLegend = document.getElementById('stats-equity-legend');
    const drawdownLegend = document.getElementById('stats-drawdown-legend');
    if (!equityContainer || !drawdownContainer) return;
    buildPoints(report.equity || [], report.drawdown || []);
    if (equityPoints.length < 2) {
        destroyCharts();
        equityContainer.hidden = true;
        drawdownContainer.hidden = true;
        if (equityEmpty) equityEmpty.hidden = false;
        if (drawdownEmpty) drawdownEmpty.hidden = false;
        if (equityLegend) equityLegend.innerHTML = '';
        if (drawdownLegend) drawdownLegend.innerHTML = '';
        return;
    }
    const activeCharts = ensureCharts(initial);
    equityContainer.hidden = false;
    drawdownContainer.hidden = false;
    if (equityEmpty) equityEmpty.hidden = true;
    if (drawdownEmpty) drawdownEmpty.hidden = true;
    if (!activeCharts) return;
    activeCharts.equitySeries.setData(equityPoints.map(({ time, value }) => ({ time, value })));
    activeCharts.drawdownSeries.setData(drawdownPoints.map(({ time, value }) => ({ time, value })));
    applyRange();
    resetLegend(equityLegend, equityPoints[equityPoints.length - 1], initial, 'equity');
    resetLegend(drawdownLegend, drawdownPoints[drawdownPoints.length - 1], initial, 'drawdown');
}

function renderReport(view) {
    if (!view || !view.account) return;
    const report = view.account;
    const account = report.account || {};
    const stats = report.stats || {};
    const status = document.getElementById('stats-status');
    const dashboard = document.getElementById('stats-dashboard');
    if (status) status.hidden = true;
    if (dashboard) dashboard.hidden = false;
    const meta = document.getElementById('stats-account-meta');
    if (meta) {
        const exchange = account.exchange || 'exchange';
        const marketType = account.market_type || 'market';
        const sandbox = account.sandbox ? ' · sandbox' : '';
        meta.textContent = `${exchange} · ${marketType}${sandbox}`;
    }
    const updated = document.getElementById('stats-updated');
    if (updated) updated.textContent = `Updated ${formatTime(report.generated_at)}`;
    const equityMeta = document.getElementById('stats-equity-meta');
    if (equityMeta) equityMeta.textContent = `Realized capital · initial ${usd.format(Number(account.initial_capital) || 0)}`;
    renderMetrics(stats, view.costs || {});
    renderTrades(report.trades || [], stats.total_trades);
    if (isActive()) renderCharts(report, Number(account.initial_capital) || 0);
}

export function initStatisticsPanel() {
    document.addEventListener('dashboard:view', (event) => {
        const view = event.detail;
        if (!view || view.view !== 'trading') return;
        latestView = view;
        renderReport(view);
    });
    document.addEventListener('tab-activated', (event) => {
        if (event.detail && event.detail.tab === 'trading' && latestView) renderReport(latestView);
    });
    document.addEventListener('dashboard:selection', () => {
        const status = document.getElementById('stats-status');
        const dashboard = document.getElementById('stats-dashboard');
        if (status) status.hidden = true;
        if (dashboard) dashboard.hidden = false;
    });
    document.querySelectorAll('[data-stats-range]').forEach((button) => {
        button.addEventListener('click', () => {
            activeRange = button.dataset.statsRange || 'all';
            updateRangeButtons();
            applyRange();
        });
    });
    updateRangeButtons();
}
