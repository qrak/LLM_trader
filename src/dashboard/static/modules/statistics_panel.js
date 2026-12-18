import { escapeHtml } from './html_utils.js?v=1.0';
import { getApiBase, getMarketId } from './market_context.js?v=1.1';

const usd = new Intl.NumberFormat(navigator.language, {
    style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2
});
const wholeUsd = new Intl.NumberFormat(navigator.language, {
    style: 'currency', currency: 'USD', maximumFractionDigits: 0
});
const priceFormat = new Intl.NumberFormat(navigator.language, { minimumFractionDigits: 2, maximumFractionDigits: 6 });
const sizeFormat = new Intl.NumberFormat(navigator.language, { maximumFractionDigits: 6 });
const DAY = 86400;

let report = null;
let reportMarket = null;
let requestSeq = 0;
let latestCost = null;
let activeRange = 'all';
let charts = null;
let equityPoints = [];
let drawdownPoints = [];
let byTime = new Map();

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
    const number = Number(value);
    const rounded = Number(number.toFixed(2));
    if (!rounded) return usd.format(0);
    return `${rounded > 0 ? '+' : '−'}${usd.format(Math.abs(rounded))}`;
}

function formatPrice(value) {
    const number = Number(value);
    return finite(value) && number > 0 ? priceFormat.format(number) : '—';
}

function formatSize(value) {
    const number = Number(value);
    return finite(value) && number > 0 ? sizeFormat.format(number) : '—';
}

function formatTime(value) {
    const time = Date.parse(value);
    if (!Number.isFinite(time)) return '—';
    return new Intl.DateTimeFormat(navigator.language, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(time));
}

function formatAxisMoney(value) {
    return wholeUsd.format(value);
}

function tickLabel(seconds) {
    return new Intl.DateTimeFormat(navigator.language, { day: 'numeric', month: 'short' })
        .format(new Date(seconds * 1000));
}

function formatStamp(seconds) {
    return new Intl.DateTimeFormat(navigator.language, { dateStyle: 'medium', timeStyle: 'short' })
        .format(new Date(seconds * 1000));
}

function isActive() {
    const tab = document.getElementById('tab-stats');
    return !!tab && tab.classList.contains('active');
}

function setStatus(message, options = {}) {
    const status = document.getElementById('stats-status');
    const text = document.getElementById('stats-status-text');
    const spinner = status ? status.querySelector('.spinner') : null;
    const retry = document.getElementById('stats-retry');
    if (!status || !text) return;
    status.hidden = false;
    text.textContent = message;
    if (spinner) spinner.hidden = !options.spinner;
    if (retry) retry.hidden = !options.retry;
}

function renderLoading() {
    setStatus('Loading account…', { spinner: true });
    const dashboard = document.getElementById('stats-dashboard');
    if (dashboard) dashboard.hidden = true;
}

function renderError(message) {
    setStatus(`Account unavailable: ${message}`, { spinner: false, retry: true });
    const dashboard = document.getElementById('stats-dashboard');
    if (dashboard) dashboard.hidden = true;
    destroyCharts();
}

function kpiCell(label, value, valueTone, sub, title) {
    return `<div class="kpi-cell" title="${escapeHtml(title)}">
        <span class="kpi-label">${escapeHtml(label)}</span>
        <span class="kpi-value ${valueTone}">${escapeHtml(value)}</span>
        <span class="kpi-sub">${escapeHtml(sub)}</span>
    </div>`;
}

function renderKpis(account, stats) {
    const element = document.getElementById('stats-kpis');
    if (!element) return;
    const current = Number(account.current_capital) || 0;
    const initial = Number(account.initial_capital) || 0;
    const pnl = Number(account.realized_pnl_quote) || 0;
    const pnlPct = Number(account.realized_pnl_pct) || 0;
    const total = Number(stats.total_trades) || 0;
    const wins = Number(stats.winning_trades) || 0;
    const losses = Number(stats.losing_trades) || 0;
    const winRate = Number(stats.win_rate) || 0;
    const profitFactor = finite(stats.profit_factor) ? Number(stats.profit_factor).toFixed(2) : '—';
    const drawdown = Number(stats.max_drawdown_pct) || 0;
    const open = Array.isArray(account.open_positions) ? account.open_positions.length : 0;
    const allocated = Number(account.allocated_quote) || 0;
    const available = Number(account.available_quote) || 0;
    element.innerHTML = [
        kpiCell('Capital', usd.format(current), '', `initial ${usd.format(initial)}`, 'Paper capital after every closed trade across this account.'),
        kpiCell('Return', formatPct(pnlPct), tone(pnlPct), formatSignedMoney(pnl), 'Realized return since the account started.'),
        kpiCell('Win rate', total ? `${winRate.toFixed(1)}%` : '—', '', `${wins}W · ${losses}L`, 'Share of closed trades that ended positive.'),
        kpiCell('Profit factor', profitFactor, '', 'profit ÷ loss', 'Gross profit divided by gross loss across closed trades.'),
        kpiCell('Max drawdown', formatPct(drawdown), drawdown < 0 ? 'is-down' : '', 'peak to trough', 'Largest peak-to-trough fall of realized account capital.'),
        kpiCell('Open allocation', usd.format(allocated), '', `${open} open · ${usd.format(available)} free`, 'Capital reserved by open positions across this account.'),
    ].join('');
}

function rows(stats, account) {
    const pnlQuote = Number(stats.total_pnl_quote) || 0;
    const pnlPct = Number(stats.total_pnl_pct) || 0;
    const list = [
        ['Total trades', `${stats.total_trades || 0}`, '', `${stats.winning_trades || 0} won · ${stats.losing_trades || 0} lost`, 'Closed trades across every pair in this account.'],
        ['Win rate', `${(Number(stats.win_rate) || 0).toFixed(1)}%`, '', '', 'Share of closed trades that ended positive.'],
        ['Realized P&L', formatSignedMoney(pnlQuote), tone(pnlQuote), `${formatPct(pnlPct)} of initial capital`, 'Paper trades net of simulated fees; excludes open positions.'],
        ['Current capital', usd.format(Number(account.current_capital) || 0), '', `from ${usd.format(Number(account.initial_capital) || 0)}`, 'Initial capital plus realized P&L.'],
        ['Sharpe', finite(stats.sharpe_ratio) ? Number(stats.sharpe_ratio).toFixed(2) : '—', '', 'per trade', 'Return per unit of volatility, not annualised.'],
        ['Sortino', finite(stats.sortino_ratio) ? Number(stats.sortino_ratio).toFixed(2) : '—', '', 'per trade', 'Like Sharpe, counting only downside moves.'],
        ['Profit factor', finite(stats.profit_factor) ? Number(stats.profit_factor).toFixed(2) : '—', '', '', 'Gross profit divided by gross loss; above 1 is profitable.'],
        ['Max drawdown', `${(Number(stats.max_drawdown_pct) || 0).toFixed(2)}%`, tone(stats.max_drawdown_pct), '', 'Largest peak-to-trough fall of realized account capital.'],
        ['Average trade', formatPct(stats.avg_trade_pct), tone(stats.avg_trade_pct), '', 'Mean return per closed trade.'],
        ['Best trade', formatPct(stats.best_trade_pct), tone(stats.best_trade_pct), '', ''],
        ['Worst trade', formatPct(stats.worst_trade_pct), tone(stats.worst_trade_pct), '', ''],
    ];
    if (latestCost !== null && finite(latestCost)) {
        list.push(['Model spend', formatCost(latestCost), '', 'all providers', 'Every recorded model request since the shared ledger began.']);
    }
    return list;
}

function formatCost(cost) {
    const number = Number(cost) || 0;
    if (number === 0) return '$0.00';
    if (number < 0.0001) return `$${number.toFixed(8)}`;
    if (number < 0.01) return `$${number.toFixed(6)}`;
    if (number < 1) return `$${number.toFixed(4)}`;
    return `$${number.toFixed(2)}`;
}

function renderMetrics(stats, account) {
    const container = document.getElementById('stats-metrics-content');
    if (!container) return;
    const meta = document.getElementById('stats-metrics-meta');
    if (meta) meta.textContent = `Closed trades only · updated ${formatTime(stats.last_updated)}`;
    const body = rows(stats, account).map(([name, value, valueTone, sub, note]) => `
        <tr>
            <td class="stats-metric" data-label="Metric">${escapeHtml(name)}${sub ? `<span class="stats-sub">${escapeHtml(sub)}</span>` : ''}</td>
            <td class="num ${valueTone}" data-label="Value">${escapeHtml(value)}</td>
            <td class="stats-note" data-label="Note">${escapeHtml(note)}</td>
        </tr>`).join('');
    container.innerHTML = `<table class="stats-table">
        <thead><tr><th scope="col">Metric</th><th scope="col" class="num">Value</th><th scope="col">Note</th></tr></thead>
        <tbody>${body}</tbody>
    </table>`;
}

function positionCell(position) {
    if (!position) return '<span class="stats-side is-flat">Flat</span>';
    const side = String(position.side || '').toUpperCase();
    const sideClass = side === 'LONG' ? 'is-long' : side === 'SHORT' ? 'is-short' : 'is-flat';
    return `<span class="stats-side ${sideClass}">${escapeHtml(side || 'Position')}</span>
        <span class="stats-sub">${escapeHtml(formatPrice(position.entry_price))} · size ${escapeHtml(formatSize(position.size))}</span>`;
}

function renderPairs(pairs, account) {
    const body = document.getElementById('stats-pairs-body');
    if (!body) return;
    const meta = document.getElementById('stats-pairs-meta');
    const openCount = Array.isArray(account.open_positions) ? account.open_positions.length : 0;
    if (meta) meta.textContent = `${pairs.length} ${pairs.length === 1 ? 'pair' : 'pairs'} · ${openCount} open`;
    const table = body.closest('table');
    const wrap = table ? table.closest('.table-wrap') : null;
    const empty = document.getElementById('stats-pairs-empty');
    if (!pairs.length) {
        if (wrap) wrap.hidden = true;
        if (empty) empty.hidden = false;
        body.innerHTML = '';
        return;
    }
    if (wrap) wrap.hidden = false;
    if (empty) empty.hidden = true;
    const maxAbs = Math.max(1e-9, ...pairs.map((pair) => Math.abs(Number(pair.realized_pnl_quote) || 0)));
    body.innerHTML = pairs.map((pair) => {
        const pnl = Number(pair.realized_pnl_quote) || 0;
        const pnlPct = Number(pair.realized_pnl_pct) || 0;
        const trades = Number(pair.trades) || 0;
        const winRate = trades ? `${(Number(pair.win_rate) || 0).toFixed(1)}%` : '—';
        const width = Math.max(0, Math.min(100, (Math.abs(pnl) / maxAbs) * 100));
        const provider = pair.provider ? ` · ${pair.provider}` : '';
        const inactive = pair.active === false ? ' · inactive' : '';
        return `<tr>
            <td data-label="Pair"><span class="stats-cell-value"><span class="stats-pair-name">${escapeHtml(pair.pair || '—')}</span><span class="stats-sub">${escapeHtml(`${pair.timeframe || '—'}${provider}${inactive}`)}</span></span></td>
            <td class="num" data-label="Trades"><span class="stats-cell-value">${trades}</span></td>
            <td class="num" data-label="Win rate"><span class="stats-cell-value">${escapeHtml(winRate)}</span></td>
            <td class="num stats-pnl-cell" data-label="Realized P&amp;L"><span class="stats-cell-value">
                <span class="stats-pnl-value ${tone(pnl)}">${escapeHtml(formatSignedMoney(pnl))} <span class="stats-pnl-pct">${escapeHtml(formatPct(pnlPct))}</span></span>
                <progress class="stats-pnl-progress ${pnl < 0 ? 'is-loss' : 'is-gain'}" max="100" value="${width.toFixed(1)}" aria-hidden="true"></progress>
            </span></td>
            <td data-label="Position"><span class="stats-cell-value">${positionCell(pair.open_position)}</span></td>
        </tr>`;
    }).join('');
}

function renderTrades(trades) {
    const body = document.getElementById('stats-trades-body');
    if (!body) return;
    const shown = trades.slice(0, 12);
    const meta = document.getElementById('stats-trades-meta');
    if (meta) meta.textContent = shown.length ? `Latest ${shown.length} of ${trades.length}` : '';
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
        const side = String(trade.direction || '').toUpperCase();
        const sideClass = side === 'LONG' ? 'is-long' : side === 'SHORT' ? 'is-short' : 'is-flat';
        const provider = trade.provider ? ` · ${trade.provider}` : '';
        return `<tr>
            <td class="stats-trade-time" data-label="Closed"><span class="stats-cell-value">${escapeHtml(formatTime(trade.time))}</span></td>
            <td data-label="Pair"><span class="stats-cell-value"><span class="stats-pair-name">${escapeHtml(trade.pair || '—')}</span><span class="stats-sub">${escapeHtml(`${trade.timeframe || '—'}${provider}`)}</span></span></td>
            <td data-label="Side"><span class="stats-cell-value"><span class="stats-side ${sideClass}">${escapeHtml(side || '—')}</span></span></td>
            <td class="num" data-label="Entry → exit"><span class="stats-cell-value">${escapeHtml(`${formatPrice(trade.entry_price)} → ${formatPrice(trade.exit_price)}`)}</span></td>
            <td class="num" data-label="Realized P&amp;L"><span class="stats-cell-value"><span class="stats-pnl-value ${tone(pnl)}">${escapeHtml(formatSignedMoney(pnl))}</span><span class="stats-sub">${escapeHtml(formatPct(trade.pnl_pct))}</span></span></td>
        </tr>`;
    }).join('');
}

function buildSeries(equity, initial) {
    const unique = new Map();
    for (const point of equity) {
        const time = Math.floor(Date.parse(point.time) / 1000);
        const value = Number(point.value);
        if (!Number.isFinite(time) || !Number.isFinite(value)) continue;
        unique.set(time, {
            time,
            value,
            pnl_quote: Number(point.pnl_quote) || 0,
            pair: point.pair || '',
        });
    }
    const list = [...unique.values()].sort((a, b) => a.time - b.time);
    let peak = Number(initial) || (list.length ? list[0].value : 0);
    const drawdown = [];
    for (const point of list) {
        peak = Math.max(peak, point.value);
        if (peak > 0) {
            point.peak = peak;
            point.drawdown = ((point.value - peak) / peak) * 100;
            point.returnPct = initial > 0 ? ((point.value - initial) / initial) * 100 : 0;
            drawdown.push({ time: point.time, value: point.drawdown });
        }
    }
    return { list, drawdown };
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
        <span class="price-legend-item ${toneClass}">Return <b>${escapeHtml(formatPct(point.returnPct))}</b></span>
        <span class="price-legend-item">Capital <b>${escapeHtml(usd.format(point.value))}</b>${pair}</span>`;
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
        timeScale: {
            borderVisible: false,
            timeVisible: false,
            tickMarkFormatter: tickLabel,
        },
        localization: {
            locale: navigator.language,
            priceFormatter,
            timeFormatter: formatStamp,
        },
    };
}

function ensureCharts(account) {
    if (charts) return charts;
    const library = window.LightweightCharts;
    const equityContainer = document.getElementById('stats-equity-chart');
    const drawdownContainer = document.getElementById('stats-drawdown-chart');
    if (!library || !equityContainer || !drawdownContainer) return null;
    const up = token('--accent-success', '#3fb68b');
    const down = token('--accent-danger', '#f0616d');
    const initial = Number(account.initial_capital) || 0;
    const equityChart = library.createChart(equityContainer, chartOptions(formatAxisMoney));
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
        const point = param.time === undefined ? null : byTime.get(param.time);
        resetLegend(equityLegend, point || equityPoints[equityPoints.length - 1], initial, 'equity');
    });
    drawdownChart.subscribeCrosshairMove((param) => {
        if (param.time === undefined) {
            resetLegend(drawdownLegend, drawdownPoints[drawdownPoints.length - 1], initial, 'drawdown');
            return;
        }
        const point = drawdownPoints.find((item) => item.time === param.time) || null;
        resetLegend(drawdownLegend, point, initial, 'drawdown');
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
    byTime = new Map();
    equityPoints = [];
    drawdownPoints = [];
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

function renderCharts(equity, account) {
    const equityContainer = document.getElementById('stats-equity-chart');
    const drawdownContainer = document.getElementById('stats-drawdown-chart');
    const equityEmpty = document.getElementById('stats-equity-empty');
    const drawdownEmpty = document.getElementById('stats-drawdown-empty');
    const equityLegend = document.getElementById('stats-equity-legend');
    const drawdownLegend = document.getElementById('stats-drawdown-legend');
    if (!equityContainer || !drawdownContainer) return;
    const built = buildSeries(equity || [], Number(account.initial_capital) || 0);
    if (built.list.length < 2) {
        destroyCharts();
        equityContainer.hidden = true;
        drawdownContainer.hidden = true;
        if (equityEmpty) equityEmpty.hidden = false;
        if (drawdownEmpty) drawdownEmpty.hidden = false;
        if (equityLegend) equityLegend.innerHTML = '';
        if (drawdownLegend) drawdownLegend.innerHTML = '';
        return;
    }
    equityPoints = built.list;
    drawdownPoints = built.drawdown;
    byTime = new Map(equityPoints.map((point) => [point.time, point]));
    const activeCharts = ensureCharts(account);
    equityContainer.hidden = false;
    drawdownContainer.hidden = false;
    if (equityEmpty) equityEmpty.hidden = true;
    if (drawdownEmpty) drawdownEmpty.hidden = true;
    if (!activeCharts) return;
    activeCharts.equitySeries.setData(equityPoints.map(({ time, value }) => ({ time, value })));
    activeCharts.drawdownSeries.setData(drawdownPoints.map(({ time, value }) => ({ time, value })));
    applyRange();
    resetLegend(equityLegend, equityPoints[equityPoints.length - 1], activeCharts.initial, 'equity');
    resetLegend(drawdownLegend, drawdownPoints[drawdownPoints.length - 1], activeCharts.initial, 'drawdown');
}

function renderReport() {
    if (!report) return;
    const account = report.account || {};
    const stats = report.stats || {};
    const pairs = Array.isArray(report.pairs) ? report.pairs : [];
    const trades = Array.isArray(report.trades) ? report.trades : [];
    const status = document.getElementById('stats-status');
    const dashboard = document.getElementById('stats-dashboard');
    if (status) status.hidden = true;
    if (dashboard) dashboard.hidden = false;
    const meta = document.getElementById('stats-account-meta');
    if (meta) {
        const exchange = account.exchange || 'exchange';
        const marketType = account.market_type || 'market';
        const sandbox = account.sandbox ? ' · sandbox' : '';
        meta.textContent = `${exchange} · ${marketType}${sandbox} · shared capital for ${pairs.length} ${pairs.length === 1 ? 'pair' : 'pairs'}`;
    }
    const updated = document.getElementById('stats-updated');
    if (updated) updated.textContent = `Updated ${formatTime(report.generated_at || stats.last_updated)}`;
    const equityMeta = document.getElementById('stats-equity-meta');
    if (equityMeta) equityMeta.textContent = `Realized capital · initial ${usd.format(Number(account.initial_capital) || 0)}`;
    renderKpis(account, stats);
    renderMetrics(stats, account);
    renderPairs(pairs, account);
    renderTrades(trades);
    if (isActive()) renderCharts(report.equity || [], account);
}

async function fetchAccount() {
    const market = getMarketId();
    const seq = ++requestSeq;
    if (!report || reportMarket !== market) {
        report = null;
        reportMarket = null;
        destroyCharts();
        renderLoading();
    }
    try {
        const response = await fetch(`${getApiBase()}/api/performance/account`, { cache: 'no-store' });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        if (seq !== requestSeq || market !== getMarketId()) return;
        if (!data || !data.account || !Array.isArray(data.pairs)) throw new Error('unexpected payload');
        report = data;
        reportMarket = market;
        renderReport();
    } catch (error) {
        if (seq !== requestSeq || market !== getMarketId()) return;
        renderError(error instanceof Error ? error.message : 'request failed');
    }
}

export function initStatisticsPanel() {
    document.addEventListener('tab-activated', (event) => {
        if (!event.detail || event.detail.target !== 'tab-stats') return;
        if (report && reportMarket === getMarketId()) renderReport();
        else fetchAccount();
    });
    document.addEventListener('dashboard:market-changed', () => {
        requestSeq++;
        report = null;
        reportMarket = null;
        destroyCharts();
        const dashboard = document.getElementById('stats-dashboard');
        if (dashboard) dashboard.hidden = true;
        if (isActive()) fetchAccount();
        else renderLoading();
    });
    document.addEventListener('dashboard:stats', () => {
        if (isActive()) fetchAccount();
    });
    document.addEventListener('dashboard:position', () => {
        if (isActive() && report) fetchAccount();
    });
    document.addEventListener('dashboard:costs', (event) => {
        latestCost = Number(event.detail && event.detail.total_session_cost);
        if (!Number.isFinite(latestCost)) latestCost = null;
        if (report && isActive()) renderMetrics(report.stats || {}, report.account || {});
    });
    document.addEventListener('visibilitychange', () => {
        if (!document.hidden && isActive()) fetchAccount();
    });
    const retry = document.getElementById('stats-retry');
    if (retry) retry.addEventListener('click', () => fetchAccount());
    document.querySelectorAll('[data-stats-range]').forEach((button) => {
        button.addEventListener('click', () => {
            activeRange = button.dataset.statsRange || 'all';
            updateRangeButtons();
            applyRange();
        });
    });
    updateRangeButtons();
}
