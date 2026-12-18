import { escapeHtml } from './html_utils.js?v=1.0';
import { getApiBase, getMarketId } from './market_context.js?v=1.1';

const EMPTY_TEXT = 'No market data yet — waiting for the exchange.';
const RIGHT_OFFSET = 3;
const LEVELS_KEY = 'semantic-signal-levels';

let chart;
let chartElement;
let measureBox;
let measureLabel;
let measureFrom = null;
let measureTo = null;
let dragging = false;
let priceLines = [];
let levelPrices = [];
let activeTool = null;
let gridHidden = false;
let candleSeries;
let volumeSeries;
let markers;
let legend;
let tooltip;
let tradesById = new Map();
let candles = [];
let byTime = new Map();
let tradesByTime = new Map();
let signature = null;
let activeFrame = null;
let activeWindow = window.innerWidth <= 768 ? '7' : '30';
const DAY = 86400;
const FRAME_LABEL = { '1h': '1H', '4h': '4H', '1d': '1D' };
const FRAME_WINDOWS = { '1h': ['3', '7', 'all'], '4h': ['7', '30', 'all'], '1d': ['90', '180', 'all'] };
const WINDOW_LABEL = { '3': '3D', '7': '1W', '30': '1M', '90': '3M', '180': '6M' };

function token(name, fallback) {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value || fallback;
}

function withAlpha(color, alpha) {
    return /^#[0-9a-f]{6}$/i.test(color) ? `${color}${alpha}` : color;
}

function palette() {
    return {
        up: token('--accent-success', '#3fb68b'),
        down: token('--accent-danger', '#f0616d'),
        flat: token('--text-muted', '#8f97a1'),
        grid: token('--border-subtle', 'rgba(255,255,255,0.07)'),
        text: token('--text-muted', '#8f97a1'),
        crosshair: token('--text-muted', '#8f97a1'),
        label: token('--bg-dark-3', '#1b1f24'),
        font: token('--font-mono', 'monospace')
    };
}

function formatPrice(value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return '--';
    return new Intl.NumberFormat(navigator.language, { maximumFractionDigits: 2 }).format(number);
}

function formatVolume(value) {
    const number = Number(value);
    if (!Number.isFinite(number) || number <= 0) return '--';
    if (number >= 1e9) return `${(number / 1e9).toFixed(2)}B`;
    if (number >= 1e6) return `${(number / 1e6).toFixed(2)}M`;
    if (number >= 1e3) return `${(number / 1e3).toFixed(1)}K`;
    return number.toFixed(2);
}

function formatDay(seconds) {
    const options = activeFrame === '1d'
        ? { dateStyle: 'medium', timeZone: 'UTC' }
        : { dateStyle: 'medium', timeStyle: 'short' };
    return new Intl.DateTimeFormat(navigator.language, options).format(new Date(seconds * 1000));
}

function formatPct(value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return '--';
    const rounded = Number(number.toFixed(2));
    if (!rounded) return '0%';
    return `${rounded > 0 ? '+' : '-'}${Math.abs(rounded).toFixed(2)}%`;
}

function tradeLabel(trade) {
    const side = escapeHtml(String(trade.side || '').toUpperCase());
    if (trade.kind !== 'exit') return `<span class="price-legend-trade">Entry ${side} @ ${formatPrice(trade.price)}</span>`;
    const pnl = Number(trade.pnl_pct);
    const tone = pnl > 0 ? 'is-up' : pnl < 0 ? 'is-down' : '';
    return `<span class="price-legend-trade ${tone}">Exit ${side} @ ${formatPrice(trade.price)} ${formatPct(pnl)}</span>`;
}

function renderLegend(candle) {
    if (!legend) return;
    if (!candle) {
        legend.innerHTML = '';
        return;
    }
    const change = candle.o ? (candle.c / candle.o - 1) * 100 : 0;
    const tone = candle.c >= candle.o ? 'is-up' : 'is-down';
    const trades = (tradesByTime.get(candle.time) || []).map(tradeLabel).join('');
    legend.innerHTML = `<span class="price-legend-date">${escapeHtml(formatDay(candle.time))}</span>
        <span class="price-legend-item">O <b>${formatPrice(candle.o)}</b></span>
        <span class="price-legend-item">H <b>${formatPrice(candle.h)}</b></span>
        <span class="price-legend-item">L <b>${formatPrice(candle.l)}</b></span>
        <span class="price-legend-item">C <b class="${tone}">${formatPrice(candle.c)}</b></span>
        <span class="price-legend-item ${tone}">${formatPct(change)}</span>
        <span class="price-legend-item">Vol <b>${formatVolume(candle.v)}</b></span>${trades}`;
}

function resetLegend() {
    renderLegend(candles[candles.length - 1]);
}

function markerFor(trade, time, id) {
    const colors = palette();
    const long = String(trade.side).toUpperCase() === 'LONG';
    if (trade.kind !== 'exit') {
        return {
            id,
            time,
            position: long ? 'belowBar' : 'aboveBar',
            shape: long ? 'arrowUp' : 'arrowDown',
            color: long ? colors.up : colors.down
        };
    }
    const pnl = Number(trade.pnl_pct);
    return {
        id,
        time,
        position: long ? 'aboveBar' : 'belowBar',
        shape: 'circle',
        color: pnl > 0 ? colors.up : pnl < 0 ? colors.down : colors.flat,
        size: 0.6
    };
}

function formatStamp(milliseconds) {
    return new Intl.DateTimeFormat(navigator.language, { dateStyle: 'medium', timeStyle: 'short' })
        .format(new Date(milliseconds));
}

function tooltipMarkup(trade) {
    const side = escapeHtml(String(trade.side || '').toUpperCase());
    const exit = trade.kind === 'exit';
    const pnl = Number(trade.pnl_pct);
    const tone = pnl > 0 ? 'is-up' : pnl < 0 ? 'is-down' : '';
    const rows = [
        `<div class="trade-tip-head">${exit ? 'Exit' : 'Entry'} ${side}</div>`,
        `<div class="trade-tip-row"><span>Time</span><b>${escapeHtml(formatStamp(Number(trade.t)))}</b></div>`,
        `<div class="trade-tip-row"><span>Price</span><b>${formatPrice(trade.price)}</b></div>`
    ];
    if (exit) rows.push(`<div class="trade-tip-row"><span>Result</span><b class="${tone}">${formatPct(pnl)}</b></div>`);
    if (exit && trade.close_reason) rows.push(`<div class="trade-tip-row"><span>Reason</span><b>${escapeHtml(String(trade.close_reason))}</b></div>`);
    if (!exit && trade.action) rows.push(`<div class="trade-tip-row"><span>Signal</span><b>${escapeHtml(String(trade.action))}</b></div>`);
    return rows.join('');
}

function showTooltip(param) {
    if (!tooltip) return;
    const id = param.hoveredInfo && param.hoveredInfo.objectKind === 'series-marker' ? param.hoveredInfo.objectId : undefined;
    const trade = id === undefined ? null : tradesById.get(id);
    if (!trade || !param.point) {
        tooltip.hidden = true;
        return;
    }
    tooltip.innerHTML = tooltipMarkup(trade);
    tooltip.hidden = false;
    const box = tooltip.parentElement.getBoundingClientRect();
    const width = tooltip.offsetWidth;
    const height = tooltip.offsetHeight;
    const left = Math.min(Math.max(param.point.x + 14, 0), box.width - width);
    const top = param.point.y - height - 14 < 0 ? param.point.y + 14 : param.point.y - height - 14;
    tooltip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
}

function snapToCandle(seconds) {
    let best = null;
    for (const candle of candles) {
        if (candle.time > seconds) break;
        best = candle.time;
    }
    return best;
}

function levelsKey() {
    return `${LEVELS_KEY}:${document.documentElement.dataset.marketId || 'unknown'}`;
}

function loadLevels() {
    try {
        const stored = JSON.parse(localStorage.getItem(levelsKey()) || '[]');
        return Array.isArray(stored) ? stored.map(Number).filter(Number.isFinite) : [];
    } catch (error) {
        return [];
    }
}

function saveLevels() {
    try {
        localStorage.setItem(levelsKey(), JSON.stringify(levelPrices));
    } catch (error) {
        return;
    }
}

function renderLevels() {
    if (!candleSeries) return;
    priceLines.forEach((line) => candleSeries.removePriceLine(line));
    const style = (window.LightweightCharts.LineStyle || {}).Dashed ?? 2;
    priceLines = levelPrices.map((price) => candleSeries.createPriceLine({
        price,
        color: token('--accent-warning', '#e0a84a'),
        lineWidth: 1,
        lineStyle: style,
        axisLabelVisible: true
    }));
}

function addLevel(price) {
    const number = Number(price);
    if (!Number.isFinite(number)) return;
    levelPrices.push(number);
    saveLevels();
    renderLevels();
}

function clearLevels() {
    levelPrices = [];
    saveLevels();
    renderLevels();
}

function measureText() {
    if (!measureFrom || !measureTo) return '';
    const priceFrom = candleSeries.coordinateToPrice(measureFrom.y);
    const priceTo = candleSeries.coordinateToPrice(measureTo.y);
    const timeFrom = chart.timeScale().coordinateToTime(measureFrom.x);
    const timeTo = chart.timeScale().coordinateToTime(measureTo.x);
    const barsFrom = chart.timeScale().coordinateToLogical(measureFrom.x);
    const barsTo = chart.timeScale().coordinateToLogical(measureTo.x);
    const parts = [];
    if (priceFrom && Number.isFinite(priceTo)) {
        parts.push(formatPct((priceTo / priceFrom - 1) * 100));
        parts.push(`${formatPrice(priceFrom)} → ${formatPrice(priceTo)}`);
    }
    if (timeFrom !== null && timeTo !== null) parts.push(`${formatDay(timeFrom)} → ${formatDay(timeTo)}`);
    if (barsFrom !== null && barsTo !== null) parts.push(`${Math.abs(barsTo - barsFrom)} bars`);
    return parts.join(' · ');
}

function renderMeasure() {
    if (!measureBox || !measureFrom || !measureTo) return;
    const width = Math.abs(measureTo.x - measureFrom.x);
    const height = Math.abs(measureTo.y - measureFrom.y);
    measureBox.style.left = `${Math.round(Math.min(measureFrom.x, measureTo.x))}px`;
    measureBox.style.top = `${Math.round(Math.min(measureFrom.y, measureTo.y))}px`;
    measureBox.style.width = `${Math.round(width)}px`;
    measureBox.style.height = `${Math.round(height)}px`;
    measureLabel.textContent = measureText();
    measureBox.hidden = false;
    measureLabel.hidden = false;
    const maxLeft = chartElement.clientWidth - measureLabel.offsetWidth - 8;
    const maxTop = chartElement.clientHeight - measureLabel.offsetHeight - 8;
    measureLabel.style.left = `${Math.max(8, Math.min(Math.round(measureTo.x) + 8, maxLeft))}px`;
    measureLabel.style.top = `${Math.max(8, Math.min(Math.round(measureTo.y) + 8, maxTop))}px`;
}

function clearMeasure() {
    measureFrom = null;
    measureTo = null;
    dragging = false;
    if (measureBox) measureBox.hidden = true;
    if (measureLabel) measureLabel.hidden = true;
}

function pointerPosition(event) {
    const rect = chartElement.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
}

function onPointerDown(event) {
    if (activeTool !== 'measure' || event.button !== 0) return;
    dragging = true;
    measureFrom = pointerPosition(event);
    measureTo = measureFrom;
    renderMeasure();
}

function onPointerMove(event) {
    if (!dragging) return;
    measureTo = pointerPosition(event);
    renderMeasure();
}

function onPointerUp(event) {
    if (!dragging) return;
    dragging = false;
    measureTo = pointerPosition(event);
    renderMeasure();
}

function setTool(tool) {
    activeTool = activeTool === tool ? null : tool;
    const locked = activeTool !== null;
    chart.applyOptions({ handleScroll: !locked, handleScale: !locked });
    chartElement.classList.toggle('is-drawing', locked);
    if (activeTool !== 'measure') clearMeasure();
    updateToolButtons();
}

function toggleGrid() {
    gridHidden = !gridHidden;
    chart.applyOptions({ grid: { horzLines: { visible: !gridHidden } } });
    updateToolButtons();
}

function updateToolButtons() {
    document.querySelectorAll('[data-chart-tool]').forEach((button) => {
        const tool = button.dataset.chartTool;
        const pressed = tool === 'grid' ? !gridHidden : tool === activeTool;
        button.classList.toggle('is-active', pressed);
        if (button.hasAttribute('aria-pressed')) button.setAttribute('aria-pressed', String(pressed));
    });
}

function downloadPng() {
    const shot = chart.takeScreenshot(true, false);
    const output = document.createElement('canvas');
    output.width = shot.width;
    output.height = shot.height;
    const context = output.getContext('2d');
    context.fillStyle = token('--bg-dark-1', '#121519');
    context.fillRect(0, 0, output.width, output.height);
    context.drawImage(shot, 0, 0);
    output.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = 'semantic-signal-chart.png';
        link.click();
        URL.revokeObjectURL(url);
    }, 'image/png');
}

function bindTools() {
    document.querySelectorAll('[data-chart-tool]').forEach((button) => {
        button.addEventListener('click', () => {
            const tool = button.dataset.chartTool;
            if (tool === 'clear') clearLevels();
            else if (tool === 'png') downloadPng();
            else if (tool === 'grid') toggleGrid();
            else setTool(tool);
        });
    });
    chart.subscribeClick((param) => {
        if (activeTool !== 'level' || !param.point) return;
        addLevel(candleSeries.coordinateToPrice(param.point.y));
    });
    chartElement.addEventListener('pointerdown', onPointerDown);
    chartElement.addEventListener('pointermove', onPointerMove);
    chartElement.addEventListener('pointerup', onPointerUp);
    chartElement.addEventListener('pointercancel', onPointerUp);
    updateToolButtons();
}

function applyWindow() {
    if (!chart || !candles.length) return;
    const timeScale = chart.timeScale();
    const lastTime = candles[candles.length - 1].time;
    if (activeWindow === 'all' || lastTime - candles[0].time <= Number(activeWindow) * DAY) {
        timeScale.fitContent();
        return;
    }
    const from = lastTime - Number(activeWindow) * DAY;
    const first = candles.findIndex((candle) => candle.time >= from);
    timeScale.setVisibleLogicalRange({ from: first, to: candles.length - 1 + RIGHT_OFFSET });
}

function windowLabel(value, frame) {
    if (value !== 'all') return WINDOW_LABEL[value];
    return frame === '1d' ? '1Y' : 'All';
}

function renderWindowButtons() {
    const group = document.querySelector('.price-chart-range');
    if (!group || !activeFrame) return;
    const windows = FRAME_WINDOWS[activeFrame];
    if (!windows.includes(activeWindow)) activeWindow = windows[window.innerWidth <= 768 ? 0 : 1];
    group.innerHTML = windows.map((value) => {
        const active = value === activeWindow;
        return `<button type="button" class="range-btn${active ? ' is-active' : ''}" data-price-range="${value}" aria-pressed="${active}">${windowLabel(value, activeFrame)}</button>`;
    }).join('');
}

function updateFrameButtons() {
    document.querySelectorAll('.price-chart-frame [data-price-frame]').forEach((button) => {
        const active = button.dataset.priceFrame === activeFrame;
        button.classList.toggle('is-active', active);
        button.setAttribute('aria-pressed', String(active));
    });
}

function bindButtons() {
    const group = document.querySelector('.price-chart-range');
    if (group) {
        group.addEventListener('click', (event) => {
            const button = event.target.closest('[data-price-range]');
            if (!button) return;
            activeWindow = button.dataset.priceRange;
            renderWindowButtons();
            applyWindow();
        });
    }
    document.querySelectorAll('.price-chart-frame [data-price-frame]').forEach((button) => {
        button.addEventListener('click', () => {
            if (button.dataset.priceFrame === activeFrame) return;
            activeFrame = button.dataset.priceFrame;
            activeWindow = FRAME_WINDOWS[activeFrame][window.innerWidth <= 768 ? 0 : 1];
            updateFrameButtons();
            renderWindowButtons();
            updatePriceChart();
        });
    });
}

function renderMeta(payload, available) {
    const meta = document.getElementById('price-chart-meta');
    const caption = document.getElementById('price-chart-caption');
    const pair = payload.pair || '';
    const frame = FRAME_LABEL[payload.timeframe] || String(payload.timeframe || '').toUpperCase();
    if (meta) meta.textContent = available ? `${pair} · ${frame} candles · last ${payload.days} days` : (payload.reason || EMPTY_TEXT);
    if (caption) {
        caption.textContent = available
            ? 'Arrows mark entries (up for long, down for short); dots mark exits, green for profit and red for loss. Drag to scroll, wheel or pinch to zoom.'
            : "Candles with the bot's entries and exits.";
    }
}

function applyData(payload) {
    const colors = palette();
    candles = (Array.isArray(payload.candles) ? payload.candles : [])
        .map((candle) => ({
            time: Math.floor(Number(candle.t) / 1000),
            o: Number(candle.o), h: Number(candle.h), l: Number(candle.l), c: Number(candle.c), v: Number(candle.v)
        }))
        .filter((candle) => [candle.time, candle.o, candle.h, candle.l, candle.c].every(Number.isFinite))
        .sort((a, b) => a.time - b.time);
    byTime = new Map(candles.map((candle) => [candle.time, candle]));
    tradesByTime = new Map();
    tradesById = new Map();
    const points = [];
    for (const trade of (Array.isArray(payload.trades) ? payload.trades : [])) {
        const time = snapToCandle(Math.floor(Number(trade.t) / 1000));
        if (time === null || !Number.isFinite(Number(trade.price))) continue;
        const id = `trade-${tradesById.size}`;
        tradesById.set(id, trade);
        points.push(markerFor(trade, time, id));
        const bucket = tradesByTime.get(time) || [];
        bucket.push(trade);
        tradesByTime.set(time, bucket);
    }
    candleSeries.setData(candles.map((candle) => ({
        time: candle.time, open: candle.o, high: candle.h, low: candle.l, close: candle.c
    })));
    volumeSeries.setData(candles.map((candle) => ({
        time: candle.time,
        value: Number.isFinite(candle.v) ? candle.v : 0,
        color: withAlpha(candle.c >= candle.o ? colors.up : colors.down, '4d')
    })));
    markers.setMarkers(points.sort((a, b) => a.time - b.time));
    applyWindow();
    resetLegend();
}

export function initPriceChart() {
    const container = document.getElementById('price-chart');
    const library = window.LightweightCharts;
    if (!container || !library) return;
    const colors = palette();
    chartElement = container;
    legend = document.getElementById('price-chart-legend');
    tooltip = document.createElement('div');
    tooltip.className = 'trade-tip';
    tooltip.hidden = true;
    tooltip.setAttribute('role', 'tooltip');
    measureBox = document.createElement('div');
    measureBox.className = 'measure-box';
    measureBox.hidden = true;
    measureLabel = document.createElement('div');
    measureLabel.className = 'measure-label';
    measureLabel.hidden = true;
    container.append(tooltip, measureBox, measureLabel);
    chart = library.createChart(container, {
        autoSize: true,
        layout: {
            background: { type: 'solid', color: 'transparent' },
            textColor: colors.text,
            fontSize: 11,
            fontFamily: colors.font
        },
        grid: { vertLines: { visible: false }, horzLines: { color: colors.grid } },
        crosshair: {
            mode: library.CrosshairMode.Normal,
            vertLine: { color: colors.crosshair, labelBackgroundColor: colors.label },
            horzLine: { color: colors.crosshair, labelBackgroundColor: colors.label }
        },
        rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.08, bottom: 0.26 } },
        timeScale: { borderVisible: false, rightOffset: RIGHT_OFFSET, minBarSpacing: 1, lockVisibleTimeRangeOnResize: true, timeVisible: true, secondsVisible: false },
        localization: { locale: navigator.language, priceFormatter: formatPrice }
    });
    candleSeries = chart.addSeries(library.CandlestickSeries, {
        upColor: colors.up,
        downColor: colors.down,
        borderVisible: false,
        wickUpColor: colors.up,
        wickDownColor: colors.down,
        priceLineVisible: false
    });
    volumeSeries = chart.addSeries(library.HistogramSeries, {
        priceScaleId: '',
        priceFormat: { type: 'volume' },
        lastValueVisible: false,
        priceLineVisible: false
    });
    volumeSeries.priceScale().applyOptions({ scaleMargins: { top: 0.86, bottom: 0 } });
    markers = library.createSeriesMarkers(candleSeries, []);
    chart.subscribeCrosshairMove((param) => {
        const candle = param.time === undefined ? null : byTime.get(param.time);
        if (candle) renderLegend(candle);
        else resetLegend();
        showTooltip(param);
    });
    bindButtons();
    bindTools();
    levelPrices = loadLevels();
    renderLevels();
    document.addEventListener('dashboard:invalidate', (event) => {
        const channels = (event.detail && event.detail.channels) || [];
        if (channels.includes('price')) updatePriceChart();
    });
    document.addEventListener('dashboard:market-changed', () => {
        signature = null;
        activeFrame = null;
        activeWindow = window.innerWidth <= 768 ? '7' : '30';
        candles = [];
        byTime = new Map();
        tradesByTime = new Map();
        tradesById = new Map();
        clearMeasure();
        candleSeries.setData([]);
        volumeSeries.setData([]);
        markers.setMarkers([]);
        levelPrices = loadLevels();
        renderLevels();
        resetLegend();
        const meta = document.getElementById('price-chart-meta');
        if (meta) meta.textContent = 'Loading market data…';
    });
    updatePriceChart();
}

export async function updatePriceChart() {
    if (!chart) return;
    try {
        const requested = activeFrame;
        const requestedMarket = getMarketId();
        const query = requested ? `?timeframe=${encodeURIComponent(requested)}` : '';
        const response = await fetch(`${getApiBase()}/api/performance/price${query}`);
        const payload = await response.json();
        if (requestedMarket !== getMarketId() || requested !== activeFrame) return;
        if (activeFrame !== payload.timeframe && FRAME_WINDOWS[payload.timeframe]) {
            activeFrame = payload.timeframe;
            updateFrameButtons();
            renderWindowButtons();
        }
        const rows = Array.isArray(payload.candles) ? payload.candles : [];
        renderMeta(payload, Boolean(payload.available) && rows.length > 0);
        const last = rows[rows.length - 1] || {};
        const nextSignature = `${requestedMarket}|${payload.timeframe}|${rows.length}|${last.t || 0}|${(payload.trades || []).length}|${payload.available}`;
        if (nextSignature === signature) return;
        signature = nextSignature;
        applyData(payload);
    } catch (error) {
        console.error('Failed to update the price chart', error);
        const meta = document.getElementById('price-chart-meta');
        if (meta) meta.textContent = 'Market data unavailable';
    }
}
