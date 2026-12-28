import { escapeHtml } from './html_utils.js?v=1.0';
import { getSelection, selectDashboard } from './dashboard_stream.js?v=1.3';

const usd = new Intl.NumberFormat(navigator.language, {
    style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2,
});
const priceFormat = new Intl.NumberFormat(navigator.language, { minimumFractionDigits: 2, maximumFractionDigits: 6 });
const sizeFormat = new Intl.NumberFormat(navigator.language, { maximumFractionDigits: 6 });

let portfolio = null;
let selection = getSelection();

function finite(value) {
    if (value === null || value === undefined || typeof value === 'boolean') return false;
    if (typeof value === 'string' && value.trim() === '') return false;
    return Number.isFinite(Number(value));
}

function signedMoney(value) {
    if (!finite(value)) return '—';
    const number = Number(value);
    const rounded = Number(number.toFixed(2));
    if (!rounded) return usd.format(0);
    return `${rounded > 0 ? '+' : '−'}${usd.format(Math.abs(rounded))}`;
}

function money(value) {
    return finite(value) ? usd.format(Number(value)) : '—';
}

function signedPct(value, digits = 2) {
    if (!finite(value)) return '—';
    const number = Number(value);
    const rounded = Number(number.toFixed(digits));
    if (!rounded) return `${(0).toFixed(digits)}%`;
    return `${rounded > 0 ? '+' : '−'}${Math.abs(rounded).toFixed(digits)}%`;
}

function tone(value) {
    if (!finite(value)) return '';
    const number = Number(value);
    if (number > 0) return 'is-up';
    if (number < 0) return 'is-down';
    return '';
}

function formatPrice(value) {
    return finite(value) && Number(value) > 0 ? priceFormat.format(Number(value)) : '—';
}

function formatSize(value) {
    return finite(value) && Number(value) > 0 ? sizeFormat.format(Number(value)) : '—';
}

function kpi(label, value, sub, toneClass, title) {
    return `<div class="kpi-cell" title="${escapeHtml(title)}">
        <span class="kpi-label">${escapeHtml(label)}</span>
        <span class="kpi-value ${toneClass}">${escapeHtml(value)}</span>
        <span class="kpi-sub">${escapeHtml(sub)}</span>
    </div>`;
}

function renderKpis(totals, portfolioData) {
    const container = document.getElementById('portfolio-kpis');
    if (!container || !totals) return;
    const closed = Number(totals.closed_trades) || 0;
    const open = Number(portfolioData.open_count) || 0;
    const unpriced = Number(portfolioData.unpriced_count) || 0;
    const stale = Boolean(portfolioData.stale);
    const exposure = finite(totals.unrealized_pnl_pct)
        ? `${signedPct(totals.unrealized_pnl_pct)} on ${money(totals.allocated_quote)} allocated`
        : (open ? 'allocation unavailable' : 'no open positions');
    const unrealizedSub = [
        exposure,
        `${open} open`,
        unpriced ? `excludes ${unpriced} unpriced` : '',
        stale ? 'stale prices' : '',
    ].filter(Boolean).join(' · ');
    const unrealizedValue = open ? signedMoney(totals.unrealized_pnl_quote) : '—';
    const equitySub = finite(totals.equity_quote)
        ? `${signedPct(totals.total_return_pct)} since account start · realized ${money(totals.current_capital)}`
        : (unpriced ? `price unavailable for ${unpriced}` : 'no data');
    const win = closed >= 5 && finite(totals.win_rate)
        ? `${Number(totals.win_rate).toFixed(1)}%`
        : '—';
    const winSub = closed >= 5
        ? `${closed} closed${finite(totals.profit_factor) ? ` · PF ${Number(totals.profit_factor).toFixed(2)}` : ''}`
        : `${closed} closed${closed ? ' · needs 5+' : ''}`;
    const drawdown = closed && finite(totals.max_drawdown_pct)
        ? `${Number(totals.max_drawdown_pct).toFixed(2)}%`
        : '—';
    container.innerHTML = [
        kpi('Unrealized P&L', unrealizedValue, unrealizedSub, tone(totals.unrealized_pnl_quote),
            'Open positions marked to the latest server price, net of estimated exit fees.'),
        kpi('Equity', money(totals.equity_quote), equitySub, '',
            'Realized capital plus unrealized P&L of open positions.'),
        kpi('Realized P&L', closed ? signedMoney(totals.realized_pnl_quote) : '—',
            closed ? `${signedPct(totals.realized_pnl_pct)} of starting capital · ${closed} closed` : 'no closed trades',
            tone(totals.realized_pnl_quote), 'Closed trades only, after simulated fees. Percent is share of starting account capital.'),
        kpi('Open allocation', money(totals.allocated_quote), `${open} open · ${money(totals.available_quote)} free`,
            '', 'Entry notional reserved by open positions. Free capital uses realized capital.'),
        kpi('Win rate', win, winSub, '', 'Share of closed trades that ended positive.'),
        kpi('Max drawdown', drawdown, closed ? 'peak to trough' : 'no closed trades',
            drawdown !== '—' && Number(totals.max_drawdown_pct) < 0 ? 'is-down' : '',
            'Largest peak-to-trough fall of realized account capital.'),
    ].join('');
}

function sideCell(row) {
    if (!row.open) return '<span class="stats-side is-flat">Flat</span>';
    const side = String(row.side || '').toUpperCase();
    const sideClass = side === 'LONG' ? 'is-long' : side === 'SHORT' ? 'is-short' : 'is-flat';
    const parts = [formatSize(row.size), money(row.allocated_quote)].filter((part) => part !== '—');
    return `<span class="stats-side ${sideClass}">${escapeHtml(side || 'Position')}</span>
        <span class="stats-sub">${escapeHtml(parts.join(' · ') || '—')}</span>`;
}

function unrealizedCell(row) {
    if (!row.open) return '<span class="market-empty">—</span>';
    if (!row.priced) return '<span class="market-empty" title="No live price">—</span><span class="stats-sub">price unavailable</span>';
    return `<span class="stats-pnl-value ${tone(row.unrealized_pnl_quote)}">${escapeHtml(signedMoney(row.unrealized_pnl_quote))}
        <span class="stats-pnl-pct">${escapeHtml(signedPct(row.unrealized_pnl_pct))}</span></span>`;
}

function realizedCell(row) {
    const trades = Number(row.trades) || 0;
    if (!trades) return '<span class="market-empty">—</span>';
    const win = trades >= 5 && finite(row.win_rate) ? ` · ${Number(row.win_rate).toFixed(0)}% win rate` : '';
    const pct = finite(row.realized_pnl_pct)
        ? `<span class="stats-pnl-pct">${escapeHtml(signedPct(row.realized_pnl_pct))}</span>` : '';
    return `<span class="stats-pnl-value ${tone(row.realized_pnl_quote)}">${escapeHtml(signedMoney(row.realized_pnl_quote))}${pct}</span>
        <span class="stats-sub">${escapeHtml(`${trades} closed${win}`)}</span>`;
}

function marketProfile(row) {
    return row && row.strategy_profile ? String(row.strategy_profile) : 'default';
}

function marketLabel(row) {
    const base = row && row.label ? String(row.label) : `${row && row.pair || '—'} ${row && row.timeframe || ''}`.trim();
    const profile = marketProfile(row);
    if (profile === 'default' || base.endsWith(`[${profile}]`)) return base;
    return `${base} [${profile}]`;
}

function marketRow(row) {
    const selected = row.market_id === selection.market_id;
    const inactive = row.active === false;
    const disabled = inactive ? ' disabled aria-disabled="true"' : '';
    const stale = row.stale && finite(row.live_price) ? '<span class="stats-sub is-stale">stale</span>' : '';
    const profile = marketProfile(row);
    const profileNote = profile === 'default' ? '' : ` · ${profile}`;
    return `<tr class="market-row${selected ? ' is-selected' : ''}" data-market-id="${escapeHtml(row.market_id)}" data-inactive="${inactive}">
        <td data-label="Market"><span class="stats-cell-value">
            <button type="button" class="market-select-btn" data-market-id="${escapeHtml(row.market_id)}" aria-pressed="${selected}"${disabled}>${escapeHtml(row.pair || '—')}</button>
            <span class="stats-sub">${escapeHtml(`${row.timeframe || '—'} · ${row.exchange || '—'}${profileNote}${row.active === false ? ' · inactive' : ''}`)}</span>
        </span></td>
        <td data-label="Position"><span class="stats-cell-value">${sideCell(row)}</span></td>
        <td class="num" data-label="Entry"><span class="stats-cell-value">${escapeHtml(formatPrice(row.entry_price))}</span></td>
        <td class="num" data-label="Live"><span class="stats-cell-value">${escapeHtml(formatPrice(row.live_price))}${stale}</span></td>
        <td class="num stats-pnl-cell" data-label="Unrealized P&amp;L"><span class="stats-cell-value">${unrealizedCell(row)}</span></td>
        <td class="num stats-pnl-cell" data-label="Realized P&amp;L"><span class="stats-cell-value">${realizedCell(row)}</span></td>
    </tr>`;
}

function renderPicker(rows) {
    const picker = document.getElementById('market-picker');
    if (!picker) return;
    const activeRows = rows.filter((row) => row.active !== false);
    const signature = activeRows.map((row) => `${row.market_id}:${row.pair}:${row.timeframe}:${marketProfile(row)}`).join('|');
    if (picker.dataset.signature !== signature) {
        picker.innerHTML = activeRows.map((row) => `<option value="${escapeHtml(row.market_id)}">${escapeHtml(marketLabel(row))}</option>`).join('');
        picker.dataset.signature = signature;
    }
    picker.value = selection.market_id;
}

function renderSelectedHeader(rows) {
    const name = document.getElementById('selected-market-name');
    const meta = document.getElementById('selected-market-meta');
    const row = rows.find((item) => item.market_id === selection.market_id)
        || rows.find((item) => item.active !== false)
        || rows[0];
    if (name) name.textContent = row ? marketLabel(row) : 'Market';
    if (meta && row) meta.textContent = `${row.exchange || '—'} · ${row.provider || '—'}`;
}

function renderPortfolio() {
    if (!portfolio) return;
    const totals = portfolio.totals || {};
    const rows = Array.isArray(portfolio.markets) ? portfolio.markets : [];
    const active = document.activeElement;
    const focusedMarket = active && active.classList && active.classList.contains('market-select-btn')
        ? active.dataset.marketId : null;
    const picker = document.getElementById('market-picker');
    const pickerFocused = active === picker;
    renderKpis(totals, portfolio);
    const body = document.getElementById('markets-body');
    const meta = document.getElementById('markets-meta');
    const empty = document.getElementById('markets-empty');
    if (meta) {
        meta.textContent = `${rows.length} ${rows.length === 1 ? 'market' : 'markets'} · ${Number(portfolio.open_count) || 0} open`;
    }
    if (body) body.innerHTML = rows.map(marketRow).join('');
    if (empty) empty.hidden = rows.length > 0;
    renderPicker(rows);
    renderSelectedHeader(rows);
    body && body.querySelectorAll('.market-row').forEach((row) => {
        if (row.dataset.inactive === 'true') return;
        row.addEventListener('click', (event) => {
            if (event.target.closest('button')) return;
            choose(row.dataset.marketId);
        });
    });
    body && body.querySelectorAll('.market-select-btn').forEach((button) => {
        if (button.disabled) return;
        button.addEventListener('click', () => choose(button.dataset.marketId));
    });
    if (focusedMarket) {
        const restored = body && body.querySelector(`.market-select-btn[data-market-id="${focusedMarket}"]`);
        if (restored) restored.focus();
    }
    if (pickerFocused && picker) picker.focus();
}

function choose(marketId) {
    if (!marketId || marketId === selection.market_id) return;
    const row = portfolio && Array.isArray(portfolio.markets)
        ? portfolio.markets.find((item) => item.market_id === marketId)
        : null;
    if (!row || row.active === false) return;
    selectDashboard({ market_id: marketId }, { push: true });
}

export function initPortfolioPanel() {
    document.addEventListener('dashboard:bootstrap', (event) => {
        selection = getSelection();
        const markets = Array.isArray(event.detail.markets) ? event.detail.markets : [];
        if (markets.length && !portfolio) renderSelectedHeader(markets);
    });
    document.addEventListener('dashboard:portfolio', (event) => {
        portfolio = event.detail;
        renderPortfolio();
    });
    document.addEventListener('dashboard:selection', (event) => {
        selection = { ...selection, ...(event.detail || {}) };
        renderPortfolio();
    });
    const picker = document.getElementById('market-picker');
    if (picker) {
        picker.addEventListener('change', () => {
            if (picker.value) selectDashboard({ market_id: picker.value }, { push: true });
        });
    }
}
