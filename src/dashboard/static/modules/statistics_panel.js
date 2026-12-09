import { escapeHtml } from './html_utils.js?v=1.0';

const usd = new Intl.NumberFormat(navigator.language, {
    style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2
});

function signedPct(value) {
    const number = Number(value) || 0;
    return `${number > 0 ? '+' : ''}${number.toFixed(2)}%`;
}

function tone(value) {
    const number = Number(value) || 0;
    if (number > 0) return 'is-up';
    if (number < 0) return 'is-down';
    return '';
}

function formatCost(cost) {
    const number = Number(cost) || 0;
    if (number < 0.01) return `$${number.toFixed(4)}`;
    return `$${number.toFixed(2)}`;
}

const TAB_ID = 'tab-stats';
let latestStats = null;
let latestCost = null;

export function initStatisticsPanel() {
    document.addEventListener('dashboard:stats', (event) => {
        latestStats = event.detail;
        renderIfActive();
    });
    document.addEventListener('dashboard:costs', (event) => {
        latestCost = Number(event.detail.total_session_cost);
        renderIfActive();
    });
    document.addEventListener('tab-activated', (event) => {
        if (event.detail && event.detail.target === TAB_ID) renderIfActive();
    });
}

function renderIfActive() {
    if (!latestStats || typeof latestStats !== 'object') return;
    const container = document.getElementById('statistics-content');
    if (!container) return;
    if (!Object.keys(latestStats).length) {
        container.innerHTML = `<div class="empty-state"><p class="empty-state-text">No closed trades yet.</p></div>`;
        return;
    }
    const html = renderStatistics(latestStats, Number.isFinite(latestCost) ? latestCost : null);
    container.innerHTML = window.DOMPurify ? DOMPurify.sanitize(html) : html;
}

function rows(stats, cost) {
    const pnlQuote = Number(stats.total_pnl_quote) || 0;
    const list = [
        ['Total trades', `${stats.total_trades || 0}`, '', `${stats.winning_trades || 0} won · ${stats.losing_trades || 0} lost`, 'Closed trades only.'],
        ['Win rate', `${(Number(stats.win_rate) || 0).toFixed(1)}%`, '', '', 'Share of closed trades that made money.'],
        ['Gross P&L', signedPct(stats.total_pnl_pct), tone(stats.total_pnl_pct), `${pnlQuote >= 0 ? '+' : ''}${usd.format(pnlQuote)}`, 'Before trading fees and model costs.'],
        ['Current capital', usd.format(Number(stats.current_capital) || 0), '', `from ${usd.format(Number(stats.initial_capital) || 0)}`, 'Paper account after every closed trade.'],
        ['Sharpe', (Number(stats.sharpe_ratio) || 0).toFixed(2), '', 'per trade', 'Return per unit of volatility, not annualised.'],
        ['Sortino', (Number(stats.sortino_ratio) || 0).toFixed(2), '', 'per trade', 'Like Sharpe, counting only downside moves.'],
        ['Profit factor', (Number(stats.profit_factor) || 0).toFixed(2), '', '', 'Gross profit ÷ gross loss; above 1 is profitable.'],
        ['Max drawdown', `${(Number(stats.max_drawdown_pct) || 0).toFixed(2)}%`, tone(stats.max_drawdown_pct), '', 'Largest peak-to-trough fall of the account.'],
        ['Average trade', signedPct(stats.avg_trade_pct), tone(stats.avg_trade_pct), '', 'Mean return per closed trade.'],
        ['Best trade', signedPct(stats.best_trade_pct), tone(stats.best_trade_pct), '', ''],
        ['Worst trade', signedPct(stats.worst_trade_pct), tone(stats.worst_trade_pct), '', ''],
    ];
    if (cost !== null) {
        list.push(['Model spend', formatCost(cost), '', 'all providers', 'Every recorded model request since the ledger began.']);
    }
    return list;
}

function renderStatistics(stats, cost) {
    const lastUpdated = stats.last_updated
        ? new Intl.DateTimeFormat(navigator.language, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(stats.last_updated))
        : 'unknown';
    const body = rows(stats, cost).map(([name, value, valueTone, sub, note]) => `
        <tr>
            <td class="stats-metric" data-label="Metric">${escapeHtml(name)}${sub ? `<span class="stats-sub">${escapeHtml(sub)}</span>` : ''}</td>
            <td class="num ${valueTone}" data-label="Value">${escapeHtml(value)}</td>
            <td class="stats-note" data-label="Note">${escapeHtml(note)}</td>
        </tr>`).join('');
    return `
        <p class="stats-updated">Last trade closed ${escapeHtml(lastUpdated)}</p>
        <table class="stats-table">
            <thead><tr><th scope="col">Metric</th><th scope="col" class="num">Value</th><th scope="col">Note</th></tr></thead>
            <tbody>${body}</tbody>
        </table>`;
}
