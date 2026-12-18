
import { getMarketId, isValidMarketId, setMarketId } from './market_context.js?v=1.1';

const BAR_ID = 'market-bar';
const MARKET_TAB_IDS = new Set(['tab-overview', 'tab-brain', 'tab-model', 'tab-console']);
const priceFormat = new Intl.NumberFormat(navigator.language, { maximumFractionDigits: 2 });
let availableIds = new Set();
let multiMarket = false;
let listFailed = false;

function activeTab() {
    return document.querySelector('.tab-content.active');
}

function activeTabId() {
    const active = activeTab();
    return active ? active.id : '';
}

function placeBar(bar) {
    const tab = activeTab();
    if (!tab || !MARKET_TAB_IDS.has(tab.id) || bar.parentElement === tab) return;
    const header = tab.querySelector('.tab-header');
    if (header) header.insertAdjacentElement('afterend', bar);
}

function syncVisibility() {
    const bar = document.getElementById(BAR_ID);
    if (!bar) return;
    const marketTab = MARKET_TAB_IDS.has(activeTabId());
    if (marketTab) placeBar(bar);
    bar.hidden = !(multiMarket || listFailed) || !marketTab;
}

function formatNextCheck(value) {
    if (!value) return '--:--';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return '--:--';
    return new Intl.DateTimeFormat(navigator.language, { hour: '2-digit', minute: '2-digit' }).format(date);
}

function formatPosition(position) {
    if (!position) return 'Flat';
    const side = String(position.side || '').toUpperCase();
    const entry = Number(position.entry_price);
    const price = Number.isFinite(entry) ? priceFormat.format(entry) : '--';
    return side ? `${side} @ ${price}` : `Position @ ${price}`;
}

function span(className, text) {
    const element = document.createElement('span');
    element.className = className;
    element.textContent = text;
    return element;
}

function pageUrl(params) {
    const query = params.toString();
    return `${window.location.pathname}${query ? `?${query}` : ''}${window.location.hash}`;
}

function marketButton(market) {
    const id = String(market.market_id || '');
    const active = id === getMarketId();
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `market-btn${active ? ' is-active' : ''}`;
    button.dataset.marketId = id;
    if (active) button.setAttribute('aria-current', 'true');
    button.append(
        span('market-pair', market.pair || '--'),
        span('market-meta', `${market.timeframe || '--'} · ${market.exchange || '--'} · ${market.provider || '--'}`),
        span('market-next', `Next ${formatNextCheck(market.next_check_utc)}`),
        span('market-position', formatPosition(market.position)),
    );
    button.addEventListener('click', () => {
        selectMarket(id);
    });
    return button;
}

function selectMarket(id, push = true) {
    if (!isValidMarketId(id) || !availableIds.has(id) || id === getMarketId()) return;
    const params = new URLSearchParams(window.location.search);
    params.set('market', id);
    if (push) history.pushState({ market: id }, '', pageUrl(params));
    setMarketId(id);
    syncButtons();
    document.dispatchEvent(new CustomEvent('dashboard:market-changed', { detail: { marketId: id } }));
}

function syncButtons() {
    document.querySelectorAll(`#${BAR_ID} .market-btn`).forEach((button) => {
        const active = button.dataset.marketId === getMarketId();
        button.classList.toggle('is-active', active);
        if (active) button.setAttribute('aria-current', 'true');
        else button.removeAttribute('aria-current');
    });
}

function showListError(bar, error) {
    const retry = document.createElement('button');
    retry.type = 'button';
    retry.className = 'toolbar-btn';
    retry.textContent = 'Retry';
    retry.addEventListener('click', () => window.location.reload());
    bar.replaceChildren(span('market-meta', `Market list unavailable: ${error.message}`), retry);
    listFailed = true;
    syncVisibility();
}

export async function initMarketBar() {
    const bar = document.getElementById(BAR_ID);
    if (!bar) return true;
    document.addEventListener('tab-activated', syncVisibility);
    let data;
    try {
        const response = await fetch('/api/markets', { cache: 'no-store' });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        data = await response.json();
    } catch (error) {
        console.error('Failed to load the market list', error);
        showListError(bar, error);
        return true;
    }
    const markets = (Array.isArray(data.markets) ? data.markets : []).filter((market) => isValidMarketId(market.market_id));
    if (!markets.length) return true;
    availableIds = new Set(markets.map((market) => market.market_id));
    const params = new URLSearchParams(window.location.search);
    if (!data.multi) {
        multiMarket = false;
        setMarketId('');
        document.documentElement.dataset.marketId = markets[0].market_id;
        if (params.has('market')) {
            params.delete('market');
            history.replaceState(history.state, '', pageUrl(params));
        }
        syncVisibility();
        return true;
    }
    const selected = markets.find((market) => market.market_id === getMarketId()) || markets[0];
    if (!selected) {
        return true;
    }
    if (getMarketId() !== selected.market_id) {
        params.set('market', selected.market_id);
        history.replaceState({ market: selected.market_id }, '', pageUrl(params));
        setMarketId(selected.market_id);
    }
    document.documentElement.dataset.marketId = selected.market_id;
    window.addEventListener('popstate', () => {
        const id = new URLSearchParams(window.location.search).get('market') || '';
        selectMarket(id, false);
    });
    const list = document.createElement('div');
    list.className = 'market-list';
    markets.forEach((market) => list.append(marketButton(market)));
    bar.replaceChildren(list);
    multiMarket = true;
    listFailed = false;
    syncVisibility();
    return true;
}
