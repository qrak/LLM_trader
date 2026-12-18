
const MARKET_ID_PATTERN = /^[0-9a-f]{64}$/;
let currentMarketId = readMarketId();

export function isValidMarketId(value) {
    return typeof value === 'string' && MARKET_ID_PATTERN.test(value);
}

function readMarketId() {
    const value = new URLSearchParams(window.location.search).get('market');
    return isValidMarketId(value) ? value : '';
}

export function getMarketId() {
    return currentMarketId;
}

export function getApiBase() {
    return currentMarketId ? `/m/${currentMarketId}` : '';
}

export function setMarketId(value) {
    currentMarketId = isValidMarketId(value) ? value : '';
    if (currentMarketId) {
        document.documentElement.dataset.marketId = currentMarketId;
    }
}
