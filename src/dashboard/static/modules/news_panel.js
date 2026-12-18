
import { escapeHtml } from './html_utils.js?v=1.0';
import { getApiBase, getMarketId } from './market_context.js?v=1.1';

const TAB_ID = 'tab-news';
let stale = true;

export function initNewsPanel() {
    document.addEventListener('dashboard:invalidate', (event) => {
        const channels = (event.detail && event.detail.channels) || [];
        if (!channels.includes('news')) return;
        stale = true;
        refreshIfStale();
    });
    document.addEventListener('tab-activated', (event) => {
        if (event.detail && event.detail.target === TAB_ID) refreshIfStale();
    });
}

function isActive() {
    const tab = document.getElementById(TAB_ID);
    return Boolean(tab && tab.classList.contains('active'));
}

function refreshIfStale() {
    if (!stale || !isActive()) return;
    stale = false;
    updateNewsData();
}

export async function updateNewsData() {
    const container = document.getElementById('news-content');
    if (!container) return;
    const requestedMarket = getMarketId();
    try {
        const response = await fetch(`${getApiBase()}/api/monitor/news?preview=true`);
        const data = await response.json();
        if (requestedMarket !== getMarketId()) return;
        if (!data.articles || data.articles.length === 0) {
            container.innerHTML = `
                <div class="empty-state">
                    <p class="empty-state-text">No news yet. Articles appear after the next analysis cycle.</p>
                </div>
            `;
            return;
        }
        const newsHtml = renderNews(data.articles);
        container.innerHTML = window.DOMPurify ? DOMPurify.sanitize(newsHtml) : newsHtml;
    } catch (e) {
        if (requestedMarket !== getMarketId()) return;
        container.innerHTML = `
            <div class="empty-state">
                <p class="empty-state-text"></p>
            </div>
        `;
        container.querySelector('p').textContent = `News unavailable: ${e.message}`;
    }
}

function formatNewsDate(timestamp) {
    if (!timestamp) return 'Unknown';
    const date = new Date(timestamp * 1000);
    const now = new Date();
    const diffMs = now - date;
    const diffHours = Math.floor(diffMs / (1000 * 60 * 60));
    const diffMins = Math.floor(diffMs / (1000 * 60));
    if (diffMins < 60) return `${diffMins}m ago`;
    if (diffHours < 24) return `${diffHours}h ago`;
    return new Intl.DateTimeFormat(navigator.language, { dateStyle: 'short' }).format(date);
}

function renderNews(articles) {
    return `
        <div class="news-grid">
            ${articles.slice(0, 30).map(article => `
                <div class="news-card">
                    <div class="news-header">
                        <div class="news-title">
                            <a href="${escapeHtml(sanitizeUrl(article.url || article.guid))}" target="_blank" rel="noopener">
                                ${escapeHtml(article.title || 'Untitled')}
                            </a>
                        </div>
                        <span class="news-date">${formatNewsDate(article.published_on || article.publishedOn)}</span>
                    </div>
                    <div class="news-body">
                        ${escapeHtml(truncateText(article.body || article.summary || '', 300))}
                    </div>
                    ${renderTopics(article)}
                    <div class="news-source">
                        Source: ${escapeHtml(article.source_info?.name || article.source || 'Unknown')}
                        ${article.detected_coins ? ` • Coins: ${article.detected_coins.map(c => escapeHtml(c)).join(', ')}` : ''}
                    </div>
                </div>
            `).join('')}
        </div>
    `;
}

function renderTopics(article) {
    const categories = article.categories ? article.categories.split('|') : [];
    const tags = article.tags ? article.tags.split('|') : [];
    const topics = [...new Set([...categories, ...tags])].slice(0, 5);
    if (topics.length === 0) return '';
    return `
        <div class="news-topics">
            ${topics.map(topic => `<span class="news-topic">${escapeHtml(topic)}</span>`).join('')}
        </div>
    `;
}

function truncateText(text, maxLength) {
    if (!text || text.length <= maxLength) return text;
    return text.substring(0, maxLength).trim() + '...';
}

function sanitizeUrl(url) {
    if (!url) return '#';
    const cleanUrl = url.trim();
    if (/^https?:\/\//i.test(cleanUrl)) {
        return cleanUrl;
    }
    return '#';
}
