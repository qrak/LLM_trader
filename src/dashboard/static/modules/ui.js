const TARGET_TO_TAB = {
    'tab-overview': 'trading',
    'tab-brain': 'brain',
    'tab-model': 'model',
    'tab-console': 'console',
};
const TAB_TO_TARGET = Object.fromEntries(
    Object.entries(TARGET_TO_TAB).map(([target, tab]) => [tab, target])
);

export function tabForTarget(target) {
    return TARGET_TO_TAB[target] || null;
}

export function activateTab(tab, { emit = true } = {}) {
    const target = TAB_TO_TARGET[tab] || TAB_TO_TARGET.trading;
    const navItems = document.querySelectorAll('.sidebar-nav .tab-btn[data-target]');
    navItems.forEach((nav) => {
        const active = nav.getAttribute('data-target') === target;
        nav.classList.toggle('active', active);
        nav.setAttribute('aria-selected', String(active));
        nav.setAttribute('tabindex', active ? '0' : '-1');
    });
    document.querySelectorAll('.tab-content').forEach((panel) => {
        panel.classList.toggle('active', panel.id === target);
    });
    window.dispatchEvent(new Event('resize'));
    if (emit) {
        document.dispatchEvent(new CustomEvent('tab-activated', {
            detail: { target, tab: TARGET_TO_TAB[target], source: 'ui' },
        }));
    }
    if (window.closeMobileMenu) window.closeMobileMenu();
    return target;
}

function setupSidebarNavigation() {
    const navItems = document.querySelectorAll('.sidebar-nav .tab-btn[data-target]');
    const navList = document.querySelector('.sidebar-nav');
    if (navList) {
        navList.setAttribute('role', 'tablist');
        navList.setAttribute('aria-orientation', 'vertical');
    }
    navItems.forEach((item, index) => {
        const targetId = item.getAttribute('data-target');
        const isActive = item.classList.contains('active');
        item.setAttribute('role', 'tab');
        item.setAttribute('aria-selected', String(isActive));
        item.setAttribute('aria-controls', targetId);
        item.setAttribute('id', `nav-${targetId}`);
        item.setAttribute('tabindex', isActive ? '0' : '-1');
        const targetPanel = document.getElementById(targetId);
        if (targetPanel) {
            targetPanel.setAttribute('role', 'tabpanel');
            targetPanel.setAttribute('aria-labelledby', `nav-${targetId}`);
        }
        item.addEventListener('keydown', (event) => {
            let nextIndex = null;
            if (event.key === 'ArrowDown' || event.key === 'ArrowRight') nextIndex = (index + 1) % navItems.length;
            if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') nextIndex = (index - 1 + navItems.length) % navItems.length;
            if (nextIndex !== null) {
                event.preventDefault();
                navItems[nextIndex].focus();
                navItems[nextIndex].click();
            } else if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                item.click();
            }
        });
        item.addEventListener('click', (event) => {
            if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
            event.preventDefault();
            activateTab(TARGET_TO_TAB[targetId] || 'trading');
        });
    });
}

function setupMobileMenu() {
    const toggleBtn = document.getElementById('mobile-menu-toggle');
    const closeBtn = document.getElementById('mobile-menu-close');
    const sidebar = document.getElementById('sidebar');
    if (!toggleBtn || !closeBtn || !sidebar) return;
    function openMenu() {
        sidebar.classList.add('mobile-open');
        toggleBtn.setAttribute('aria-expanded', 'true');
        toggleBtn.setAttribute('aria-label', 'Close menu');
        closeBtn.setAttribute('aria-expanded', 'true');
        closeBtn.setAttribute('aria-label', 'Close menu');
        closeBtn.focus();
    }
    function closeMenu() {
        sidebar.classList.remove('mobile-open');
        toggleBtn.setAttribute('aria-expanded', 'false');
        toggleBtn.setAttribute('aria-label', 'Open menu');
        closeBtn.setAttribute('aria-expanded', 'false');
        toggleBtn.focus();
    }
    toggleBtn.addEventListener('click', openMenu);
    closeBtn.addEventListener('click', closeMenu);
    document.addEventListener('click', (event) => {
        if (sidebar.classList.contains('mobile-open') && !sidebar.contains(event.target) && !toggleBtn.contains(event.target)) {
            closeMenu();
        }
    });
    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && sidebar.classList.contains('mobile-open')) {
            closeMenu();
            toggleBtn.focus();
        }
    });
    window.closeMobileMenu = closeMenu;
}

export function initUI() {
    setupSidebarNavigation();
    setupMobileMenu();
}
