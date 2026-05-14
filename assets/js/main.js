/**
 * assets/js/main.js
 * Handles scroll reveals and sticky table of contents highlighting.
 */

document.addEventListener("DOMContentLoaded", () => {
    
    // 0. Dark Mode Chart.js Compatibility
    function updateChartColors() {
        const isDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
        const textColor = isDark ? '#cccccc' : '#666666';
        const gridColor = isDark ? 'rgba(255, 255, 255, 0.15)' : 'rgba(0, 0, 0, 0.1)';
        
        if (typeof Chart !== 'undefined') {
            Chart.defaults.color = textColor;
            Chart.defaults.scale.grid.color = gridColor;
            Chart.defaults.scale.ticks.color = textColor;
            Chart.defaults.plugins.title.color = textColor;
            
            // Re-render all existing charts
            for (let id in Chart.instances) {
                Chart.instances[id].update();
            }
        }
    }
    
    // Initialize chart colors and listen for OS theme changes
    updateChartColors();
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', updateChartColors);

    // 1. Scroll Reveal Logic
    const revealElements = document.querySelectorAll('.reveal');
    
    const revealObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('active');
                // Optional: Stop observing once revealed
                // revealObserver.unobserve(entry.target);
            }
        });
    }, {
        root: null,
        threshold: 0.1,
        rootMargin: "0px 0px -50px 0px"
    });

    revealElements.forEach(el => revealObserver.observe(el));

    // 2. Active ToC Highlighting
    const sections = document.querySelectorAll('section');
    const navLinks = document.querySelectorAll('.toc-list a');
    const tocDots = document.querySelectorAll('.toc-dot');
    
    const tocObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const id = entry.target.getAttribute('id');
                navLinks.forEach((link, index) => {
                    link.classList.remove('active');
                    if (tocDots[index]) tocDots[index].classList.remove('active');
                    if (link.getAttribute('href') === `#${id}`) {
                        link.classList.add('active');
                        if (tocDots[index]) tocDots[index].classList.add('active');
                    }
                });
            }
        });
    }, {
        root: null,
        threshold: 0,
        rootMargin: "-10% 0px -80% 0px"
    });

    sections.forEach(sec => tocObserver.observe(sec));
});
