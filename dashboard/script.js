/* =======================================
   Echo AI Dashboard — JavaScript
   Charts, Animations & Interactions
   ======================================= */

document.addEventListener('DOMContentLoaded', () => {
    initCountUp();
    initTabs();
    initNavHighlight();
    initMetricRings();
    initCharts();
});

/* ---- Chart.js Global Config ---- */
Chart.defaults.color = '#8888a0';
Chart.defaults.borderColor = 'rgba(255,255,255,0.04)';
Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.font.size = 11;
Chart.defaults.plugins.legend.labels.usePointStyle = true;
Chart.defaults.plugins.legend.labels.pointStyleWidth = 8;
Chart.defaults.plugins.legend.labels.padding = 16;

const COLORS = {
    blue: '#60a5fa',
    purple: '#a78bfa',
    green: '#34d399',
    yellow: '#fbbf24',
    pink: '#f472b6',
    red: '#f87171',
    orange: '#fb923c',
    cyan: '#22d3ee'
};

function alpha(hex, a) {
    const r = parseInt(hex.slice(1,3),16);
    const g = parseInt(hex.slice(3,5),16);
    const b = parseInt(hex.slice(5,7),16);
    return `rgba(${r},${g},${b},${a})`;
}

/* ---- Count-Up Animation ---- */
function initCountUp() {
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const el = entry.target;
                const target = parseFloat(el.dataset.count);
                animateValue(el, 0, target, 1200);
                observer.unobserve(el);
            }
        });
    }, { threshold: 0.3 });

    document.querySelectorAll('.stat-value[data-count]').forEach(el => observer.observe(el));
}

function animateValue(el, start, end, duration) {
    const isFloat = end % 1 !== 0;
    let startTime = null;
    function step(timestamp) {
        if (!startTime) startTime = timestamp;
        const progress = Math.min((timestamp - startTime) / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = start + (end - start) * eased;
        el.textContent = isFloat ? current.toFixed(1) : Math.floor(current);
        if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
}

/* ---- Tab Switching ---- */
function initTabs() {
    document.querySelectorAll('.tab-bar').forEach(bar => {
        bar.querySelectorAll('.tab').forEach(tab => {
            tab.addEventListener('click', () => {
                bar.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');

                const tabId = tab.dataset.tab;
                const section = bar.closest('.section');
                section.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                section.querySelector(`#tab-${tabId}`).classList.add('active');
            });
        });
    });
}

/* ---- Nav Highlight on Scroll ---- */
function initNavHighlight() {
    const sections = document.querySelectorAll('.section');
    const links = document.querySelectorAll('.nav-link');

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const id = entry.target.id;
                links.forEach(l => l.classList.remove('active'));
                const activeLink = document.querySelector(`.nav-link[data-section="${id}"]`);
                if (activeLink) activeLink.classList.add('active');
            }
        });
    }, { threshold: 0.2, rootMargin: '-80px 0px -50% 0px' });

    sections.forEach(s => observer.observe(s));
}

/* ---- Metric Ring (Donut) ---- */
function initMetricRings() {
    document.querySelectorAll('.metric-ring').forEach(ring => {
        const value = parseFloat(ring.dataset.value);
        const color = ring.dataset.color;

        const canvas = document.createElement('canvas');
        canvas.width = 220;
        canvas.height = 220;
        ring.insertBefore(canvas, ring.firstChild);

        const valueEl = document.createElement('div');
        valueEl.className = 'ring-value';
        valueEl.textContent = value + '%';
        ring.appendChild(valueEl);

        new Chart(canvas, {
            type: 'doughnut',
            data: {
                datasets: [{
                    data: [value, 100 - value],
                    backgroundColor: [color, 'rgba(255,255,255,0.04)'],
                    borderWidth: 0,
                    borderRadius: 6
                }]
            },
            options: {
                cutout: '78%',
                responsive: false,
                plugins: { legend: { display: false }, tooltip: { enabled: false } },
                animation: { animateRotate: true, duration: 1200, easing: 'easeOutQuart' }
            }
        });
    });
}

/* ---- All Charts ---- */
function initCharts() {
    createYoloFinetunedChart();
    createYoloCampusChart();
    createYoloGesturesChart();
    createYoloCompareChart();
    createWhisperLossChart();
    createWhisperWerChart();
    createLlmDistChart();
    createRwCommandsChart();
    createRwSourceChart();
}

function lineOpts(title) {
    return {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
            title: { display: false },
            tooltip: {
                backgroundColor: 'rgba(10,10,15,0.9)',
                borderColor: 'rgba(255,255,255,0.08)',
                borderWidth: 1,
                titleFont: { weight: 600 },
                padding: 10,
                cornerRadius: 8
            }
        },
        scales: {
            x: { grid: { display: false }, ticks: { maxTicksLimit: 12 } },
            y: { grid: { color: 'rgba(255,255,255,0.03)' }, beginAtZero: false }
        }
    };
}

/* -- YOLO Finetuned -- */
function createYoloFinetunedChart() {
    const epochs = Array.from({length:25}, (_,i)=>i+1);
    const mAP50 = [67.74,69.02,69.71,70.10,71.17,71.97,72.29,73.05,73.39,73.93,74.37,74.78,75.67,76.04,76.47,76.64,76.18,76.14,76.29,76.24,76.47,76.75,76.13,76.42,76.38];
    const boxLoss = [1.149,1.276,1.207,1.192,1.232,1.134,1.151,1.051,1.133,1.136,1.101,1.147,1.068,1.095,1.096,1.136,1.056,1.109,1.114,1.030,1.066,1.032,1.052,1.021,1.025];
    const clsLoss = [1.497,1.464,1.371,1.372,1.287,1.261,1.196,1.123,1.141,1.105,1.118,1.176,1.085,1.133,1.070,1.136,1.084,1.154,1.070,0.997,0.988,0.962,1.018,0.975,0.994];

    const ctx = document.getElementById('chart-yolo-finetuned');
    if (!ctx) return;
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: epochs,
            datasets: [
                { label: 'mAP50 (%)', data: mAP50, borderColor: COLORS.blue, backgroundColor: alpha(COLORS.blue, 0.08), fill: true, tension: 0.3, pointRadius: 2, yAxisID: 'y' },
                { label: 'Box Loss', data: boxLoss, borderColor: COLORS.red, borderDash: [4,4], tension: 0.3, pointRadius: 0, yAxisID: 'y1' },
                { label: 'Cls Loss', data: clsLoss, borderColor: COLORS.orange, borderDash: [4,4], tension: 0.3, pointRadius: 0, yAxisID: 'y1' }
            ]
        },
        options: {
            ...lineOpts(),
            scales: {
                x: { grid: { display: false }, title: { display: true, text: 'Epoch' } },
                y: { position: 'left', title: { display: true, text: 'mAP50 (%)' }, min: 65, max: 80, grid: { color: 'rgba(255,255,255,0.03)' } },
                y1: { position: 'right', title: { display: true, text: 'Loss' }, min: 0.8, max: 1.6, grid: { display: false } }
            }
        }
    });
}

/* -- YOLO Campus -- */
function createYoloCampusChart() {
    const epochs = Array.from({length:33}, (_,i)=>i+1);
    const mAP50 = [79.92,80.02,84.38,80.53,80.64,80.75,87.34,87.43,87.43,81.15,81.15,93.67,93.67,85.59,85.59,86.16,86.16,86.14,86.14,86.07,86.07,89.62,89.62,89.62,88.17,88.17,88.17,86.55,86.55,86.55,78.18,78.18,78.18];
    const boxLoss = [1.459,1.946,2.440,1.674,1.852,1.731,1.915,1.207,1.699,1.767,2.262,1.893,1.693,1.739,1.382,1.922,1.329,2.181,1.576,1.494,1.805,1.908,1.689,1.636,1.487,1.200,1.761,1.378,1.514,1.448,1.702,1.489,1.679];

    const ctx = document.getElementById('chart-yolo-campus');
    if (!ctx) return;
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: epochs,
            datasets: [
                { label: 'mAP50 (%)', data: mAP50, borderColor: COLORS.green, backgroundColor: alpha(COLORS.green, 0.08), fill: true, tension: 0.3, pointRadius: 2, yAxisID: 'y' },
                { label: 'Box Loss', data: boxLoss, borderColor: COLORS.red, borderDash: [4,4], tension: 0.3, pointRadius: 0, yAxisID: 'y1' }
            ]
        },
        options: {
            ...lineOpts(),
            scales: {
                x: { grid: { display: false }, title: { display: true, text: 'Epoch' } },
                y: { position: 'left', title: { display: true, text: 'mAP50 (%)' }, min: 70, max: 100, grid: { color: 'rgba(255,255,255,0.03)' } },
                y1: { position: 'right', title: { display: true, text: 'Loss' }, min: 0.8, max: 2.8, grid: { display: false } }
            }
        }
    });
}

/* -- YOLO Gestures -- */
function createYoloGesturesChart() {
    const epochs = Array.from({length:50}, (_,i)=>i+1);
    const mAP50 = [19.91,17.02,13.99,31.76,32.39,26.99,44.92,46.51,57.09,54.19,59.77,58.20,63.96,63.68,60.48,67.04,70.43,62.87,69.50,71.89,71.23,74.13,74.56,77.58,75.85,77.15,73.69,74.26,78.59,80.15,79.86,79.35,81.82,81.65,84.92,84.72,86.25,86.85,86.68,87.90,89.16,89.13,89.04,89.28,91.36,90.80,90.52,91.03,90.77,90.54];
    const boxLoss = [1.203,1.102,1.145,1.097,1.101,1.057,1.022,1.024,1.005,0.995,0.966,0.985,0.961,0.960,0.951,0.910,0.898,0.915,0.888,0.872,0.896,0.862,0.868,0.860,0.836,0.841,0.829,0.837,0.844,0.810,0.818,0.805,0.820,0.803,0.819,0.789,0.783,0.785,0.764,0.779,0.599,0.586,0.577,0.565,0.566,0.557,0.547,0.538,0.533,0.528];

    const ctx = document.getElementById('chart-yolo-gestures');
    if (!ctx) return;
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: epochs,
            datasets: [
                { label: 'mAP50 (%)', data: mAP50, borderColor: COLORS.purple, backgroundColor: alpha(COLORS.purple, 0.08), fill: true, tension: 0.3, pointRadius: 1, yAxisID: 'y' },
                { label: 'Box Loss', data: boxLoss, borderColor: COLORS.red, borderDash: [4,4], tension: 0.3, pointRadius: 0, yAxisID: 'y1' }
            ]
        },
        options: {
            ...lineOpts(),
            scales: {
                x: { grid: { display: false }, title: { display: true, text: 'Epoch' }, ticks: { maxTicksLimit: 15 } },
                y: { position: 'left', title: { display: true, text: 'mAP50 (%)' }, min: 10, max: 95, grid: { color: 'rgba(255,255,255,0.03)' } },
                y1: { position: 'right', title: { display: true, text: 'Loss' }, min: 0.4, max: 1.3, grid: { display: false } }
            }
        }
    });
}

/* -- YOLO Compare Bar -- */
function createYoloCompareChart() {
    const ctx = document.getElementById('chart-yolo-compare');
    if (!ctx) return;
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['mAP50', 'mAP50-95', 'Precision', 'Recall'],
            datasets: [
                { label: 'Finetuned (COCO128)', data: [76.4, 58.6, 78.2, 69.3], backgroundColor: alpha(COLORS.blue, 0.6), borderColor: COLORS.blue, borderWidth: 1, borderRadius: 6 },
                { label: 'Campus (COCO8)', data: [78.2, 54.1, 84.4, 65.0], backgroundColor: alpha(COLORS.green, 0.6), borderColor: COLORS.green, borderWidth: 1, borderRadius: 6 },
                { label: 'Gestures', data: [90.5, 73.8, 82.8, 85.1], backgroundColor: alpha(COLORS.purple, 0.6), borderColor: COLORS.purple, borderWidth: 1, borderRadius: 6 }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                tooltip: { backgroundColor: 'rgba(10,10,15,0.9)', borderColor: 'rgba(255,255,255,0.08)', borderWidth: 1, padding: 10, cornerRadius: 8 }
            },
            scales: {
                x: { grid: { display: false } },
                y: { max: 100, grid: { color: 'rgba(255,255,255,0.03)' }, ticks: { callback: v => v + '%' } }
            }
        }
    });
}

/* -- Whisper Loss -- */
function createWhisperLossChart() {
    const steps = [10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190,200,210,220,230,240,250];
    const loss =  [5.094,1.118,0.586,0.140,0.019,0.037,0.030,0.013,0.003,0.017,0.015,0.009,0.005,0.004,0.006,0.001,0.001,0.0007,0.0008,0.0004,0.0004,0.0004,0.0005,0.0005,0.0005];

    const ctx = document.getElementById('chart-whisper-loss');
    if (!ctx) return;
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: steps,
            datasets: [{
                label: 'Training Loss',
                data: loss,
                borderColor: COLORS.green,
                backgroundColor: alpha(COLORS.green, 0.1),
                fill: true,
                tension: 0.3,
                pointRadius: 2,
                pointBackgroundColor: COLORS.green
            }]
        },
        options: {
            ...lineOpts(),
            scales: {
                x: { grid: { display: false }, title: { display: true, text: 'Step' } },
                y: { title: { display: true, text: 'Loss' }, grid: { color: 'rgba(255,255,255,0.03)' },
                    type: 'logarithmic',
                    ticks: { callback: (v) => v >= 0.001 ? v : '' }
                }
            }
        }
    });
}

/* -- Whisper WER -- */
function createWhisperWerChart() {
    const ctx = document.getElementById('chart-whisper-wer');
    if (!ctx) return;
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Step 50', 'Step 100', 'Step 150 ★', 'Step 200', 'Step 250'],
            datasets: [
                {
                    label: 'WER (%)',
                    data: [100, 96.6, 75.1, 76.6, 77.6],
                    backgroundColor: [alpha(COLORS.orange,0.6), alpha(COLORS.orange,0.6), alpha(COLORS.green,0.8), alpha(COLORS.blue,0.6), alpha(COLORS.blue,0.6)],
                    borderColor: [COLORS.orange, COLORS.orange, COLORS.green, COLORS.blue, COLORS.blue],
                    borderWidth: 1,
                    borderRadius: 6,
                    yAxisID: 'y'
                },
                {
                    label: 'Eval Loss',
                    data: [0.0116, 0.0106, 0.0041, 0.0052, 0.0048],
                    type: 'line',
                    borderColor: COLORS.pink,
                    pointBackgroundColor: COLORS.pink,
                    tension: 0.3,
                    pointRadius: 4,
                    yAxisID: 'y1'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                tooltip: { backgroundColor: 'rgba(10,10,15,0.9)', borderColor: 'rgba(255,255,255,0.08)', borderWidth: 1, padding: 10, cornerRadius: 8 }
            },
            scales: {
                x: { grid: { display: false } },
                y: { position: 'left', title: { display: true, text: 'WER (%)' }, max: 110, grid: { color: 'rgba(255,255,255,0.03)' } },
                y1: { position: 'right', title: { display: true, text: 'Eval Loss' }, min: 0, max: 0.015, grid: { display: false } }
            }
        }
    });
}

/* -- LLM Command Distribution -- */
function createLlmDistChart() {
    const ctx = document.getElementById('chart-llm-dist');
    if (!ctx) return;
    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['STOP', 'LEFT', 'RIGHT', 'FORWARD', 'BACKWARD', 'NONE (Query)'],
            datasets: [{
                data: [42, 36, 34, 32, 28, 28],
                backgroundColor: [
                    COLORS.red, COLORS.blue, COLORS.purple,
                    COLORS.green, COLORS.orange, COLORS.cyan
                ],
                borderWidth: 0,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '55%',
            plugins: {
                legend: { position: 'right', labels: { padding: 12 } },
                tooltip: { backgroundColor: 'rgba(10,10,15,0.9)', borderColor: 'rgba(255,255,255,0.08)', borderWidth: 1, padding: 10, cornerRadius: 8 }
            }
        }
    });
}

/* -- Real-World Commands -- */
function createRwCommandsChart() {
    const ctx = document.getElementById('chart-rw-commands');
    if (!ctx) return;
    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['NONE', 'RIGHT', 'STOP', 'LEFT', 'BACKWARD', 'FORWARD'],
            datasets: [{
                data: [87, 25, 19, 17, 15, 14],
                backgroundColor: [
                    COLORS.cyan, COLORS.purple, COLORS.red,
                    COLORS.blue, COLORS.orange, COLORS.green
                ],
                borderWidth: 0,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '55%',
            plugins: {
                legend: { position: 'right', labels: { padding: 12 } },
                tooltip: { backgroundColor: 'rgba(10,10,15,0.9)', borderColor: 'rgba(255,255,255,0.08)', borderWidth: 1, padding: 10, cornerRadius: 8 }
            }
        }
    });
}

/* -- Real-World Source -- */
function createRwSourceChart() {
    const ctx = document.getElementById('chart-rw-source');
    if (!ctx) return;
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Manual (Voice)', 'Gesture', 'Wake Word'],
            datasets: [{
                label: 'Interactions',
                data: [132, 37, 8],
                backgroundColor: [alpha(COLORS.blue,0.7), alpha(COLORS.purple,0.7), alpha(COLORS.green,0.7)],
                borderColor: [COLORS.blue, COLORS.purple, COLORS.green],
                borderWidth: 1,
                borderRadius: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            indexAxis: 'y',
            plugins: {
                legend: { display: false },
                tooltip: { backgroundColor: 'rgba(10,10,15,0.9)', borderColor: 'rgba(255,255,255,0.08)', borderWidth: 1, padding: 10, cornerRadius: 8 }
            },
            scales: {
                x: { grid: { color: 'rgba(255,255,255,0.03)' } },
                y: { grid: { display: false } }
            }
        }
    });
}
