/**
 * Carbon-Aware Training Dashboard - Premium JavaScript
 * Handles all dashboard functionality including ML recommendations,
 * real-time training, and advanced visualizations
 */

// ========== Constants ==========
const API_BASE = '';  // Same origin
const POLL_INTERVAL = 2000;
const CHART_COLORS = {
    primary: '#10b981',
    secondary: '#06b6d4',
    purple: '#8b5cf6',
    pink: '#ec4899',
    warning: '#f59e0b',
    danger: '#ef4444',
    models: {
        'ResNet-34': '#10b981',
        'ResNet-18': '#06b6d4',
        'Simple-CNN': '#8b5cf6',
        'MobileNet-V2': '#f59e0b',
        'ResNet-50': '#ec4899',
        'EfficientNet-B0': '#ef4444',
    }
};

// ========== State ==========
let charts = {};
let isTraining = false;
let pollTimer = null;
let analyticsData = null;
let epochData = null;

// ========== Initialization ==========
document.addEventListener('DOMContentLoaded', async () => {
    console.log('🌿 Carbon-Aware Dashboard Initialized');

    // Initialize navigation
    initNavigation();

    // Load all data
    await Promise.all([
        loadAnalytics(),
        loadEpochData(),
        loadMLModels(),
    ]);

    // Initialize charts
    initCharts();

    // Setup event listeners
    setupEventListeners();

    // Start polling for training status
    startPolling();
});

// ========== Navigation ==========
function initNavigation() {
    const navLinks = document.querySelectorAll('.nav-link');

    navLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            navLinks.forEach(l => l.classList.remove('active'));
            link.classList.add('active');
        });
    });

    // Smooth scroll observer
    const sections = document.querySelectorAll('section[id]');
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const id = entry.target.id;
                navLinks.forEach(link => {
                    link.classList.toggle('active', link.dataset.section === id);
                });
            }
        });
    }, { threshold: 0.3 });

    sections.forEach(section => observer.observe(section));
}

// ========== Data Loading ==========
async function loadAnalytics() {
    try {
        const response = await fetch(`${API_BASE}/api/analytics`);
        if (!response.ok) throw new Error('No analytics data');

        analyticsData = await response.json();
        updateDashboardStats(analyticsData);
        updateModelCards(analyticsData);
        updateLeaderboard(analyticsData);

    } catch (error) {
        console.warn('Analytics not available:', error.message);
    }
}

async function loadEpochData() {
    try {
        const response = await fetch(`${API_BASE}/api/epoch-data`);
        if (!response.ok) throw new Error('No epoch data');

        epochData = await response.json();

    } catch (error) {
        console.warn('Epoch data not available:', error.message);
    }
}

async function loadMLModels() {
    try {
        const response = await fetch(`${API_BASE}/api/ml-models`);
        if (!response.ok) throw new Error('ML models not available');

        const models = await response.json();
        updateMLModelSelect(models);

        // Update ML badge
        const mlMae = document.getElementById('ml-accuracy-mae');
        if (mlMae && models.length > 0) {
            mlMae.textContent = '1.16';  // From training
        }

    } catch (error) {
        console.warn('ML models not available:', error.message);
    }
}

// ========== Dashboard Updates ==========
function updateDashboardStats(data) {
    const stats = data.stats;

    animateValue('stat-total-runs', stats.total_runs);
    animateValue('stat-total-carbon', stats.total_carbon_grams?.toFixed(0) || '0');
    animateValue('stat-energy', stats.total_energy_kwh?.toFixed(3) || '0');
    animateValue('stat-saved', stats.carbon_savings_potential?.toFixed(0) || '0');

    const maxAcc = document.getElementById('stat-max-accuracy');
    if (maxAcc) maxAcc.textContent = `${stats.max_accuracy}%`;
}

function animateValue(elementId, endValue) {
    const element = document.getElementById(elementId);
    if (!element) return;

    const end = parseFloat(endValue);
    const duration = 1000;
    const start = 0;
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const easeProgress = 1 - Math.pow(1 - progress, 3);
        const current = start + (end - start) * easeProgress;

        element.textContent = Number.isInteger(end)
            ? Math.floor(current).toLocaleString()
            : current.toFixed(current < 1 ? 3 : 0);

        if (progress < 1) {
            requestAnimationFrame(update);
        } else {
            element.textContent = endValue;
        }
    }

    requestAnimationFrame(update);
}

function updateModelCards(data) {
    const container = document.getElementById('model-cards');
    if (!container || !data.model_stats) return;

    container.innerHTML = data.model_stats.map(model => `
        <div class="model-card glass">
            <div class="model-card-header">
                <span class="model-card-title">${model.model_name}</span>
                <span class="model-card-runs">${model.runs} runs</span>
            </div>
            <div class="model-card-stats">
                <div class="model-stat">
                    <div class="model-stat-value">${model.max_accuracy}%</div>
                    <div class="model-stat-label">Best Acc</div>
                </div>
                <div class="model-stat">
                    <div class="model-stat-value">${model.avg_carbon.toFixed(0)}g</div>
                    <div class="model-stat-label">Avg CO₂</div>
                </div>
                <div class="model-stat">
                    <div class="model-stat-value">${model.avg_epochs}</div>
                    <div class="model-stat-label">Avg Epochs</div>
                </div>
                <div class="model-stat">
                    <div class="model-stat-value">${model.best_efficiency}</div>
                    <div class="model-stat-label">Best Eff</div>
                </div>
            </div>
        </div>
    `).join('');
}

function updateMLModelSelect(models) {
    const select = document.getElementById('ml-model-select');
    if (!select) return;

    select.innerHTML = models.map(m =>
        `<option value="${m.model_name}">${m.model_name}</option>`
    ).join('');

    // Trigger insights update
    updateModelInsights(models[0]);
}

function updateModelInsights(model) {
    const container = document.getElementById('insights-content');
    if (!container || !model) return;

    const insights = [];
    insights.push(`<div class="insight-item"><span>Training Runs</span><span class="insight-value">${model.num_runs}</span></div>`);
    insights.push(`<div class="insight-item"><span>Accuracy Range</span><span class="insight-value">${model.accuracy_range.min}% - ${model.accuracy_range.max}%</span></div>`);
    insights.push(`<div class="insight-item"><span>Carbon Range</span><span class="insight-value">${model.carbon_range.min}g - ${model.carbon_range.max}g</span></div>`);

    if (model.optimal_epoch_range) {
        if (model.optimal_epoch_range.for_90_accuracy) {
            const opt = model.optimal_epoch_range.for_90_accuracy;
            insights.push(`<div class="insight-item"><span>For 90% Accuracy</span><span class="insight-value">~${opt.avg_epochs} epochs, ~${opt.avg_carbon}g</span></div>`);
        }
        if (model.optimal_epoch_range.for_85_accuracy) {
            const opt = model.optimal_epoch_range.for_85_accuracy;
            insights.push(`<div class="insight-item"><span>For 85% Accuracy</span><span class="insight-value">~${opt.avg_epochs} epochs, ~${opt.avg_carbon}g</span></div>`);
        }
    }

    container.innerHTML = insights.join('');
}

function updateLeaderboard(data) {
    const tbody = document.getElementById('leaderboard-body');
    const empty = document.getElementById('leaderboard-empty');

    if (!tbody) return;

    if (!data.efficiency_ranking || data.efficiency_ranking.length === 0) {
        if (empty) empty.classList.add('show');
        return;
    }

    if (empty) empty.classList.remove('show');

    const maxEfficiency = Math.max(...data.efficiency_ranking.map(r => r.accuracy_per_energy));

    tbody.innerHTML = data.efficiency_ranking.map((run, index) => {
        const rank = index + 1;
        const rankClass = rank <= 3 ? `rank-${rank}` : '';
        const effWidth = (run.accuracy_per_energy / maxEfficiency * 100).toFixed(0);

        return `
            <tr>
                <td><span class="rank-badge ${rankClass}">${rank}</span></td>
                <td><strong>${run.model_name}</strong></td>
                <td>${run.final_accuracy.toFixed(1)}%</td>
                <td>${run.total_carbon_grams.toFixed(1)}</td>
                <td>${(run.total_carbon_grams / 920).toFixed(4)}</td>
                <td>
                    <div class="efficiency-bar">
                        <div class="efficiency-fill" style="width: ${effWidth}%"></div>
                        <span>${run.accuracy_per_energy.toFixed(0)}</span>
                    </div>
                </td>
                <td>${run.total_epochs}</td>
                <td>${run.precision}</td>
            </tr>
        `;
    }).join('');
}

// ========== Chart Initialization ==========
function initCharts() {
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.borderColor = 'rgba(148, 163, 184, 0.1)';
    Chart.defaults.font.family = 'Inter, sans-serif';

    initScatterChart();
    initAccuracyChart();
    initCarbonAccuracyChart();
    initMCEChart();
    initPrecisionChart();
    initModelCarbonChart();
    initLiveChart();
}

function initScatterChart() {
    const ctx = document.getElementById('scatterChart');
    if (!ctx || !analyticsData?.accuracy_by_model) return;

    const datasets = [];
    Object.entries(analyticsData.accuracy_by_model).forEach(([model, data]) => {
        const points = data.epochs.map((epoch, i) => ({
            x: data.carbon[i],
            y: data.accuracy[i],
        }));

        datasets.push({
            label: model,
            data: points,
            backgroundColor: CHART_COLORS.models[model] || '#10b981',
            borderColor: CHART_COLORS.models[model] || '#10b981',
            pointRadius: 6,
            pointHoverRadius: 8,
        });
    });

    charts.scatter = new Chart(ctx, {
        type: 'scatter',
        data: { datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'top' },
                tooltip: {
                    callbacks: {
                        label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}% @ ${ctx.parsed.x.toFixed(1)}g CO₂`
                    }
                }
            },
            scales: {
                x: {
                    title: { display: true, text: 'Carbon (gCO₂)' },
                    grid: { color: 'rgba(148, 163, 184, 0.05)' }
                },
                y: {
                    title: { display: true, text: 'Accuracy (%)' },
                    grid: { color: 'rgba(148, 163, 184, 0.05)' }
                }
            }
        }
    });
}

function initAccuracyChart() {
    const ctx = document.getElementById('accuracyChart');
    if (!ctx || !epochData) return;

    const datasets = Object.entries(epochData).map(([model, data]) => ({
        label: model,
        data: data.epochs.map((epoch, i) => ({ x: epoch, y: data.accuracy[i] })),
        borderColor: CHART_COLORS.models[model] || '#10b981',
        backgroundColor: 'transparent',
        tension: 0.3,
        pointRadius: 2,
    }));

    charts.accuracy = new Chart(ctx, {
        type: 'line',
        data: { datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'top' },
            },
            scales: {
                x: {
                    type: 'linear',
                    title: { display: true, text: 'Epoch' },
                    grid: { color: 'rgba(148, 163, 184, 0.05)' }
                },
                y: {
                    title: { display: true, text: 'Accuracy (%)' },
                    grid: { color: 'rgba(148, 163, 184, 0.05)' }
                }
            }
        }
    });
}

function initCarbonAccuracyChart() {
    const ctx = document.getElementById('carbonAccuracyChart');
    if (!ctx || !analyticsData?.model_stats) return;

    const data = analyticsData.model_stats;

    charts.carbonAccuracy = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.map(m => m.model_name),
            datasets: [
                {
                    label: 'Max Accuracy (%)',
                    data: data.map(m => m.max_accuracy),
                    backgroundColor: 'rgba(16, 185, 129, 0.8)',
                    borderRadius: 4,
                    yAxisID: 'y',
                },
                {
                    label: 'Avg Carbon (gCO₂)',
                    data: data.map(m => m.avg_carbon),
                    backgroundColor: 'rgba(6, 182, 212, 0.8)',
                    borderRadius: 4,
                    yAxisID: 'y1',
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'top' },
            },
            scales: {
                x: {
                    grid: { display: false }
                },
                y: {
                    type: 'linear',
                    position: 'left',
                    title: { display: true, text: 'Accuracy (%)' },
                    grid: { color: 'rgba(148, 163, 184, 0.05)' }
                },
                y1: {
                    type: 'linear',
                    position: 'right',
                    title: { display: true, text: 'Carbon (gCO₂)' },
                    grid: { drawOnChartArea: false }
                }
            }
        }
    });
}

function initMCEChart() {
    const ctx = document.getElementById('mceChart');
    if (!ctx || !epochData) return;

    const datasets = Object.entries(epochData).map(([model, data]) => ({
        label: model,
        data: data.epochs.map((epoch, i) => ({ x: epoch, y: data.mce[i] || 0 })),
        borderColor: CHART_COLORS.models[model] || '#10b981',
        backgroundColor: 'transparent',
        tension: 0.3,
        pointRadius: 2,
    }));

    charts.mce = new Chart(ctx, {
        type: 'line',
        data: { datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'top' },
                annotation: {
                    annotations: {
                        threshold: {
                            type: 'line',
                            yMin: 0.5,
                            yMax: 0.5,
                            borderColor: 'rgba(245, 158, 11, 0.5)',
                            borderWidth: 2,
                            borderDash: [5, 5],
                            label: {
                                display: true,
                                content: 'Saturation Threshold',
                                position: 'end'
                            }
                        }
                    }
                }
            },
            scales: {
                x: {
                    type: 'linear',
                    title: { display: true, text: 'Epoch' },
                    grid: { color: 'rgba(148, 163, 184, 0.05)' }
                },
                y: {
                    title: { display: true, text: 'MCE (acc/kWh)' },
                    grid: { color: 'rgba(148, 163, 184, 0.05)' }
                }
            }
        }
    });
}

function initPrecisionChart() {
    const ctx = document.getElementById('precisionChart');
    if (!ctx || !analyticsData?.precision_stats) return;

    const data = analyticsData.precision_stats;

    charts.precision = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ['Avg Accuracy', 'Efficiency', 'Runs'],
            datasets: data.map((p, i) => ({
                label: p.precision,
                data: [
                    p.avg_accuracy,
                    p.avg_efficiency / 100,  // Normalize
                    p.runs,
                ],
                backgroundColor: i === 0 ? 'rgba(16, 185, 129, 0.2)' : 'rgba(6, 182, 212, 0.2)',
                borderColor: i === 0 ? '#10b981' : '#06b6d4',
                pointBackgroundColor: i === 0 ? '#10b981' : '#06b6d4',
            }))
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'top' },
            },
            scales: {
                r: {
                    grid: { color: 'rgba(148, 163, 184, 0.1)' },
                    angleLines: { color: 'rgba(148, 163, 184, 0.1)' }
                }
            }
        }
    });
}

function initModelCarbonChart() {
    const ctx = document.getElementById('modelCarbonChart');
    if (!ctx || !analyticsData?.model_stats) return;

    const data = analyticsData.model_stats;

    charts.modelCarbon = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.map(m => m.model_name),
            datasets: [{
                label: 'Total Carbon (gCO₂)',
                data: data.map(m => m.total_carbon),
                backgroundColor: data.map((_, i) => Object.values(CHART_COLORS.models)[i] || '#10b981'),
                borderRadius: 4,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            indexAxis: 'y',
            plugins: {
                legend: { display: false },
            },
            scales: {
                x: {
                    title: { display: true, text: 'Carbon (gCO₂)' },
                    grid: { color: 'rgba(148, 163, 184, 0.05)' }
                },
                y: {
                    grid: { display: false }
                }
            }
        }
    });
}

function initLiveChart() {
    const ctx = document.getElementById('liveAccuracyChart');
    if (!ctx) return;

    charts.live = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Accuracy',
                data: [],
                borderColor: '#10b981',
                backgroundColor: 'rgba(16, 185, 129, 0.1)',
                fill: true,
                tension: 0.3,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 300 },
            plugins: {
                legend: { display: false },
            },
            scales: {
                x: {
                    title: { display: true, text: 'Epoch' },
                    grid: { color: 'rgba(148, 163, 184, 0.05)' }
                },
                y: {
                    title: { display: true, text: 'Accuracy (%)' },
                    min: 0,
                    max: 100,
                    grid: { color: 'rgba(148, 163, 184, 0.05)' }
                }
            }
        }
    });
}

// ========== Event Listeners ==========
function setupEventListeners() {
    // ML Recommendation
    const mlRecommendBtn = document.getElementById('btn-ml-recommend');
    if (mlRecommendBtn) {
        mlRecommendBtn.addEventListener('click', getMLRecommendation);
    }

    // Model select change
    const mlModelSelect = document.getElementById('ml-model-select');
    if (mlModelSelect) {
        mlModelSelect.addEventListener('change', async () => {
            try {
                const response = await fetch(`${API_BASE}/api/ml-models`);
                const models = await response.json();
                const selected = models.find(m => m.model_name === mlModelSelect.value);
                updateModelInsights(selected);
            } catch (e) {
                console.warn('Could not update insights');
            }
        });
    }

    // Accuracy slider sync
    const slider = document.getElementById('ml-target-accuracy-slider');
    const input = document.getElementById('ml-target-accuracy');
    if (slider && input) {
        slider.addEventListener('input', () => input.value = slider.value);
        input.addEventListener('input', () => slider.value = input.value);
    }

    // Training
    const trainBtn = document.getElementById('btn-start-training');
    if (trainBtn) {
        trainBtn.addEventListener('click', startTraining);
    }

    // Refresh
    const refreshBtn = document.getElementById('btn-refresh');
    if (refreshBtn) {
        refreshBtn.addEventListener('click', async () => {
            refreshBtn.style.transform = 'rotate(360deg)';
            await Promise.all([loadAnalytics(), loadEpochData()]);
            updateCharts();
            setTimeout(() => refreshBtn.style.transform = '', 500);
        });
    }

    // Download
    const downloadBtn = document.getElementById('btn-download-excel');
    if (downloadBtn) {
        downloadBtn.addEventListener('click', () => {
            window.location.href = `${API_BASE}/api/download`;
        });
    }
}

// ========== ML Recommendation ==========
async function getMLRecommendation() {
    const btn = document.getElementById('btn-ml-recommend');
    const output = document.getElementById('ml-recommendation-result');
    const status = document.getElementById('ml-output-status');
    const altPanel = document.getElementById('alternatives-list');

    const modelName = document.getElementById('ml-model-select').value;
    const targetAccuracy = parseFloat(document.getElementById('ml-target-accuracy').value);
    const maxCarbon = document.getElementById('ml-max-carbon').value
        ? parseFloat(document.getElementById('ml-max-carbon').value)
        : null;

    // Loading state
    btn.classList.add('loading');
    btn.disabled = true;
    status.textContent = 'Processing...';

    try {
        const response = await fetch(`${API_BASE}/api/ml-recommend`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                model_name: modelName,
                target_accuracy: targetAccuracy,
                max_carbon: maxCarbon,
            })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Recommendation failed');
        }

        const data = await response.json();

        // Display recommendation
        displayRecommendation(data.recommendation, output);
        displayAlternatives(data.alternatives, altPanel);

        status.textContent = 'Success';
        status.style.background = 'rgba(16, 185, 129, 0.1)';
        status.style.color = '#10b981';

    } catch (error) {
        output.innerHTML = `
            <div class="result-placeholder" style="color: #ef4444;">
                <span class="placeholder-icon">❌</span>
                <p>${error.message}</p>
            </div>
        `;
        status.textContent = 'Error';
        status.style.background = 'rgba(239, 68, 68, 0.1)';
        status.style.color = '#ef4444';
    } finally {
        btn.classList.remove('loading');
        btn.disabled = false;
    }
}

function displayRecommendation(rec, container) {
    if (!rec) {
        container.innerHTML = `
            <div class="result-placeholder">
                <span class="placeholder-icon">⚠️</span>
                <p>No configuration could meet the specified criteria</p>
            </div>
        `;
        return;
    }

    const savingsHtml = rec.carbon_savings_vs_avg > 0
        ? `<div class="rec-pred savings">
               <div class="rec-pred-value">${rec.carbon_savings_vs_avg}%</div>
               <div class="rec-pred-label">Less Carbon vs Avg</div>
           </div>`
        : '';

    const noteHtml = '';

    container.innerHTML = `
        <div class="rec-result fade-in">
            <div class="rec-header">
                <span class="rec-model-name">${rec.model_name}</span>
                <span class="rec-target">Target: ${rec.target_accuracy}%</span>
            </div>
            
            <div class="rec-params">
                <div class="rec-param">
                    <div class="rec-param-value">${rec.epochs}</div>
                    <div class="rec-param-label">Epochs</div>
                </div>
                <div class="rec-param">
                    <div class="rec-param-value">${rec.batch_size}</div>
                    <div class="rec-param-label">Batch Size</div>
                </div>
                <div class="rec-param">
                    <div class="rec-param-value">${rec.learning_rate}</div>
                    <div class="rec-param-label">Learning Rate</div>
                </div>
                <div class="rec-param">
                    <div class="rec-param-value">${rec.precision}</div>
                    <div class="rec-param-label">Precision</div>
                </div>
            </div>
            
            <div class="rec-predictions">
                <div class="rec-pred accuracy">
                    <div class="rec-pred-value">${rec.predicted_accuracy}%</div>
                    <div class="rec-pred-label">Predicted Accuracy</div>
                </div>
                <div class="rec-pred carbon">
                    <div class="rec-pred-value">${rec.predicted_carbon_grams}g</div>
                    <div class="rec-pred-label">Predicted Carbon</div>
                </div>
                ${savingsHtml}
            </div>
            
            ${noteHtml}
        </div>
    `;
}

function displayAlternatives(alternatives, container) {
    if (!alternatives || alternatives.length === 0) {
        container.innerHTML = '<div class="alt-placeholder">No alternatives available</div>';
        return;
    }

    container.innerHTML = alternatives.map((alt, i) => `
        <div class="alt-item" data-config='${JSON.stringify(alt)}'>
            <div class="alt-rank">${i + 1}</div>
            <div class="alt-config">
                <strong>${alt.epochs}</strong> epochs, 
                BS=<strong>${alt.batch_size}</strong>, 
                LR=<strong>${alt.learning_rate}</strong>, 
                <strong>${alt.precision}</strong>
            </div>
            <div class="alt-metrics">
                <div class="alt-accuracy">${alt.predicted_accuracy}%</div>
                <div class="alt-carbon">${alt.predicted_carbon_grams}g CO₂</div>
            </div>
        </div>
    `).join('');

    // Add click handlers to apply config
    container.querySelectorAll('.alt-item').forEach(item => {
        item.addEventListener('click', () => {
            const config = JSON.parse(item.dataset.config);
            applyConfigToTraining(config);
        });
    });
}

function applyConfigToTraining(config) {
    // Apply config to training form
    const epochsInput = document.getElementById('epochs-input');
    const batchInput = document.getElementById('batch-size-input');
    const lrInput = document.getElementById('lr-input');
    const precisionInput = document.getElementById('precision-select');

    if (epochsInput) epochsInput.value = config.epochs;
    if (batchInput) batchInput.value = config.batch_size;
    if (lrInput) lrInput.value = config.learning_rate;
    if (precisionInput) precisionInput.value = config.precision;

    // Scroll to training section
    document.getElementById('train')?.scrollIntoView({ behavior: 'smooth' });
}

// ========== Training ==========
async function startTraining() {
    const btn = document.getElementById('btn-start-training');

    const config = {
        model_name: document.getElementById('model-select').value,
        epochs: parseInt(document.getElementById('epochs-input').value),
        batch_size: parseInt(document.getElementById('batch-size-input').value),
        learning_rate: parseFloat(document.getElementById('lr-input').value),
        precision: document.getElementById('precision-select').value,
    };

    btn.disabled = true;
    btn.innerHTML = '<span class="btn-text">Starting...</span>';

    try {
        const response = await fetch(`${API_BASE}/api/train`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(config),
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Training failed to start');
        }

        isTraining = true;

        // Reset live chart
        if (charts.live) {
            charts.live.data.labels = [];
            charts.live.data.datasets[0].data = [];
            charts.live.update();
        }

    } catch (error) {
        alert(`Error: ${error.message}`);
        btn.disabled = false;
        btn.innerHTML = '<span class="btn-text">Start Training</span><span class="btn-icon">⚡</span>';
    }
}

// ========== Training Status Polling ==========
function startPolling() {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(pollStatus, POLL_INTERVAL);
}

async function pollStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/status`);
        const status = await response.json();

        updateTrainingUI(status);

        if (status.is_training && !isTraining) {
            isTraining = true;
        } else if (!status.is_training && isTraining) {
            isTraining = false;
            // Training completed - reload data
            await loadAnalytics();
            updateCharts();
        }

    } catch (error) {
        console.warn('Status poll failed:', error.message);
    }
}

function updateTrainingUI(status) {
    const btn = document.getElementById('btn-start-training');
    const icon = document.getElementById('status-icon');
    const text = document.getElementById('status-text');
    const bar = document.getElementById('progress-bar');
    const epoch = document.getElementById('progress-epoch');
    const percent = document.getElementById('progress-percent');
    const accuracy = document.getElementById('metric-accuracy');
    const loss = document.getElementById('metric-loss');
    const model = document.getElementById('metric-model');

    if (status.is_training) {
        btn.disabled = true;
        btn.innerHTML = '<span class="btn-text">Training...</span>';
        icon.textContent = '🔄';
        text.textContent = status.status_message;
        bar.style.width = `${status.progress}%`;
        epoch.textContent = `Epoch ${status.current_epoch}/${status.total_epochs}`;
        percent.textContent = `${status.progress}%`;
        accuracy.textContent = `${status.current_accuracy.toFixed(2)}%`;
        loss.textContent = status.current_loss.toFixed(4);
        model.textContent = status.model_name;

        // Update live chart
        if (charts.live && status.epoch_history) {
            charts.live.data.labels = status.epoch_history.map(e => e.epoch);
            charts.live.data.datasets[0].data = status.epoch_history.map(e => e.accuracy);
            charts.live.update('none');
        }
    } else {
        btn.disabled = false;
        btn.innerHTML = '<span class="btn-text">Start Training</span><span class="btn-icon">⚡</span>';
        icon.textContent = status.status_message.includes('Complete') ? '✅' : '⏸️';
        text.textContent = status.status_message;
    }
}

function updateCharts() {
    // Reinitialize charts with new data
    Object.values(charts).forEach(chart => chart?.destroy());
    charts = {};
    initCharts();
}

// ========== Utility Functions ==========
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}
