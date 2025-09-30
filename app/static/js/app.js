/**
 * Ollama Benchmark App
 * Frontend JavaScript for the benchmarking application
 */

// Global state
const state = {
    models: [],
    selectedModels: ["wizardlm2", "nemotron-mini", "llama3.2", "phi4"], // Default models
    currentBenchmark: null,
    charts: {},
    darkMode: localStorage.getItem('darkMode') === 'enabled' || window.matchMedia('(prefers-color-scheme: dark)').matches,
    currentTab: "run",
    availableModels: [],
    selectedModel: "",
    benchmarkProgress: 0,
    benchmarkLogs: [],
    streamingResponses: {},
    streamingComplete: {},
    streamTimers: {},
    activeStreams: 0
};

// DOM Elements
const elements = {
    promptInput: document.getElementById('prompt-input'),
    modelSelection: document.getElementById('model-selection'),
    runBenchmarkBtn: document.getElementById('run-benchmark'),
    benchmarkResults: document.getElementById('benchmark-results'),
    metricsGrid: document.getElementById('metrics-grid'),
    modelResponses: document.getElementById('model-responses'),
    systemInfo: document.getElementById('system-info'),
    resultPrompt: document.getElementById('result-prompt'),
    resultTimestamp: document.getElementById('result-timestamp'),
    refreshHistoryBtn: document.getElementById('refresh-history'),
    historyList: document.getElementById('history-list'),
    benchmarkError: document.getElementById('benchmark-error'),
    loadingOverlay: document.getElementById('loading-overlay'),
    tabButtons: document.querySelectorAll('.tab-btn'),
    tabPanes: document.querySelectorAll('.tab-pane'),
    themeToggle: document.getElementById('theme-toggle'),
    progressBar: document.querySelector('.progress-fill'),
    progressText: document.querySelector('.progress-text'),
    logContent: document.querySelector('.log-content'),
    streamingGrid: document.getElementById('streaming-grid'),
    autoScroll: document.getElementById('auto-scroll')
};

// Initialize the application
async function init() {
    // Setup event listeners
    setupEventListeners();

    // Initialize dark mode
    initTheme();

    // Load available models
    await loadAvailableModels();

    // Load benchmark history
    await loadBenchmarkHistory();
}

// Set up all event listeners
function setupEventListeners() {
    // Run benchmark button
    elements.runBenchmarkBtn.addEventListener('click', runBenchmark);

    // Tab switching
    elements.tabButtons.forEach(button => {
        button.addEventListener('click', () => {
            const tabName = button.dataset.tab;
            switchTab(tabName);
        });
    });

    // Refresh history button
    elements.refreshHistoryBtn.addEventListener('click', loadBenchmarkHistory);

    // Enter key in prompt input
    elements.promptInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && e.ctrlKey) {
            runBenchmark();
        }
    });

    // Theme toggle
    elements.themeToggle.addEventListener('click', toggleTheme);
}

// Initialize theme based on user preference
function initTheme() {
    if (state.darkMode) {
        document.documentElement.setAttribute('data-theme', 'dark');
        const icon = elements.themeToggle.querySelector('i');
        if (icon) {
            icon.setAttribute('data-feather', 'sun');
            feather.replace();
        }
    } else {
        document.documentElement.setAttribute('data-theme', 'light');
        const icon = elements.themeToggle.querySelector('i');
        if (icon) {
            icon.setAttribute('data-feather', 'moon');
            feather.replace();
        }
    }
}

// Toggle between light and dark themes
function toggleTheme() {
    state.darkMode = !state.darkMode;

    if (state.darkMode) {
        document.documentElement.setAttribute('data-theme', 'dark');
        localStorage.setItem('darkMode', 'enabled');

        const icon = elements.themeToggle.querySelector('i');
        if (icon) {
            icon.setAttribute('data-feather', 'sun');
            feather.replace();
        }
    } else {
        document.documentElement.setAttribute('data-theme', 'light');
        localStorage.setItem('darkMode', 'disabled');

        const icon = elements.themeToggle.querySelector('i');
        if (icon) {
            icon.setAttribute('data-feather', 'moon');
            feather.replace();
        }
    }

    // Update charts with new theme
    if (state.currentBenchmark) {
        createCharts(state.currentBenchmark.results);
    }
}

// Switch between tabs in the results section
function switchTab(tabName) {
    // Update active button
    elements.tabButtons.forEach(btn => {
        btn.classList.toggle('active', btn.dataset.tab === tabName);
    });

    // Update active pane
    elements.tabPanes.forEach(pane => {
        const isActive = pane.id === `${tabName}-tab`;
        pane.classList.toggle('active', isActive);
    });
}

// Load available models from the API
async function loadAvailableModels() {
    try {
        const response = await fetch('/api/benchmark/models');
        if (!response.ok) {
            throw new Error('Failed to load models');
        }

        const data = await response.json();
        state.models = data.models || [];

        // Render model selection checkboxes
        renderModelSelection();
    } catch (error) {
        console.error('Error loading models:', error);
        elements.modelSelection.innerHTML = `
            <div class="error-message">Failed to load models: ${error.message}</div>
            <div>Using default models instead.</div>
        `;
    }
}

// Render model selection checkboxes
function renderModelSelection() {
    if (state.models.length === 0) {
        elements.modelSelection.innerHTML = `
            <div>No models available. Please make sure Ollama is running.</div>
        `;
        return;
    }

    // Clear the container
    elements.modelSelection.innerHTML = '';

    // Add a checkbox for each model
    state.models.forEach(model => {
        const isSelected = state.selectedModels.includes(model);
        const checkbox = document.createElement('label');
        checkbox.className = `model-checkbox ${isSelected ? 'selected' : ''}`;
        checkbox.innerHTML = `
            <input type="checkbox" value="${model}" ${isSelected ? 'checked' : ''}>
            ${model}
        `;

        // Add event listener to update selected models
        const input = checkbox.querySelector('input');
        input.addEventListener('change', () => {
            if (input.checked) {
                state.selectedModels.push(model);
                checkbox.classList.add('selected');
            } else {
                state.selectedModels = state.selectedModels.filter(m => m !== model);
                checkbox.classList.remove('selected');
            }
        });

        elements.modelSelection.appendChild(checkbox);
    });
}

// Run a benchmark with the current prompt and selected models
async function runBenchmark() {
    try {
        const prompt = elements.promptInput.value.trim();

        if (!prompt) {
            showAlert("Please enter a prompt", "error");
            return;
        }

        if (state.selectedModels.length === 0) {
            showAlert("Please select at least one model", "error");
            return;
        }

        // Show loading overlay
        elements.loadingOverlay.classList.remove('hidden');

        // Initialize benchmark progress and logs
        state.benchmarkProgress = 0;
        state.benchmarkLogs = [];
        updateProgressBar(0);
        addLog('Initializing benchmark...', 'info');

        // Initialize streaming interface
        initStreaming(state.selectedModels);

        // Log selected models
        addLog(`Selected models: ${state.selectedModels.join(', ')}`, 'info');
        addLog(`Processing prompt: "${prompt.substring(0, 40)}${prompt.length > 40 ? '...' : ''}"`, 'info');

        updateProgressBar(20);

        // Simulate streaming responses with our current API
        // In a real implementation, we would use Server-Sent Events (EventSource) or WebSockets

        try {
            addLog('Sending request to server...', 'info');

            const response = await fetch('/api/benchmark/run', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    prompt: prompt,
                    models: state.selectedModels
                })
            });

            if (!response.ok) {
                const errorText = await response.text();
                addLog(`Server error: ${response.status} ${errorText}`, 'error');

                // Mark all models as error
                state.selectedModels.forEach(model => {
                    markModelError(model);
                });

                updateProgressBar(100);
                setTimeout(() => {
                    elements.loadingOverlay.classList.add('hidden');
                    showAlert(`Error: ${errorText}`, "error");
                }, 1000);
                return;
            }

            addLog('Request successful, simulating streaming responses...', 'success');
            updateProgressBar(30);

            // Get response data
            const data = await response.json();

            // Simulate streaming for each model with artificial delays
            const streamingPromises = state.selectedModels.map(model => {
                return simulateModelStreaming(model, data[model]);
            });

            // Wait for all streaming to complete
            await Promise.all(streamingPromises);

            // Process final results
            updateProgressBar(100);
            addLog('All models completed, preparing results...', 'success');

            // Short delay before showing results
            setTimeout(() => {
                // Get results from streaming module
                const results = getStreamingResults();

                // Update state with benchmark results
                state.currentBenchmark = results;

                // Display results
                displayBenchmarkResults(results);

                // Hide loading overlay
                elements.loadingOverlay.classList.add('hidden');

                // Refresh history after running a new benchmark
                loadBenchmarkHistory();
            }, 1000);

        } catch (error) {
            addLog(`Error processing benchmark: ${error.message}`, 'error');
            console.error('Error:', error);

            // Mark all models as error
            state.selectedModels.forEach(model => {
                markModelError(model);
            });

            updateProgressBar(100);
            setTimeout(() => {
                elements.loadingOverlay.classList.add('hidden');
                showAlert("An unexpected error occurred. Please try again.", "error");
            }, 1000);
        }
    } catch (error) {
        addLog(`Unexpected error: ${error.message}`, 'error');
        console.error("Error running benchmark:", error);
        updateProgressBar(100);
        setTimeout(() => {
            elements.loadingOverlay.classList.add('hidden');
            showAlert("An unexpected error occurred. Please try again.", "error");
        }, 1000);
    }
}

/**
 * Simulate streaming for a model (temporary until we have real streaming API)
 * @param {string} model - The model name
 * @param {object} modelData - The model data from the response
 */
async function simulateModelStreaming(model, modelData) {
    if (!modelData) {
        markModelError(model);
        return;
    }

    // Get response and timing data
    const response = modelData.response || "";
    const totalTime = modelData.total_time || 10;
    const tokens = modelData.total_tokens || 100;

    // Calculate chunk size and delay
    const numChunks = Math.min(50, Math.floor(response.length / 10) || 1);
    const chunkSize = Math.ceil(response.length / numChunks);
    const chunkDelay = totalTime * 1000 / numChunks;

    // Mark as started
    markModelStarted(model);

    // Simulate first token time delay
    await new Promise(resolve => setTimeout(resolve, modelData.first_token_time * 1000 || 500));

    // Stream chunks with delay
    for (let i = 0; i < numChunks; i++) {
        const start = i * chunkSize;
        const end = Math.min(start + chunkSize, response.length);
        const chunk = response.substring(start, end);

        // Add chunk to model's response
        addChunk(model, chunk);

        if (i < numChunks - 1) {
            await new Promise(resolve => setTimeout(resolve, chunkDelay));
        }
    }

    // Mark as complete
    markModelComplete(model, modelData);
}

// Display benchmark results in the UI
function displayBenchmarkResults(data) {
    // Show the results card
    elements.benchmarkResults.classList.remove('hidden');

    // Display the prompt
    elements.resultPrompt.textContent = data.prompt;

    // Display timestamp
    const timestamp = new Date(data.timestamp);
    elements.resultTimestamp.textContent = `Run at ${timestamp.toLocaleString()}`;

    // Display model responses
    displayModelResponses(data.results);

    // Display performance metrics
    displayPerformanceMetrics(data.results);

    // Display system info
    displaySystemInfo(data.system_info);

    // Create charts
    createCharts(data.results);

    // Switch to performance tab
    switchTab('performance');

    // Scroll to results
    elements.benchmarkResults.scrollIntoView({ behavior: 'smooth' });
}

// Display model responses in the UI
function displayModelResponses(results) {
    elements.modelResponses.innerHTML = '';

    results.forEach(result => {
        const responseDiv = document.createElement('div');
        responseDiv.className = 'model-response';
        responseDiv.innerHTML = `
            <div class="model-name">
                ${result.model_name}
                <span>${result.total_tokens} tokens in ${result.total_time.toFixed(2)}s</span>
            </div>
            <div class="response-text">${escapeHtml(result.response)}</div>
        `;

        elements.modelResponses.appendChild(responseDiv);
    });
}

// Display performance metrics
function displayPerformanceMetrics(results) {
    const metricsGrid = document.getElementById('metrics-grid');
    metricsGrid.innerHTML = '';

    // Advanced metrics calculations
    let fastestModel = null;
    let highestThroughputModel = null;
    let maxTPS = 0;
    let minResponseTime = Infinity;
    let longestResponse = 0;
    let mostTokens = 0;
    let throughputScores = {};

    // First pass - gather data for comparisons
    Object.entries(results).forEach(([model, data]) => {
        // Calculate statistics
        const totalTime = parseFloat(data.total_time || 0);
        const totalTokens = parseInt(data.total_tokens || 0);
        const tokensPerSecond = parseFloat(data.tokens_per_second || 0);
        const responseLength = data.response ? data.response.length : 0;

        // Track maximum values for comparison
        if (totalTime > 0 && totalTime < minResponseTime) {
            minResponseTime = totalTime;
            fastestModel = model;
        }

        if (tokensPerSecond > maxTPS) {
            maxTPS = tokensPerSecond;
            highestThroughputModel = model;
        }

        if (totalTokens > mostTokens) {
            mostTokens = totalTokens;
        }

        if (responseLength > longestResponse) {
            longestResponse = responseLength;
        }

        // Calculate throughput score (tokens per second × tokens generated)
        // This rewards both speed and substantial output
        const throughputScore = tokensPerSecond * totalTokens / 100;
        throughputScores[model] = throughputScore;
    });

    // Second pass - create metric cards with comparative data
    Object.entries(results).forEach(([model, data]) => {
        // Parse metrics with fallbacks for missing data
        const totalTime = parseFloat(data.total_time || 0).toFixed(2);
        const firstTokenTime = data.first_token_time ? parseFloat(data.first_token_time).toFixed(2) : 'N/A';
        const tokensPerSecond = parseFloat(data.tokens_per_second || 0).toFixed(2);
        const totalTokens = parseInt(data.total_tokens || 0);
        const responseLength = data.response ? data.response.length : 0;
        const wordsCount = data.response ? data.response.split(/\s+/).length : 0;

        // Calculate comparative metrics
        const speedComparedToFastest = minResponseTime > 0 ?
            ((parseFloat(totalTime) / minResponseTime) * 100 - 100).toFixed(1) : 0;

        const throughputComparedToHighest = maxTPS > 0 ?
            ((parseFloat(tokensPerSecond) / maxTPS) * 100).toFixed(1) : 0;

        const responsePercentOfLongest = longestResponse > 0 ?
            ((responseLength / longestResponse) * 100).toFixed(1) : 0;

        const tokenPercentOfMost = mostTokens > 0 ?
            ((totalTokens / mostTokens) * 100).toFixed(1) : 0;

        // Calculate words per second
        const wordsPerSecond = parseFloat(totalTime) > 0 ?
            (wordsCount / parseFloat(totalTime)).toFixed(2) : 0;

        // Calculate characters per second
        const charsPerSecond = parseFloat(totalTime) > 0 ?
            (responseLength / parseFloat(totalTime)).toFixed(2) : 0;

        // Calculate throughput efficiency ratio (higher is better)
        // This balances speed with output quality
        const throughputScore = throughputScores[model] || 0;
        const relativeEfficiency = Object.values(throughputScores).length > 0 ?
            (throughputScore / Math.max(...Object.values(throughputScores)) * 100).toFixed(1) : 0;

        // Create the model metric card
        const metricCard = document.createElement('div');
        metricCard.className = 'metric-card';

        // Apply special styling for highest performing models
        if (model === fastestModel) {
            metricCard.classList.add('fastest-model');
        }
        if (model === highestThroughputModel) {
            metricCard.classList.add('highest-throughput');
        }

        metricCard.innerHTML = `
            <h3 class="model-name">${model}</h3>

            <div class="metrics-section">
                <h4>Time Metrics</h4>
                <div class="metric">
                    <div class="metric-title">Total Time</div>
                    <div class="metric-value">${totalTime}</div>
                    <div class="metric-unit">s</div>
                </div>
                <div class="metric">
                    <div class="metric-title">First Token</div>
                    <div class="metric-value">${firstTokenTime}</div>
                    <div class="metric-unit">s</div>
                </div>
                <div class="metric ${speedComparedToFastest <= 0 ? 'best-metric' : ''}">
                    <div class="metric-title">vs Fastest</div>
                    <div class="metric-value">${speedComparedToFastest <= 0 ? 'Fastest' : '+' + speedComparedToFastest + '%'}</div>
                    <div class="metric-unit">slower</div>
                </div>
            </div>

            <div class="metrics-section">
                <h4>Throughput Metrics</h4>
                <div class="metric ${model === highestThroughputModel ? 'best-metric' : ''}">
                    <div class="metric-title">Tokens/sec</div>
                    <div class="metric-value">${tokensPerSecond}</div>
                    <div class="metric-unit">t/s</div>
                </div>
                <div class="metric">
                    <div class="metric-title">Words/sec</div>
                    <div class="metric-value">${wordsPerSecond}</div>
                    <div class="metric-unit">w/s</div>
                </div>
                <div class="metric">
                    <div class="metric-title">Chars/sec</div>
                    <div class="metric-value">${charsPerSecond}</div>
                    <div class="metric-unit">c/s</div>
                </div>
            </div>

            <div class="metrics-section">
                <h4>Output Metrics</h4>
                <div class="metric">
                    <div class="metric-title">Total Tokens</div>
                    <div class="metric-value">${totalTokens}</div>
                    <div class="metric-unit">tokens</div>
                </div>
                <div class="metric">
                    <div class="metric-title">Response Length</div>
                    <div class="metric-value">${responseLength}</div>
                    <div class="metric-unit">chars</div>
                </div>
                <div class="metric">
                    <div class="metric-title">Word Count</div>
                    <div class="metric-value">${wordsCount}</div>
                    <div class="metric-unit">words</div>
                </div>
            </div>

            <div class="metrics-section">
                <h4>Comparative Analysis</h4>
                <div class="metric">
                    <div class="metric-title">Throughput Rating</div>
                    <div class="metric-value">${throughputComparedToHighest}</div>
                    <div class="metric-unit">% of best</div>
                </div>
                <div class="metric">
                    <div class="metric-title">Response Size</div>
                    <div class="metric-value">${responsePercentOfLongest}</div>
                    <div class="metric-unit">% of largest</div>
                </div>
                <div class="metric">
                    <div class="metric-title">Efficiency Score</div>
                    <div class="metric-value">${relativeEfficiency}</div>
                    <div class="metric-unit">/ 100</div>
                </div>
            </div>
        `;

        metricsGrid.appendChild(metricCard);
    });

    // Add a summary card with comparison data
    const summaryCard = document.createElement('div');
    summaryCard.className = 'metric-card summary-card';
    summaryCard.innerHTML = `
        <h3>Performance Summary</h3>
        <div class="summary-metrics">
            <div class="summary-item">
                <div class="summary-label">Fastest Model:</div>
                <div class="summary-value">${fastestModel || 'N/A'}</div>
            </div>
            <div class="summary-item">
                <div class="summary-label">Highest Throughput:</div>
                <div class="summary-value">${highestThroughputModel || 'N/A'}</div>
            </div>
            <div class="summary-item">
                <div class="summary-label">Throughput Range:</div>
                <div class="summary-value">0 - ${maxTPS.toFixed(2)} tokens/sec</div>
            </div>
            <div class="summary-item">
                <div class="summary-label">Response Time Range:</div>
                <div class="summary-value">${minResponseTime.toFixed(2)} - ${Object.values(results).reduce((max, data) => {
                    const time = parseFloat(data.total_time || 0);
                    return time > max ? time : max;
                }, 0).toFixed(2)} seconds</div>
            </div>
        </div>
    `;

    metricsGrid.appendChild(summaryCard);
}

// Display system information
function displaySystemInfo(systemInfo) {
    elements.systemInfo.innerHTML = `
        <div class="system-info-section">
            <h4>System</h4>
            <div class="info-grid">
                <div class="info-item">
                    <div class="info-title">Platform</div>
                    <div class="info-value">${systemInfo.platform}</div>
                </div>
                <div class="info-item">
                    <div class="info-title">Processor</div>
                    <div class="info-value">${systemInfo.processor}</div>
                </div>
                <div class="info-item">
                    <div class="info-title">Python Version</div>
                    <div class="info-value">${systemInfo.python_version}</div>
                </div>
            </div>
        </div>

        <div class="system-info-section">
            <h4>CPU</h4>
            <div class="info-grid">
                <div class="info-item">
                    <div class="info-title">Physical Cores</div>
                    <div class="info-value">${systemInfo.cpu.physical_cores}</div>
                </div>
                <div class="info-item">
                    <div class="info-title">Total Cores</div>
                    <div class="info-value">${systemInfo.cpu.total_cores}</div>
                </div>
                <div class="info-item">
                    <div class="info-title">Max Frequency</div>
                    <div class="info-value">${systemInfo.cpu.max_frequency?.toFixed(2) || 'N/A'} MHz</div>
                </div>
            </div>
        </div>

        <div class="system-info-section">
            <h4>Memory</h4>
            <div class="info-grid">
                <div class="info-item">
                    <div class="info-title">Total</div>
                    <div class="info-value">${systemInfo.memory.total.toFixed(2)} GB</div>
                </div>
                <div class="info-item">
                    <div class="info-title">Available</div>
                    <div class="info-value">${systemInfo.memory.available.toFixed(2)} GB</div>
                </div>
                <div class="info-item">
                    <div class="info-title">Used</div>
                    <div class="info-value">${systemInfo.memory.used.toFixed(2)} GB</div>
                </div>
            </div>
        </div>
    `;

    // Add GPU information if available
    if (systemInfo.gpu && systemInfo.gpu.length > 0) {
        const gpuSection = document.createElement('div');
        gpuSection.className = 'system-info-section';
        gpuSection.innerHTML = '<h4>GPU</h4>';

        const gpuGrid = document.createElement('div');
        gpuGrid.className = 'info-grid';

        systemInfo.gpu.forEach((gpu, index) => {
            const gpuItem = document.createElement('div');
            gpuItem.className = 'info-item';
            gpuItem.innerHTML = `
                <div class="info-title">GPU ${index + 1}</div>
                <div class="info-value">${gpu.name}</div>
                <div class="info-subtitle">Memory: ${gpu.memory_total} MB</div>
                <div class="info-subtitle">Temp: ${gpu.temperature}°C</div>
            `;
            gpuGrid.appendChild(gpuItem);
        });

        gpuSection.appendChild(gpuGrid);
        elements.systemInfo.appendChild(gpuSection);
    }
}

// Create performance charts
function createCharts(results) {
    const models = Object.keys(results);
    const totalTimes = models.map(model => parseFloat(results[model].total_time || 0));
    const firstTokenTimes = models.map(model => {
        return results[model].first_token_time ? parseFloat(results[model].first_token_time) : 0;
    });
    const tokensPerSecond = models.map(model => parseFloat(results[model].tokens_per_second || 0));
    const totalTokens = models.map(model => parseInt(results[model].total_tokens || 0));

    // Calculate words per second for each model
    const wordsPerSecond = models.map(model => {
        const response = results[model].response || '';
        const wordCount = response.split(/\s+/).length;
        const totalTime = parseFloat(results[model].total_time || 0);
        return totalTime > 0 ? (wordCount / totalTime) : 0;
    });

    // Calculate efficiency score (tokens/sec * response quality)
    const efficiencyScores = models.map(model => {
        const tps = parseFloat(results[model].tokens_per_second || 0);
        const tokens = parseInt(results[model].total_tokens || 0);
        return (tps * tokens / 100);
    });

    // Response times chart (existing)
    const timeCtx = document.getElementById('time-chart').getContext('2d');
    if (state.charts.timeChart) {
        state.charts.timeChart.destroy();
    }

    state.charts.timeChart = new Chart(timeCtx, {
        type: 'bar',
        data: {
            labels: models,
            datasets: [
                {
                    label: 'Total Time (s)',
                    data: totalTimes,
                    backgroundColor: 'rgba(59, 130, 246, 0.6)',
                    borderColor: 'rgb(59, 130, 246)',
                    borderWidth: 1
                },
                {
                    label: 'First Token Time (s)',
                    data: firstTokenTimes,
                    backgroundColor: 'rgba(16, 185, 129, 0.6)',
                    borderColor: 'rgb(16, 185, 129)',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Seconds'
                    },
                    grid: {
                        color: state.darkMode ? 'rgba(255, 255, 255, 0.1)' : 'rgba(0, 0, 0, 0.1)'
                    },
                    ticks: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                },
                x: {
                    grid: {
                        color: state.darkMode ? 'rgba(255, 255, 255, 0.1)' : 'rgba(0, 0, 0, 0.1)'
                    },
                    ticks: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                }
            },
            plugins: {
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const value = context.raw.toFixed(2);
                            return `${context.dataset.label}: ${value}s`;
                        }
                    }
                },
                legend: {
                    labels: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                }
            }
        }
    });

    // Tokens per second chart (existing)
    const tokensCtx = document.getElementById('tokens-chart').getContext('2d');
    if (state.charts.tokensChart) {
        state.charts.tokensChart.destroy();
    }

    state.charts.tokensChart = new Chart(tokensCtx, {
        type: 'bar',
        data: {
            labels: models,
            datasets: [
                {
                    label: 'Tokens per Second',
                    data: tokensPerSecond,
                    backgroundColor: 'rgba(245, 158, 11, 0.6)',
                    borderColor: 'rgb(245, 158, 11)',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Tokens/Second'
                    },
                    grid: {
                        color: state.darkMode ? 'rgba(255, 255, 255, 0.1)' : 'rgba(0, 0, 0, 0.1)'
                    },
                    ticks: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                },
                x: {
                    grid: {
                        color: state.darkMode ? 'rgba(255, 255, 255, 0.1)' : 'rgba(0, 0, 0, 0.1)'
                    },
                    ticks: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                }
            },
            plugins: {
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const value = context.raw.toFixed(2);
                            return `${context.dataset.label}: ${value}`;
                        }
                    }
                },
                legend: {
                    labels: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                }
            }
        }
    });

    // Create a new chart for total tokens generated
    const outputCtx = document.getElementById('output-chart').getContext('2d');
    if (state.charts.outputChart) {
        state.charts.outputChart.destroy();
    }

    state.charts.outputChart = new Chart(outputCtx, {
        type: 'bar',
        data: {
            labels: models,
            datasets: [
                {
                    label: 'Total Tokens',
                    data: totalTokens,
                    backgroundColor: 'rgba(139, 92, 246, 0.6)',
                    borderColor: 'rgb(139, 92, 246)',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Tokens'
                    },
                    grid: {
                        color: state.darkMode ? 'rgba(255, 255, 255, 0.1)' : 'rgba(0, 0, 0, 0.1)'
                    },
                    ticks: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                },
                x: {
                    grid: {
                        color: state.darkMode ? 'rgba(255, 255, 255, 0.1)' : 'rgba(0, 0, 0, 0.1)'
                    },
                    ticks: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                }
            },
            plugins: {
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return `${context.dataset.label}: ${context.raw}`;
                        }
                    }
                },
                legend: {
                    labels: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                }
            }
        }
    });

    // Create a new chart for efficiency scores
    const efficiencyCtx = document.getElementById('efficiency-chart').getContext('2d');
    if (state.charts.efficiencyChart) {
        state.charts.efficiencyChart.destroy();
    }

    state.charts.efficiencyChart = new Chart(efficiencyCtx, {
        type: 'bar',
        data: {
            labels: models,
            datasets: [
                {
                    label: 'Efficiency Score',
                    data: efficiencyScores,
                    backgroundColor: 'rgba(236, 72, 153, 0.6)',
                    borderColor: 'rgb(236, 72, 153)',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Score'
                    },
                    grid: {
                        color: state.darkMode ? 'rgba(255, 255, 255, 0.1)' : 'rgba(0, 0, 0, 0.1)'
                    },
                    ticks: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                },
                x: {
                    grid: {
                        color: state.darkMode ? 'rgba(255, 255, 255, 0.1)' : 'rgba(0, 0, 0, 0.1)'
                    },
                    ticks: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                }
            },
            plugins: {
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const value = context.raw.toFixed(2);
                            return `${context.dataset.label}: ${value}`;
                        },
                        afterLabel: function(context) {
                            const modelIndex = context.dataIndex;
                            const model = models[modelIndex];
                            const tps = tokensPerSecond[modelIndex].toFixed(2);
                            const tokens = totalTokens[modelIndex];
                            return `Calculated from: ${tps} t/s × ${tokens} tokens ÷ 100`;
                        }
                    }
                },
                legend: {
                    labels: {
                        color: state.darkMode ? '#e2e8f0' : '#1e293b'
                    }
                }
            }
        }
    });
}

// Load benchmark history from the API
async function loadBenchmarkHistory() {
    try {
        elements.historyList.innerHTML = '<div class="loading-history">Loading history...</div>';

        const response = await fetch('/api/benchmark/history');
        if (!response.ok) {
            throw new Error('Failed to load history');
        }

        const history = await response.json();

        // Render history items
        renderBenchmarkHistory(history);
    } catch (error) {
        console.error('Error loading history:', error);
        elements.historyList.innerHTML = `
            <div class="error-message">Failed to load history: ${error.message}</div>
        `;
    }
}

// Render benchmark history items
function renderBenchmarkHistory(history) {
    if (history.length === 0) {
        elements.historyList.innerHTML = '<div>No benchmark history available.</div>';
        return;
    }

    // Clear the container
    elements.historyList.innerHTML = '';

    // Add history items
    history.forEach(item => {
        const historyItem = document.createElement('div');
        historyItem.className = 'history-item';

        // Format timestamp
        const timestamp = new Date(item.timestamp);

        // Get model names
        const modelNames = item.results.map(r => r.model_name);

        // Create model tags
        const modelTags = modelNames.map(model =>
            `<span class="history-model-tag">${model}</span>`
        ).join('');

        // Create history item HTML
        historyItem.innerHTML = `
            <div class="history-time">${timestamp.toLocaleString()}</div>
            <div class="history-prompt">${truncateText(item.prompt, 100)}</div>
            <div class="history-models">${modelTags}</div>
        `;

        // Add click handler to load this benchmark result
        historyItem.addEventListener('click', () => {
            state.currentBenchmark = item;
            displayBenchmarkResults(item);
        });

        elements.historyList.appendChild(historyItem);
    });
}

// Helper function to truncate text with ellipsis
function truncateText(text, maxLength) {
    if (text.length <= maxLength) return text;
    return text.substring(0, maxLength) + '...';
}

// Helper function to escape HTML to prevent XSS
function escapeHtml(unsafe) {
    return unsafe
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

/**
 * Update the progress bar for benchmark
 * @param {number} percent - The percentage to set (0-100)
 */
function updateProgressBar(percent) {
    state.benchmarkProgress = percent;
    if (elements.progressBar) {
        elements.progressBar.style.width = `${percent}%`;
    }
    if (elements.progressText) {
        elements.progressText.textContent = `${Math.round(percent)}%`;
    }
}

/**
 * Add a log entry to the benchmark log display
 * @param {string} message - The log message
 * @param {string} type - The log type (info, success, warning, error)
 */
function addLog(message, type = 'info') {
    if (!elements.logContent) return;

    const logEntry = document.createElement('div');
    logEntry.className = `log-entry ${type}`;

    // Create timestamp
    const timestamp = new Date().toTimeString().split(' ')[0];
    logEntry.textContent = `[${timestamp}] ${message}`;

    // Add to state
    state.benchmarkLogs.push({
        message,
        type,
        timestamp
    });

    // Add to DOM
    elements.logContent.appendChild(logEntry);

    // Scroll to bottom
    elements.logContent.scrollTop = elements.logContent.scrollHeight;
}

// Initialize the app when the DOM is loaded
document.addEventListener('DOMContentLoaded', init);