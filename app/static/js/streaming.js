/**
 * Streaming response functionality for Ollama Benchmark
 */

// State for streaming responses
const streamingState = {
    responses: {},      // Responses for each model
    complete: {},       // Whether each model has completed
    timers: {},         // Timers for each model
    activeStreams: 0,   // Number of active streams
    results: {}         // Final results for each model
};

// DOM elements
const streamingElements = {
    grid: document.getElementById('streaming-grid'),
    autoScroll: document.getElementById('auto-scroll')
};

/**
 * Initialize streaming for selected models
 * @param {Array} models - Array of model names
 */
function initStreaming(models) {
    // Reset state
    streamingState.responses = {};
    streamingState.complete = {};
    streamingState.timers = {};
    streamingState.activeStreams = 0;
    streamingState.results = {};

    // Clear grid
    streamingElements.grid.innerHTML = '';

    // Create containers for each model
    models.forEach(model => {
        createStreamingContainer(model);
        streamingState.responses[model] = '';
        streamingState.complete[model] = false;
        streamingState.activeStreams++;
    });
}

/**
 * Create a streaming container for a model
 * @param {string} model - The model name
 */
function createStreamingContainer(model) {
    const container = document.createElement('div');
    container.className = 'streaming-container';
    container.id = `stream-${model}`;

    container.innerHTML = `
        <div class="streaming-header">
            <div class="streaming-model-name">${model}</div>
            <div class="streaming-stats">
                <div class="time-stat">Time: <span id="time-${model}">0.0s</span></div>
                <div class="token-stat">Tokens: <span id="tokens-${model}">0</span></div>
            </div>
        </div>
        <div class="streaming-content" id="content-${model}"></div>
        <div class="streaming-footer">
            <div class="streaming-status status-generating" id="status-${model}">Initializing...</div>
            <div class="streaming-tokens" id="tps-${model}">0.0 t/s</div>
        </div>
    `;

    streamingElements.grid.appendChild(container);

    // Start timer for this model
    startStreamTimer(model);
}

/**
 * Start a timer for tracking model response time
 * @param {string} model - The model name
 */
function startStreamTimer(model) {
    const timeEl = document.getElementById(`time-${model}`);
    const statusEl = document.getElementById(`status-${model}`);

    let startTime = Date.now();
    let elapsedTime = 0;
    let tokens = 0;

    statusEl.textContent = 'Waiting for response...';

    streamingState.timers[model] = setInterval(() => {
        if (!streamingState.complete[model]) {
            elapsedTime = (Date.now() - startTime) / 1000;
            timeEl.textContent = `${elapsedTime.toFixed(1)}s`;

            // Update tokens per second
            const tpsEl = document.getElementById(`tps-${model}`);
            const tokensEl = document.getElementById(`tokens-${model}`);
            tokens = countTokens(streamingState.responses[model]);
            tokensEl.textContent = tokens;

            if (elapsedTime > 0) {
                const tps = tokens / elapsedTime;
                tpsEl.textContent = `${tps.toFixed(1)} t/s`;
            }
        }
    }, 100);
}

/**
 * Count tokens in a string (approximation)
 * @param {string} text - Text to count tokens in
 * @returns {number} - Approximate token count
 */
function countTokens(text) {
    if (!text) return 0;
    // Very simple approximation - count words and add 20% for punctuation, etc.
    return Math.ceil(text.split(/\s+/).length * 1.2);
}

/**
 * Add a chunk to a model's response
 * @param {string} model - Model name
 * @param {string} chunk - Text chunk
 */
function addChunk(model, chunk) {
    const contentEl = document.getElementById(`content-${model}`);

    // Add chunk to response
    streamingState.responses[model] += chunk;

    // Update UI
    if (contentEl) {
        contentEl.textContent = streamingState.responses[model];

        // Add blinking cursor at the end
        const cursor = document.createElement('span');
        cursor.className = 'cursor-blink';
        contentEl.appendChild(cursor);

        // Auto-scroll if enabled
        if (streamingElements.autoScroll.checked) {
            contentEl.scrollTop = contentEl.scrollHeight;
        }
    }
}

/**
 * Mark a model as started
 * @param {string} model - Model name
 */
function markModelStarted(model) {
    const statusEl = document.getElementById(`status-${model}`);

    if (statusEl) {
        statusEl.textContent = 'Generating...';
        statusEl.className = 'streaming-status status-generating';
    }
}

/**
 * Mark a model as complete
 * @param {string} model - Model name
 * @param {Object} data - Completion data
 */
function markModelComplete(model, data) {
    // Mark as complete
    streamingState.complete[model] = true;
    streamingState.activeStreams--;

    // Store results
    streamingState.results[model] = data;

    // Clear timer
    clearInterval(streamingState.timers[model]);

    // Update UI elements
    const statusEl = document.getElementById(`status-${model}`);
    const contentEl = document.getElementById(`content-${model}`);
    const timeEl = document.getElementById(`time-${model}`);
    const tokensEl = document.getElementById(`tokens-${model}`);
    const tpsEl = document.getElementById(`tps-${model}`);

    // Update stats
    timeEl.textContent = `${data.total_time.toFixed(1)}s`;
    tokensEl.textContent = data.total_tokens;
    tpsEl.textContent = `${data.tokens_per_second.toFixed(1)} t/s`;

    if (statusEl) {
        statusEl.textContent = 'Complete';
        statusEl.className = 'streaming-status status-complete';
    }

    if (contentEl) {
        // Remove cursor
        const cursor = contentEl.querySelector('.cursor-blink');
        if (cursor) cursor.remove();

        // Ensure content is final
        contentEl.textContent = data.response;
    }
}

/**
 * Mark a model as errored
 * @param {string} model - Model name
 */
function markModelError(model) {
    const statusEl = document.getElementById(`status-${model}`);

    // Clear timer
    clearInterval(streamingState.timers[model]);

    if (statusEl) {
        statusEl.textContent = 'Error';
        statusEl.className = 'streaming-status status-error';
    }
}

/**
 * Check if all streams are complete
 * @returns {boolean} - Whether all streams are complete
 */
function allStreamsComplete() {
    return streamingState.activeStreams === 0;
}

/**
 * Get the final results from all models
 * @returns {Object} - Results object
 */
function getStreamingResults() {
    return streamingState.results;
}