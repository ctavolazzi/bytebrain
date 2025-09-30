/*
This file contains all the modifications we need to make to app.js
We will implement these functions in the original file step by step
*/

// Modify the runBenchmark function to use the streaming functionality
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

// Function to simulate streaming responses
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