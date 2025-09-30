/**
 * Modern JavaScript for the ModelComparator web interface
 * Author: Claude 3.7 Sonnet
 */

document.addEventListener('DOMContentLoaded', function() {
    // Initialize the application
    initApp();

    // Add event listeners
    setupEventListeners();

    // Load initial data
    loadComparisonsList();

    // Add first model input if none exists
    if (document.getElementById('models-container') &&
        document.querySelectorAll('.model-input-group').length === 0) {
        addModelInput();
    }

    // Initialize theme
    initTheme();

    // Initialize components
    initModelInputs();
    initComparisonForm();
    initRecentComparisons();
    initThemeToggle();
    initPromptTemplates();
    initModelChips();
    initCharacterCounter();
});

/**
 * Initialize the application
 */
function initApp() {
    // Add animation class to cards
    document.querySelectorAll('.card').forEach((card, index) => {
        setTimeout(() => {
            card.style.opacity = '1';
            card.style.transform = 'translateY(0)';
        }, index * 100);
    });

    // Initialize tooltips if any
    if (typeof tippy !== 'undefined') {
        tippy('[data-tippy-content]');
    }

    // Add theme toggle button to header
    addThemeToggle();
}

/**
 * Initialize theme based on user preference
 */
function initTheme() {
    // Check for saved theme preference or use system preference
    const savedTheme = localStorage.getItem('theme');

    if (savedTheme === 'dark') {
        document.body.classList.add('dark-mode');
        document.documentElement.setAttribute('data-theme', 'dark');
    } else if (savedTheme === 'light') {
        document.body.classList.remove('dark-mode');
        document.documentElement.setAttribute('data-theme', 'light');
    } else {
        // Use system preference
        if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
            document.body.classList.add('dark-mode');
            document.documentElement.setAttribute('data-theme', 'dark');
            localStorage.setItem('theme', 'dark');
        } else {
            document.body.classList.remove('dark-mode');
            document.documentElement.setAttribute('data-theme', 'light');
            localStorage.setItem('theme', 'light');
        }
    }
}

/**
 * Add theme toggle button to header
 */
function addThemeToggle() {
    const nav = document.querySelector('nav');
    if (!nav) return;

    const themeToggle = document.createElement('button');
    themeToggle.className = 'theme-toggle';
    themeToggle.setAttribute('aria-label', 'Toggle dark mode');
    themeToggle.setAttribute('title', 'Toggle dark mode');
    themeToggle.innerHTML = `
        <svg class="sun" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="5"></circle>
            <line x1="12" y1="1" x2="12" y2="3"></line>
            <line x1="12" y1="21" x2="12" y2="23"></line>
            <line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line>
            <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line>
            <line x1="1" y1="12" x2="3" y2="12"></line>
            <line x1="21" y1="12" x2="23" y2="12"></line>
            <line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line>
            <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line>
        </svg>
        <svg class="moon" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
        </svg>
    `;

    themeToggle.addEventListener('click', toggleTheme);
    nav.appendChild(themeToggle);
}

/**
 * Toggle between light and dark themes
 */
function toggleTheme() {
    const isDarkMode = document.body.classList.contains('dark-mode');

    // Animate transition
    document.body.style.transition = 'background-color 0.3s ease, color 0.3s ease';
    document.querySelectorAll('.card, .button, input, textarea, .model-input-group')
        .forEach(el => el.style.transition = 'all 0.3s ease');

    if (isDarkMode) {
        // Switch to light mode
        document.body.classList.remove('dark-mode');
        document.documentElement.setAttribute('data-theme', 'light');
        localStorage.setItem('theme', 'light');
        showInfoToast('Light mode activated');
    } else {
        // Switch to dark mode
        document.body.classList.add('dark-mode');
        document.documentElement.setAttribute('data-theme', 'dark');
        localStorage.setItem('theme', 'dark');
        showInfoToast('Dark mode activated');
    }

    // Reset transitions after animation completes
    setTimeout(() => {
        document.body.style.transition = '';
        document.querySelectorAll('.card, .button, input, textarea, .model-input-group')
            .forEach(el => el.style.transition = '');
    }, 300);
}

/**
 * Setup all event listeners
 */
function setupEventListeners() {
    // Form submission
    const form = document.getElementById('comparison-form');
    if (form) {
        form.addEventListener('submit', submitComparisonForm);
    }

    // Add model button
    const addModelButton = document.getElementById('add-model');
    if (addModelButton) {
        addModelButton.addEventListener('click', addModelInput);
    }

    // Remove model buttons (for any that exist on page load)
    document.querySelectorAll('.remove-model').forEach(button => {
        button.addEventListener('click', function() {
            removeModelInput(this);
        });
    });

    // Dark mode media query listener
    if (window.matchMedia) {
        window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', e => {
            if (!localStorage.getItem('theme')) {
                if (e.matches) {
                    document.body.classList.add('dark-mode');
                    document.documentElement.setAttribute('data-theme', 'dark');
                } else {
                    document.body.classList.remove('dark-mode');
                    document.documentElement.setAttribute('data-theme', 'light');
                }
            }
        });
    }
}

/**
 * Fetch and display the list of comparisons
 */
function loadComparisonsList() {
    const container = document.getElementById('comparisons-list-container');
    if (!container) return;

    container.innerHTML = '<div class="loading">Loading recent comparisons...</div>';

    fetch('/api/comparisons')
        .then(response => {
            if (!response.ok) {
                throw new Error('Failed to load comparisons');
            }
            return response.json();
        })
        .then(data => {
            if (data.comparisons && data.comparisons.length > 0) {
                const ul = document.createElement('ul');
                ul.className = 'comparisons-list';

                data.comparisons.forEach((comparison, index) => {
                    const li = document.createElement('li');
                    li.style.opacity = '0';
                    li.style.transform = 'translateY(10px)';

                    const link = document.createElement('a');
                    link.href = `/comparison/${comparison.id}`;
                    link.textContent = comparison.prompt.substring(0, 100) +
                                       (comparison.prompt.length > 100 ? '...' : '');

                    const date = new Date(comparison.timestamp);
                    const formattedDate = new Intl.DateTimeFormat('en-US', {
                        year: 'numeric',
                        month: 'short',
                        day: 'numeric',
                        hour: '2-digit',
                        minute: '2-digit'
                    }).format(date);

                    const meta = document.createElement('div');
                    meta.className = 'comparison-meta';
                    meta.innerHTML = `
                        <span><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2" ry="2"></rect><line x1="16" y1="2" x2="16" y2="6"></line><line x1="8" y1="2" x2="8" y2="6"></line><line x1="3" y1="10" x2="21" y2="10"></line></svg> ${formattedDate}</span>
                        <span><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"></path><line x1="7" y1="7" x2="7.01" y2="7"></line></svg> ${comparison.models.join(', ')}</span>
                    `;

                    li.appendChild(link);
                    li.appendChild(meta);
                    ul.appendChild(li);

                    // Animate each item with a staggered delay
                    setTimeout(() => {
                        li.style.opacity = '1';
                        li.style.transform = 'translateY(0)';
                        li.style.transition = 'all 0.3s ease';
                    }, 50 * index);
                });

                container.innerHTML = '';
                container.appendChild(ul);
            } else {
                container.innerHTML = `
                    <div class="empty-state">
                        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1" stroke-linecap="round" stroke-linejoin="round">
                            <circle cx="12" cy="12" r="10"></circle>
                            <line x1="12" y1="8" x2="12" y2="12"></line>
                            <line x1="12" y1="16" x2="12.01" y2="16"></line>
                        </svg>
                        <p>No comparisons found.</p>
                        <p>Create a new comparison to get started.</p>
                    </div>
                `;
            }
        })
        .catch(error => {
            console.error('Error:', error);
            container.innerHTML = `
                <div class="error-message">
                    <p>Failed to load comparisons: ${error.message}</p>
                    <button class="button outline" onclick="loadComparisonsList()">Try Again</button>
                </div>
            `;
        });
}

/**
 * Handle comparison form submission
 */
function submitComparisonForm(event) {
    event.preventDefault();

    const topicInput = document.getElementById('topic');
    const modelInputs = document.querySelectorAll('.model-input');
    const submitButton = event.target.querySelector('button[type="submit"]');

    // Reset any previous errors
    document.querySelectorAll('.input-error').forEach(el => {
        el.classList.remove('input-error');
    });

    // Validate inputs
    let isValid = true;

    if (!topicInput.value.trim()) {
        topicInput.classList.add('input-error');
        showErrorToast('Please enter a topic or prompt.');
        isValid = false;
    }

    const models = [];
    modelInputs.forEach(input => {
        if (!input.value.trim()) {
            input.classList.add('input-error');
            isValid = false;
        } else {
            models.push(input.value.trim());
        }
    });

    if (models.length === 0) {
        showErrorToast('Please add at least one model.');
        isValid = false;
    }

    if (!isValid) return;

    // Show loading state
    const originalText = submitButton.textContent;
    submitButton.innerHTML = '<span class="spinner"></span> Running...';
    submitButton.disabled = true;

    // Submit the comparison
    fetch('/api/run_comparison', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            topic: topicInput.value.trim(),
            models: models
        })
    })
    .then(response => response.json())
    .then(data => {
        if (data.error) {
            throw new Error(data.error);
        }

        // Show success message
        showSuccessToast('Comparison started successfully!');

        // Redirect to the comparison page
        setTimeout(() => {
            window.location.href = `/comparison/${data.comparison_id}`;
        }, 500);
    })
    .catch(error => {
        console.error('Error running comparison:', error);
        showErrorToast('Error: ' + error.message);

        // Reset button state
        submitButton.textContent = originalText;
        submitButton.disabled = false;
    });
}

/**
 * Add a new model input field
 */
function addModelInput(value = '') {
    const container = document.getElementById('models-container');
    const newInput = document.createElement('div');
    newInput.className = 'model-input-group';
    newInput.style.opacity = '0';
    newInput.style.maxHeight = '0';
    newInput.style.overflow = 'hidden';

    newInput.innerHTML = `
        <input type="text" class="model-input" name="models[]" placeholder="Enter model name (e.g., gpt-4, claude-3-opus)" required value="${value}">
        <button type="button" class="remove-model" aria-label="Remove model"></button>
    `;

    container.appendChild(newInput);

    // Add focus to the new input
    const input = newInput.querySelector('input');

    // Add event listener to the new remove button
    newInput.querySelector('.remove-model').addEventListener('click', function() {
        removeModelInput(this);
    });

    // Animate the new input appearing
    setTimeout(() => {
        newInput.style.opacity = '1';
        newInput.style.maxHeight = '50px';
        newInput.style.overflow = 'visible';
        newInput.style.transition = 'all 0.3s ease';
        input.focus();
    }, 10);
}

/**
 * Remove a model input field
 */
function removeModelInput(button) {
    const container = document.getElementById('models-container');
    const inputGroup = button.closest('.model-input-group');

    // Don't remove if it's the last one
    if (container.querySelectorAll('.model-input-group').length <= 1) {
        showErrorToast('You need at least one model.');
        // Shake animation to indicate error
        inputGroup.classList.add('shake');
        setTimeout(() => {
            inputGroup.classList.remove('shake');
        }, 500);
        return;
    }

    // Animate removal
    inputGroup.style.opacity = '0';
    inputGroup.style.maxHeight = '0';
    inputGroup.style.overflow = 'hidden';
    inputGroup.style.marginBottom = '0';

    // Remove after animation completes
    setTimeout(() => {
        container.removeChild(inputGroup);
    }, 300);
}

/**
 * Show a toast notification
 */
function showToast(message, type = 'info') {
    // Create toast container if it doesn't exist
    let toastContainer = document.getElementById('toast-container');
    if (!toastContainer) {
        toastContainer = document.createElement('div');
        toastContainer.id = 'toast-container';
        document.body.appendChild(toastContainer);
    }

    // Create toast element
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;

    // Create icon based on type
    let icon = '';
    switch(type) {
        case 'success':
            icon = '<svg class="toast-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>';
            break;
        case 'error':
            icon = '<svg class="toast-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line></svg>';
            break;
        default:
            icon = '<svg class="toast-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line></svg>';
    }

    toast.innerHTML = `
        <div class="toast-content">
            ${icon} ${message}
        </div>
        <button class="toast-close" aria-label="Close">&times;</button>
    `;

    // Add close functionality
    toast.querySelector('.toast-close').addEventListener('click', () => {
        toast.classList.add('toast-hiding');
        setTimeout(() => {
            toastContainer.removeChild(toast);
        }, 300);
    });

    // Auto-remove after 5 seconds
    setTimeout(() => {
        if (toast.parentNode === toastContainer) {
            toast.classList.add('toast-hiding');
            setTimeout(() => {
                if (toast.parentNode === toastContainer) {
                    toastContainer.removeChild(toast);
                }
            }, 300);
        }
    }, 5000);

    // Add to container
    toastContainer.appendChild(toast);

    // Trigger animation
    setTimeout(() => {
        toast.classList.add('toast-visible');
    }, 10);
}

function showSuccessToast(message) {
    showToast(message, 'success');
}

function showErrorToast(message) {
    showToast(message, 'error');
}

function showInfoToast(message) {
    showToast(message, 'info');
}

// Add CSS for the toast notifications and other dynamic styles
if (!document.getElementById('dynamic-styles')) {
    const style = document.createElement('style');
    style.id = 'dynamic-styles';
    style.textContent = `
        #toast-container {
            position: fixed;
            bottom: 20px;
            right: 20px;
            z-index: 9999;
        }

        .toast {
            margin-top: 10px;
            min-width: 250px;
            max-width: 350px;
            background-color: var(--card-bg);
            color: var(--body-color);
            border-radius: var(--border-radius);
            box-shadow: var(--box-shadow-lg);
            display: flex;
            align-items: center;
            justify-content: space-between;
            overflow: hidden;
            transform: translateX(120%);
            transition: transform 0.3s ease;
        }

        .toast-visible {
            transform: translateX(0);
        }

        .toast-hiding {
            transform: translateX(120%);
        }

        .toast-content {
            padding: 12px 15px;
            flex: 1;
            display: flex;
            align-items: center;
        }

        .toast-icon {
            margin-right: 8px;
        }

        .toast-success {
            border-left: 4px solid var(--success-color);
        }

        .toast-error {
            border-left: 4px solid var(--danger-color);
        }

        .toast-info {
            border-left: 4px solid var(--primary-color);
        }

        .toast-close {
            background: none;
            border: none;
            color: var(--gray-600);
            cursor: pointer;
            font-size: 18px;
            padding: 10px 15px;
        }

        .toast-close:hover {
            color: var(--gray-900);
        }

        .input-error {
            border-color: var(--danger-color) !important;
            box-shadow: 0 0 0 3px rgba(239, 71, 111, 0.1) !important;
        }

        .shake {
            animation: shake 0.5s cubic-bezier(.36,.07,.19,.97) both;
        }

        @keyframes shake {
            0%, 100% { transform: translateX(0); }
            10%, 30%, 50%, 70%, 90% { transform: translateX(-5px); }
            20%, 40%, 60%, 80% { transform: translateX(5px); }
        }

        .spinner {
            display: inline-block;
            width: 16px;
            height: 16px;
            border: 2px solid rgba(255,255,255,0.3);
            border-radius: 50%;
            border-top-color: white;
            animation: spin 0.8s linear infinite;
            margin-right: 8px;
        }

        .empty-state {
            text-align: center;
            color: var(--empty-state-color);
        }

        .empty-state svg {
            margin-bottom: 1rem;
            stroke: var(--empty-state-color);
        }
    `;
    document.head.appendChild(style);
}

// Initialize components
function initModelInputs() {
    const addModelButton = document.getElementById('add-model');
    const modelsContainer = document.getElementById('models-container');

    if (!addModelButton || !modelsContainer) return;

    // Add at least one model input on page load if container is empty
    if (modelsContainer.children.length === 0) {
        addModelInput();
        addModelInput('claude-3-sonnet');
    }

    // Add another model input when the button is clicked
    addModelButton.addEventListener('click', () => {
        addModelInput();
    });
}

// Initialize comparison form submission
function initComparisonForm() {
    const form = document.getElementById('comparison-form');
    if (!form) return;

    form.addEventListener('submit', async function(e) {
        e.preventDefault();

        // Show loading state
        const submitButton = form.querySelector('button[type="submit"]');
        const originalButtonText = submitButton.innerHTML;
        submitButton.disabled = true;
        submitButton.innerHTML = `<span class="loading-dots">Running comparison</span>`;

        // Collect form data
        const formData = new FormData(form);
        const data = {
            topic: formData.get('topic'),
            models: Array.from(formData.getAll('models[]')).filter(model => model.trim() !== '')
        };

        // Add advanced options if they exist
        const temperature = formData.get('temperature');
        const maxTokens = formData.get('max_tokens');

        if (temperature) {
            data.temperature = parseFloat(temperature);
        }

        if (maxTokens) {
            data.max_tokens = parseInt(maxTokens);
        }

        // Check if we have at least one model
        if (data.models.length === 0) {
            showNotification('Please add at least one model for comparison', 'error');
            submitButton.disabled = false;
            submitButton.innerHTML = originalButtonText;
            return;
        }

        try {
            const response = await fetch('/api/run_comparison', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            if (response.ok) {
                // Redirect to comparison result page
                window.location.href = `/comparison/${result.comparison_id}`;
            } else {
                showNotification(result.error || 'Error running comparison', 'error');
            }
        } catch (error) {
            console.error('Error running comparison:', error);
            showNotification('Failed to run comparison. Please try again.', 'error');
        } finally {
            // Reset button state
            submitButton.disabled = false;
            submitButton.innerHTML = originalButtonText;
        }
    });
}

// Initialize recent comparisons list
function initRecentComparisons() {
    const container = document.getElementById('comparisons-list-container');
    if (!container) return;

    // Fetch recent comparisons
    fetch('/api/comparisons')
        .then(response => response.json())
        .then(data => {
            container.classList.remove('loading');

            if (data.comparisons.length === 0) {
                container.innerHTML = `
                    <div class="empty-state">
                        <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"></path>
                            <path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"></path>
                        </svg>
                        <p>No comparisons yet.<br>Create your first comparison!</p>
                    </div>
                `;
            } else {
                // Limit to 5 most recent
                const recentComparisons = data.comparisons.slice(0, 5);

                const list = document.createElement('ul');
                list.className = 'comparisons-list';

                recentComparisons.forEach(comparison => {
                    const item = document.createElement('li');

                    // Format date for display
                    const date = new Date(comparison.timestamp);
                    const formattedDate = new Intl.DateTimeFormat('en-US', {
                        month: 'short',
                        day: 'numeric',
                        hour: '2-digit',
                        minute: '2-digit'
                    }).format(date);

                    item.innerHTML = `
                        <a href="/comparison/${comparison.id}">
                            <div class="comparison-summary">
                                <h4>${truncateText(comparison.prompt, 60)}</h4>
                                <div class="comparison-meta">
                                    <span class="models-used">${comparison.models.join(', ')}</span>
                                    <span class="timestamp">${formattedDate}</span>
                                </div>
                            </div>
                        </a>
                    `;

                    list.appendChild(item);
                });

                container.innerHTML = '';
                container.appendChild(list);
            }
        })
        .catch(error => {
            console.error('Error fetching recent comparisons:', error);
            container.classList.remove('loading');
            container.innerHTML = `
                <div class="error-message">
                    <p>Failed to load recent comparisons</p>
                    <button class="button secondary" onclick="initRecentComparisons()">Try Again</button>
                </div>
            `;
        });
}

// Helper: Show notification
function showNotification(message, type = 'info') {
    // Check if notification container exists, create if not
    let notificationContainer = document.querySelector('.notification-container');

    if (!notificationContainer) {
        notificationContainer = document.createElement('div');
        notificationContainer.className = 'notification-container';
        document.body.appendChild(notificationContainer);
    }

    // Create notification element
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.textContent = message;

    // Add close button
    const closeButton = document.createElement('button');
    closeButton.className = 'notification-close';
    closeButton.innerHTML = '&times;';
    closeButton.setAttribute('aria-label', 'Close notification');
    closeButton.addEventListener('click', () => {
        notification.classList.add('notification-hiding');
        setTimeout(() => {
            notification.remove();
        }, 300);
    });

    notification.appendChild(closeButton);

    // Add to container
    notificationContainer.appendChild(notification);

    // Auto-remove after 5 seconds
    setTimeout(() => {
        if (notification.parentNode) {
            notification.classList.add('notification-hiding');
            setTimeout(() => {
                if (notification.parentNode) {
                    notification.remove();
                }
            }, 300);
        }
    }, 5000);
}

// Helper: Truncate text
function truncateText(text, maxLength) {
    if (!text) return '';
    return text.length > maxLength ? text.substring(0, maxLength) + '...' : text;
}

// Initialize prompt templates
function initPromptTemplates() {
    const templates = document.querySelectorAll('.template-chip');
    const promptTextarea = document.getElementById('topic');

    if (!templates.length || !promptTextarea) return;

    templates.forEach(template => {
        template.addEventListener('click', () => {
            // Insert template text at cursor position or append to end
            const templateText = template.dataset.template;

            if (typeof promptTextarea.selectionStart !== 'undefined') {
                const startPos = promptTextarea.selectionStart;
                const endPos = promptTextarea.selectionEnd;

                promptTextarea.value =
                    promptTextarea.value.substring(0, startPos) +
                    templateText +
                    promptTextarea.value.substring(endPos);

                // Place cursor after inserted template
                promptTextarea.selectionStart = startPos + templateText.length;
                promptTextarea.selectionEnd = startPos + templateText.length;
            } else {
                promptTextarea.value += templateText;
            }

            // Trigger input event to update character count
            promptTextarea.dispatchEvent(new Event('input'));

            // Focus the textarea
            promptTextarea.focus();
        });
    });
}

// Initialize model quick selection chips
function initModelChips() {
    const modelChips = document.querySelectorAll('.model-chip');
    if (!modelChips.length) return;

    modelChips.forEach(chip => {
        chip.addEventListener('click', () => {
            const modelName = chip.dataset.model;

            // Toggle active state
            chip.classList.toggle('active');

            if (chip.classList.contains('active')) {
                // Add this model to the comparison
                addModelInput(modelName);
            } else {
                // Remove this model from the comparison
                removeModelByName(modelName);
            }
        });
    });
}

// Remove model by name
function removeModelByName(modelName) {
    const modelInputs = document.querySelectorAll('.model-input');

    modelInputs.forEach(input => {
        if (input.value === modelName) {
            // Find the parent group and remove it
            const group = input.closest('.model-input-group');
            if (group) {
                group.remove();
            }
        }
    });
}

// Character counter for prompt textarea
function initCharacterCounter() {
    const promptTextarea = document.getElementById('topic');
    const charCount = document.getElementById('prompt-char-count');

    if (!promptTextarea || !charCount) return;

    // Update character count on load
    charCount.textContent = promptTextarea.value.length;

    // Update character count when typing
    promptTextarea.addEventListener('input', () => {
        charCount.textContent = promptTextarea.value.length;
    });
}