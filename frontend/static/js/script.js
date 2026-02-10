// Get DOM elements
const form = document.getElementById('meterForm');
const analyzeBtn = document.getElementById('analyzeBtn');
const btnText = document.getElementById('btnText');
const btnLoader = document.getElementById('btnLoader');
const resultDiv = document.getElementById('result');
const resultContent = document.getElementById('resultContent');
const errorDiv = document.getElementById('error');
const errorContent = document.getElementById('errorContent');
const refreshHistoryBtn = document.getElementById('refreshHistory');

// Header status elements
const backendStatus = document.getElementById('backendStatus');
const backendStatusDot = document.getElementById('backendStatusDot');
const backendStatusText = document.getElementById('backendStatusText');

// System page elements
const systemApiStatus = document.getElementById('systemApiStatus');
const systemModelsLoaded = document.getElementById('systemModelsLoaded');
const systemLastCheck = document.getElementById('systemLastCheck');

// History filter elements
const historyMeterFilter = document.getElementById('historyMeterFilter');
const clearHistoryFilterBtn = document.getElementById('clearHistoryFilter');
let historyData = [];

// Statistics elements
const totalReadingsEl = document.getElementById('totalReadings');
const tamperingCountEl = document.getElementById('tamperingCount');
const normalCountEl = document.getElementById('normalCount');
const tamperingPercentEl = document.getElementById('tamperingPercent');

// History elements
const historyLoading = document.getElementById('historyLoading');
const historyContent = document.getElementById('historyContent');
const historyTableBody = document.getElementById('historyTableBody');
const historyEmpty = document.getElementById('historyEmpty');

// API endpoints
const BASE_URL = 'http://localhost:5000';
const API_URL = `${BASE_URL}/predict`;
const HEALTH_URL = `${BASE_URL}/health`;
const STATS_URL = `${BASE_URL}/stats`;
const HISTORY_URL = `${BASE_URL}/history`;

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    checkBackendHealth();
    loadStatistics();
    loadHistory();

    // Enhance nav pills for smoother UX
    const navPills = document.querySelectorAll('.nav-pill[data-target]');
    navPills.forEach(pill => {
        pill.addEventListener('click', (e) => {
            const targetId = pill.getAttribute('data-target');
            const section = document.getElementById(targetId);
            if (section) {
                e.preventDefault();
                section.scrollIntoView({ behavior: 'smooth', block: 'start' });
                navPills.forEach(p => p.classList.remove('active'));
                pill.classList.add('active');
            }
        });
    });
});

// Refresh history button
if (refreshHistoryBtn) {
    refreshHistoryBtn.addEventListener('click', () => {
        loadHistory();
    });
}

// History filter handlers
if (historyMeterFilter) {
    historyMeterFilter.addEventListener('input', () => {
        renderHistoryTable();
    });
}

if (clearHistoryFilterBtn) {
    clearHistoryFilterBtn.addEventListener('click', () => {
        if (historyMeterFilter) {
            historyMeterFilter.value = '';
        }
        renderHistoryTable();
    });
}

// Form submission handler
if (form) form.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    // Hide previous results
    resultDiv.style.display = 'none';
    errorDiv.style.display = 'none';
    
    // Get form values
    const meterIdInput = document.getElementById('meter_id').value.trim();
    const voltageInput = document.getElementById('voltage').value.trim();
    const currentInput = document.getElementById('current').value.trim();
    const energyInput = document.getElementById('energy').value.trim();
    const hourInput = document.getElementById('hour').value.trim();
    
    // Check if fields are empty
    if (!voltageInput || !currentInput || !energyInput || !hourInput) {
        showError('Please fill in all required fields (Voltage, Current, Energy, and Hour).');
        return;
    }
    
    // Parse values
    const meterId = meterIdInput ? parseInt(meterIdInput) : 1;
    const voltage = parseFloat(voltageInput);
    const current = parseFloat(currentInput);
    const energy = parseFloat(energyInput);
    const hour = parseInt(hourInput);
    
    // Validate inputs are valid numbers
    if (isNaN(voltage) || isNaN(current) || isNaN(energy) || isNaN(hour)) {
        showError('Please enter valid numbers in all fields.');
        return;
    }
    
    // Validate hour range
    if (hour < 0 || hour > 23) {
        showError('Hour must be between 0 and 23.');
        return;
    }
    
    // Show loading state
    setLoading(true);
    
    try {
        // Make API request
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                meter_id: meterId,
                voltage: voltage,
                current: current,
                energy: energy,
                hour: hour
            })
        });
        
        // Parse response (even if status is not ok)
        const data = await response.json();
        
        // Check if response is ok
        if (!response.ok) {
            // Show backend error message if available
            if (data.error) {
                showError(data.error);
            } else {
                showError(`HTTP error! status: ${response.status}`);
            }
            return;
        }
        
        // Display result
        if (data.prediction) {
            let resultText = data.prediction;
            if (data.confidence) {
                resultText += ` (${data.confidence} confidence)`;
            }
            showResult(resultText);
            
            // Refresh statistics and history after successful prediction
            loadStatistics();
            setTimeout(() => loadHistory(), 500); // Small delay to ensure DB is updated
        } else if (data.error) {
            showError(data.error);
        } else {
            showError('Unexpected response from server.');
        }
        
    } catch (error) {
        console.error('Error:', error);
        
        // Check if it's a network error
        if (error.message.includes('Failed to fetch') || error.message.includes('NetworkError')) {
            showError('Unable to connect to the server. Please make sure the backend is running on http://localhost:5000');
        } else {
            showError(`Error: ${error.message}`);
        }
    } finally {
        // Hide loading state
        setLoading(false);
    }
});

// Function to show loading state
function setLoading(loading) {
    if (loading) {
        analyzeBtn.disabled = true;
        btnText.style.display = 'none';
        btnLoader.style.display = 'block';
    } else {
        analyzeBtn.disabled = false;
        btnText.style.display = 'block';
        btnLoader.style.display = 'none';
    }
}

// Function to show result
function showResult(prediction) {
    resultDiv.style.display = 'block';
    resultContent.textContent = prediction;
    
    // Add appropriate class based on result
    if (prediction.includes('Tampering Detected') || prediction.includes('🚨')) {
        resultDiv.className = 'result danger';
    } else {
        resultDiv.className = 'result success';
    }
}

// Function to show error
function showError(message) {
    errorDiv.style.display = 'block';
    errorContent.textContent = message;
}

// Load statistics
async function loadStatistics() {
    try {
        const response = await fetch(STATS_URL);
        if (!response.ok) return;
        
        const data = await response.json();
        
        if (totalReadingsEl) totalReadingsEl.textContent = data.total_readings || 0;
        if (tamperingCountEl) tamperingCountEl.textContent = data.tampering_detected || 0;
        if (normalCountEl) normalCountEl.textContent = data.normal_usage || 0;
        if (tamperingPercentEl) tamperingPercentEl.textContent = `${data.tampering_percentage || 0}%`;
    } catch (error) {
        console.error('Error loading statistics:', error);
    }
}

// Load history
async function loadHistory() {
    if (historyLoading) historyLoading.style.display = 'block';
    if (historyContent) historyContent.style.display = 'none';
    if (historyEmpty) historyEmpty.style.display = 'none';
    
    try {
        const response = await fetch(`${HISTORY_URL}?limit=10`);
        if (!response.ok) {
            if (historyLoading) historyLoading.style.display = 'none';
            if (historyEmpty) historyEmpty.style.display = 'block';
            return;
        }
        
        const data = await response.json();
        
        if (historyLoading) historyLoading.style.display = 'none';
        
        if (!data.history || data.history.length === 0) {
            if (historyEmpty) historyEmpty.style.display = 'block';
            return;
        }
        
        if (historyContent) historyContent.style.display = 'block';
        historyData = Array.isArray(data.history) ? data.history : [];
        renderHistoryTable();
    } catch (error) {
        console.error('Error loading history:', error);
        if (historyLoading) historyLoading.style.display = 'none';
        if (historyEmpty) historyEmpty.style.display = 'block';
    }
}

// Render history table with current filter
function renderHistoryTable() {
    if (!historyTableBody) return;

    historyTableBody.innerHTML = '';

    if (!historyData || historyData.length === 0) return;

    let rows = historyData;

    if (historyMeterFilter && historyMeterFilter.value) {
        const filterId = parseInt(historyMeterFilter.value, 10);
        if (!isNaN(filterId)) {
            rows = historyData.filter(r => Number(r.meter_id) === filterId);
        }
    }

    rows.forEach(reading => {
        const row = document.createElement('tr');

        const date = new Date(reading.created_at);
        const timeStr = date.toLocaleString('en-US', {
            month: 'short',
            day: 'numeric',
            hour: '2-digit',
            minute: '2-digit'
        });

        const statusClass = reading.prediction_class === 1 ? 'tampering' : 'normal';
        const statusText = reading.prediction_class === 1 ? '🚨 Tampering' : '✅ Normal';

        row.innerHTML = `
            <td>${timeStr}</td>
            <td>${reading.meter_id}</td>
            <td>${reading.voltage.toFixed(2)}</td>
            <td>${reading.current.toFixed(2)}</td>
            <td>${reading.energy_kwh.toFixed(2)}</td>
            <td>${reading.hour}</td>
            <td><span class="status-badge ${statusClass}">${statusText}</span></td>
        `;

        historyTableBody.appendChild(row);
    });
}

// Check backend health
async function checkBackendHealth() {
    try {
        const response = await fetch(HEALTH_URL);
        const data = await response.json();
        
        const healthy = data.status === 'healthy';
        const modelsOk = !!(data.model_loaded && data.scaler_loaded && data.imputer_loaded);

        if (healthy && modelsOk) {
            console.log('✅ Backend is healthy and all models are loaded');
            if (backendStatus) backendStatus.className = 'status-pill ok';
            if (backendStatusText) backendStatusText.textContent = 'Backend online • Models loaded';
            if (systemApiStatus) systemApiStatus.textContent = 'Online';
            if (systemModelsLoaded) systemModelsLoaded.textContent = 'Yes';
        } else {
            console.warn('⚠️ Backend health check:', data);
            if (backendStatus) backendStatus.className = 'status-pill bad';
            if (backendStatusText) backendStatusText.textContent = healthy
                ? 'Backend online • Models not loaded'
                : 'Backend unreachable';
            if (systemApiStatus) systemApiStatus.textContent = healthy ? 'Online' : 'Offline';
            if (systemModelsLoaded) systemModelsLoaded.textContent = modelsOk ? 'Yes' : 'No';

            if (healthy && !modelsOk) {
                showError('ML models not loaded. Please check server logs.');
            }
        }

        if (systemLastCheck) {
            systemLastCheck.textContent = new Date().toLocaleTimeString();
        }
    } catch (error) {
        console.error('❌ Backend health check failed:', error);
        if (backendStatus) backendStatus.className = 'status-pill bad';
        if (backendStatusText) backendStatusText.textContent = 'Backend offline';
        if (systemApiStatus) systemApiStatus.textContent = 'Offline';
        if (systemModelsLoaded) systemModelsLoaded.textContent = 'Unknown';
        if (systemLastCheck) systemLastCheck.textContent = new Date().toLocaleTimeString();
        // Don't show error immediately, let user try to submit first
    }
}

// Input validation on blur
const inputs = document.querySelectorAll('input[type="number"]');
inputs.forEach(input => {
    input.addEventListener('blur', () => {
        if (input.value && !isNaN(input.value)) {
            input.style.borderColor = 'rgba(255, 255, 255, 0.1)';
        }
    });
    
    input.addEventListener('input', () => {
        // Clear error when user starts typing
        if (errorDiv.style.display === 'block') {
            errorDiv.style.display = 'none';
        }
        if (resultDiv.style.display === 'block') {
            resultDiv.style.display = 'none';
        }
    });
});
