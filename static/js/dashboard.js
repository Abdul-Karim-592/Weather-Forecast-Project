// Initialize charts
let tempChart, precipChart;

// Load current weather
async function loadCurrentWeather() {
    try {
        const response = await fetch('/api/current_weather');
        const data = await response.json();
        
        if (!data.error) {
            document.getElementById('current-temp').textContent = data.temperature ? data.temperature.toFixed(1) : '--';
            document.getElementById('current-precip').textContent = data.precipitation ? data.precipitation.toFixed(1) : '--';
            document.getElementById('current-humidity').textContent = data.humidity ? data.humidity.toFixed(0) : '--';
            document.getElementById('current-wind').textContent = data.wind_speed ? data.wind_speed.toFixed(1) : '--';
        }
    } catch (error) {
        console.error('Error loading current weather:', error);
    }
}

// Load forecast
async function loadForecast() {
    try {
        const response = await fetch('/api/forecast');
        const data = await response.json();
        
        if (!data.error && data.timestamps && data.timestamps.length > 0) {
            // Format timestamps
            const labels = data.timestamps.map(t => {
                const date = new Date(t);
                return `${date.getMonth()+1}/${date.getDate()} ${date.getHours()}:00`;
            });
            
            // Temperature chart
            if (tempChart) tempChart.destroy();
            const tempCtx = document.getElementById('tempChart').getContext('2d');
            tempChart = new Chart(tempCtx, {
                type: 'line',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'Temperature (°C)',
                        data: data.temperature,
                        borderColor: 'rgb(255, 99, 132)',
                        backgroundColor: 'rgba(255, 99, 132, 0.1)',
                        tension: 0.4,
                        fill: true
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: true,
                    plugins: { legend: { position: 'top' } }
                }
            });
            
            // Precipitation chart
            if (precipChart) precipChart.destroy();
            const precipCtx = document.getElementById('precipChart').getContext('2d');
            precipChart = new Chart(precipCtx, {
                type: 'bar',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'Precipitation (mm)',
                        data: data.precipitation,
                        backgroundColor: 'rgba(54, 162, 235, 0.6)',
                        borderColor: 'rgb(54, 162, 235)',
                        borderWidth: 1
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: true,
                    plugins: { legend: { position: 'top' } }
                }
            });
        }
    } catch (error) {
        console.error('Error loading forecast:', error);
    }
}

// Load model performance
async function loadPerformance() {
    try {
        const response = await fetch('/api/model_performance');
        const data = await response.json();
        
        if (!data.error && Array.isArray(data) && data.length > 0) {
            const tbody = document.querySelector('#metrics-table tbody');
            if (tbody) {
                tbody.innerHTML = '';
                data.forEach(row => {
                    const tr = document.createElement('tr');
                    tr.innerHTML = `
                        <td>${row.Model || '-'}</td>
                        <td>${row.Metric || '-'}</td>
                        <td><strong>${(row.Value || 0).toFixed(3)}</strong></td>
                        <td>${row.Unit || ''}</td>
                    `;
                    tbody.appendChild(tr);
                });
            }
            
            // Calculate improvement
            const lstmMAE = data.find(r => r.Model === 'LSTM' && r.Metric === 'Temperature MAE');
            const persistMAE = data.find(r => r.Model === 'Persistence' && r.Metric === 'Temperature MAE');
            
            if (lstmMAE && persistMAE) {
                const improvement = ((persistMAE.Value - lstmMAE.Value) / persistMAE.Value * 100);
                const targetMet = improvement >= 25;
                
                document.getElementById('target-status').innerHTML = `
                    <div style="text-align: center; padding: 20px;">
                        <div style="font-size: 3em; margin: 20px;">${targetMet ? '✅' : '❌'}</div>
                        <div style="font-size: 1.5em; margin: 10px;">${improvement.toFixed(1)}% Improvement</div>
                        <div style="margin: 10px;">Target: 25% improvement over persistence baseline</div>
                        <div style="margin: 10px; color: ${targetMet ? 'green' : 'red'};">
                            ${targetMet ? 'Target Achieved! 🎉' : 'Target Not Yet Achieved'}
                        </div>
                    </div>
                `;
            }
        } else {
            document.querySelector('#metrics-table tbody').innerHTML = '<tr><td colspan="4">Run train_model.py first</td></tr>';
            document.getElementById('target-status').innerHTML = '<div style="text-align: center; padding: 20px;">Run train_model.py first to see results</div>';
        }
    } catch (error) {
        console.error('Error loading performance:', error);
    }
}

// Load all on page load
document.addEventListener('DOMContentLoaded', () => {
    loadCurrentWeather();
    loadForecast();
    loadPerformance();
});

// Refresh every 5 minutes
setInterval(() => {
    loadCurrentWeather();
    loadForecast();
}, 300000);