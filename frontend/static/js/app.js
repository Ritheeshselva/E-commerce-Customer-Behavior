const predictionForm = document.getElementById("predictionForm");
const resultCard = document.getElementById("resultCard");
const predictionText = document.getElementById("predictionText");
const confidenceText = document.getElementById("confidenceText");

let featureImportanceChartInstance = null;

const baseChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
        legend: {
            labels: {
                color: "#111111",
                font: {
                    size: 12,
                },
            },
        },
    },
};

function createPalette(size) {
    const shades = ["#111111", "#303030", "#4f4f4f", "#6e6e6e", "#8d8d8d", "#acacac", "#cbcbcb"];
    return Array.from({ length: size }, (_, index) => shades[index % shades.length]);
}

async function submitPrediction(event) {
    event.preventDefault();

    const formData = new FormData(predictionForm);
    const payload = Object.fromEntries(formData.entries());

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify(payload),
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Prediction request failed.");
        }

        predictionText.textContent = `Purchase Prediction: ${result.prediction}`;
        confidenceText.textContent = `Confidence Score: ${result.confidence}%`;
        resultCard.classList.remove("hidden");
        await loadDashboardInsights();
    } catch (error) {
        predictionText.textContent = `Error: ${error.message}`;
        confidenceText.textContent = "";
        resultCard.classList.remove("hidden");
    }
}

function createBarChart(data) {
    const ctx = document.getElementById("barChart");
    new Chart(ctx, {
        type: "bar",
        data: {
            labels: data.labels,
            datasets: [
                {
                    label: "Customers",
                    data: data.values,
                    backgroundColor: ["#111111", "#a0a0a0"],
                    borderColor: "#000000",
                    borderWidth: 1,
                },
            ],
        },
        options: {
            ...baseChartOptions,
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        color: "#2c2c2c",
                    },
                    grid: {
                        color: "rgba(0, 0, 0, 0.08)",
                    },
                },
                x: {
                    ticks: {
                        color: "#2c2c2c",
                    },
                    grid: {
                        display: false,
                    },
                },
            },
        },
    });
}

function createPieChart(data) {
    const ctx = document.getElementById("pieChart");
    new Chart(ctx, {
        type: "pie",
        data: {
            labels: data.labels,
            datasets: [
                {
                    data: data.values,
                    backgroundColor: ["#111111", "#666666", "#cfcfcf"],
                },
            ],
        },
        options: {
            ...baseChartOptions,
        },
    });
}

function createLineChart(data) {
    const ctx = document.getElementById("lineChart");
    new Chart(ctx, {
        type: "line",
        data: {
            labels: data.labels,
            datasets: [
                {
                    label: "Purchase Rate (%)",
                    data: data.values,
                    borderColor: "#000000",
                    backgroundColor: "rgba(0, 0, 0, 0.08)",
                    fill: true,
                    tension: 0.3,
                    pointBackgroundColor: "#111111",
                },
            ],
        },
        options: {
            ...baseChartOptions,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        color: "#2c2c2c",
                        callback: (value) => `${value}%`,
                    },
                    grid: {
                        color: "rgba(0, 0, 0, 0.08)",
                    },
                },
                x: {
                    ticks: {
                        color: "#2c2c2c",
                    },
                    grid: {
                        display: false,
                    },
                },
            },
        },
    });
}

function createVerticalBarChart(canvasId, datasetLabel, data, yAxisTitle = "Count") {
    const ctx = document.getElementById(canvasId);
    new Chart(ctx, {
        type: "bar",
        data: {
            labels: data.labels,
            datasets: [
                {
                    label: datasetLabel,
                    data: data.values,
                    backgroundColor: createPalette(data.values.length),
                    borderWidth: 0,
                },
            ],
        },
        options: {
            ...baseChartOptions,
            plugins: {
                ...baseChartOptions.plugins,
                legend: {
                    display: false,
                },
            },
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: yAxisTitle,
                        color: "#2c2c2c",
                    },
                    ticks: {
                        color: "#2c2c2c",
                    },
                    grid: {
                        color: "rgba(0, 0, 0, 0.08)",
                    },
                },
                x: {
                    ticks: {
                        color: "#2c2c2c",
                    },
                    grid: {
                        display: false,
                    },
                },
            },
        },
    });
}

function createHorizontalBarChart(canvasId, datasetLabel, data) {
    const ctx = document.getElementById(canvasId);
    new Chart(ctx, {
        type: "bar",
        data: {
            labels: data.labels,
            datasets: [
                {
                    label: datasetLabel,
                    data: data.values,
                    backgroundColor: createPalette(data.values.length),
                    borderWidth: 0,
                },
            ],
        },
        options: {
            ...baseChartOptions,
            indexAxis: "y",
            plugins: {
                ...baseChartOptions.plugins,
                legend: {
                    display: false,
                },
            },
            scales: {
                x: {
                    beginAtZero: true,
                    ticks: {
                        color: "#2c2c2c",
                    },
                    grid: {
                        color: "rgba(0, 0, 0, 0.08)",
                    },
                },
                y: {
                    ticks: {
                        color: "#2c2c2c",
                    },
                    grid: {
                        display: false,
                    },
                },
            },
        },
    });
}

function renderFeatureImportanceChart(data) {
    const ctx = document.getElementById("featureImportanceChart");

    if (featureImportanceChartInstance) {
        featureImportanceChartInstance.destroy();
    }

    featureImportanceChartInstance = new Chart(ctx, {
        type: "bar",
        data: {
            labels: data.labels,
            datasets: [
                {
                    label: "Importance (%)",
                    data: data.values,
                    backgroundColor: createPalette(data.values.length),
                    borderWidth: 0,
                },
            ],
        },
        options: {
            ...baseChartOptions,
            indexAxis: "y",
            plugins: {
                ...baseChartOptions.plugins,
                legend: {
                    display: false,
                },
            },
            scales: {
                x: {
                    beginAtZero: true,
                    ticks: {
                        color: "#2c2c2c",
                        callback: (value) => `${value}%`,
                    },
                    grid: {
                        color: "rgba(0, 0, 0, 0.08)",
                    },
                },
                y: {
                    ticks: {
                        color: "#2c2c2c",
                    },
                    grid: {
                        display: false,
                    },
                },
            },
        },
    });
}

function updateKpiCards(kpis) {
    document.getElementById("kpiTotalCustomers").textContent = kpis.total_customers;
    document.getElementById("kpiConversionRate").textContent = `${kpis.conversion_rate}%`;
    document.getElementById("kpiAvgTimeSpent").textContent = `${kpis.avg_time_spent} min`;
    document.getElementById("kpiAvgPagesVisited").textContent = kpis.avg_pages_visited;
    document.getElementById("kpiTopCity").textContent = kpis.top_purchased_city;
}

function updateMetrics(metrics) {
    document.getElementById("metricAccuracy").textContent = `${metrics.accuracy}%`;
    document.getElementById("metricPrecision").textContent = `${metrics.precision}%`;
    document.getElementById("metricRecall").textContent = `${metrics.recall}%`;
    document.getElementById("metricF1").textContent = `${metrics.f1_score}%`;

    const cm = metrics.confusion_matrix;
    document.getElementById("confusionBox").textContent =
        `Correct No-Buy: ${cm.true_negative} | False Buy Alert: ${cm.false_positive} | Missed Buyer: ${cm.false_negative} | Correct Buyer: ${cm.true_positive}`;
}

async function loadDashboardInsights() {
    try {
        const response = await fetch("/dashboard-data");
        const data = await response.json();

        updateKpiCards(data.kpis);
        updateMetrics(data.metrics);
        renderFeatureImportanceChart(data.feature_importance);
    } catch (error) {
        console.error("Unable to load dashboard insights:", error);
    }
}

async function loadCharts() {
    try {
        const response = await fetch("/chart-data");
        const data = await response.json();

        createBarChart(data.bar);
        createPieChart(data.pie);
        createLineChart(data.line);
        createHorizontalBarChart("cityChart", "Purchases", data.city);
        createVerticalBarChart("paymentChart", "Purchases", data.payment);
        createVerticalBarChart("ageChart", "Purchase Rate (%)", data.age, "Rate (%)");
        createHorizontalBarChart("categoryChart", "Purchases", data.category);
    } catch (error) {
        console.error("Unable to load chart data:", error);
    }
}

predictionForm.addEventListener("submit", submitPrediction);
loadCharts();
loadDashboardInsights();
