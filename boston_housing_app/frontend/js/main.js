/**
 * Boston Housing AI — Frontend JavaScript
 * Handles: API calls, sliders, prediction, Chart.js charts, animations
 */

const API = "http://127.0.0.1:5000/api";

// ─────────────────────── State ───────────────────────
let modelsData = [];
let chartsInstances = {};

// ─────────────────────── Init ───────────────────────
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initNavbar();
  initSliders();
  initRevealObserver();
  initParticles();
  loadModels();
  loadScatterData();
});

// ─────────────────────── Navbar scroll ───────────────────────
function initNavbar() {
  const nav = document.getElementById("navbar");
  window.addEventListener("scroll", () => {
    nav.classList.toggle("scrolled", window.scrollY > 50);
  });
}

// ─────────────────────── Theme ───────────────────────
function initTheme() {
  const saved = localStorage.getItem("bostonai-theme");
  if (saved === "light") document.body.classList.add("light");
}

function toggleTheme() {
  const isLight = document.body.classList.toggle("light");
  localStorage.setItem("bostonai-theme", isLight ? "light" : "dark");

  // Update slider track colors to match new theme
  document.querySelectorAll(".slider").forEach(s => updateSliderBackground(s));

  // Re-render all charts with updated theme colors
  if (modelsData.length > 0) {
    renderR2Chart(modelsData);
    renderErrorChart(modelsData);
    loadActualVsPredicted();
    loadFeatureImportance();
    // Reload scatter charts
    reloadScatterCharts();
  }
}

// ─────────────────────── Sliders ───────────────────────
function initSliders() {
  const sliders = [
    { id: "slider-rm", valId: "val-rm", fillId: "fill-rm" },
    { id: "slider-lstat", valId: "val-lstat", fillId: "fill-lstat" },
    { id: "slider-ptratio", valId: "val-ptratio", fillId: "fill-ptratio" },
  ];
  sliders.forEach(({ id, valId }) => {
    const slider = document.getElementById(id);
    const valEl = document.getElementById(valId);
    const update = () => {
      valEl.textContent = parseFloat(slider.value).toFixed(2);
      updateSliderBackground(slider);
    };
    slider.addEventListener("input", update);
    update();
  });
}

function updateSliderBackground(slider) {
  const pct = ((slider.value - slider.min) / (slider.max - slider.min)) * 100;
  const isLight = document.body.classList.contains("light");
  const trackColor = isLight ? "rgba(100,120,200,0.15)" : "rgba(255,255,255,0.08)";
  slider.style.background = `linear-gradient(90deg, var(--accent-1) ${pct}%, ${trackColor} ${pct}%)`;
}

// ─────────────────────── Particles ───────────────────────
function initParticles() {
  const container = document.getElementById("particles");
  if (!container) return;
  for (let i = 0; i < 30; i++) {
    const p = document.createElement("div");
    p.style.cssText = `
      position:absolute;
      width:${Math.random() * 3 + 1}px;
      height:${Math.random() * 3 + 1}px;
      background:rgba(0,212,255,${Math.random() * 0.3 + 0.1});
      border-radius:50%;
      left:${Math.random() * 100}%;
      top:${Math.random() * 100}%;
      animation:float ${Math.random() * 6 + 6}s ease-in-out ${Math.random() * -6}s infinite;
    `;
    container.appendChild(p);
  }
}

// ─────────────────────── Reveal Observer ───────────────────────
function initRevealObserver() {
  const obs = new IntersectionObserver((entries) => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        e.target.classList.add("visible");
        obs.unobserve(e.target);
      }
    });
  }, { threshold: 0.1 });
  document.querySelectorAll(".reveal").forEach(el => obs.observe(el));
}

// ─────────────────────── API helpers ───────────────────────
async function apiFetch(url, opts = {}) {
  try {
    const res = await fetch(url, opts);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.error("API error:", err);
    showToast("⚠️ Cannot reach server. Make sure Flask backend is running on port 5000.");
    return null;
  }
}

function showToast(msg) {
  const toast = document.getElementById("toast");
  document.getElementById("toast-msg").textContent = msg;
  toast.classList.add("show");
  setTimeout(() => toast.classList.remove("show"), 5000);
}

// ─────────────────────── Load Models ───────────────────────
async function loadModels() {
  const data = await apiFetch(`${API}/models`);
  if (!data) return;

  modelsData = data.models;

  // Update hero best R²
  const best = modelsData[0];
  const heroR2 = document.getElementById("hero-best-r2");
  if (heroR2) heroR2.textContent = best.r2.toFixed(4);

  // Render model cards
  renderModelCards(modelsData);

  // Render charts that depend on model data
  renderR2Chart(modelsData);
  renderErrorChart(modelsData);

  // Load initial charts
  await loadActualVsPredicted();
  loadFeatureImportance();
}

// ─────────────────────── Model Cards ───────────────────────
function renderModelCards(models) {
  const grid = document.getElementById("models-grid");
  grid.innerHTML = "";

  const maxR2 = Math.max(...models.map(m => m.r2));
  const maxRmse = Math.max(...models.map(m => m.rmse));
  const maxMae = Math.max(...models.map(m => m.mae));

  models.forEach((m, i) => {
    const isBest = m.r2 === maxR2;
    const card = document.createElement("div");
    card.className = `model-card glass-card reveal${isBest ? " best" : ""}`;
    card.style.animationDelay = `${i * 0.1}s`;
    card.innerHTML = `
      <div class="model-name">${m.name}</div>
      <div class="model-metrics">
        <div class="metric-row">
          <span class="metric-name">R² Score</span>
          <div class="metric-bar-wrap"><div class="metric-bar" data-pct="${(m.r2 * 100).toFixed(1)}"></div></div>
          <span class="metric-val">${m.r2.toFixed(4)}</span>
        </div>
        <div class="metric-row">
          <span class="metric-name">RMSE</span>
          <div class="metric-bar-wrap"><div class="metric-bar" data-pct="${(m.rmse / maxRmse * 100).toFixed(1)}" style="background:linear-gradient(90deg,#ff6b6b,#f39c12)"></div></div>
          <span class="metric-val" style="color:#ff6b6b">$${formatK(m.rmse)}</span>
        </div>
        <div class="metric-row">
          <span class="metric-name">MAE</span>
          <div class="metric-bar-wrap"><div class="metric-bar" data-pct="${(m.mae / maxMae * 100).toFixed(1)}" style="background:linear-gradient(90deg,#f39c12,#ffd700)"></div></div>
          <span class="metric-val" style="color:#f39c12">$${formatK(m.mae)}</span>
        </div>
      </div>
    `;
    grid.appendChild(card);

    // Animate bars after DOM insert
    setTimeout(() => {
      card.querySelectorAll(".metric-bar").forEach(bar => {
        bar.style.width = bar.dataset.pct + "%";
      });
      // Trigger reveal
      card.classList.add("visible");
    }, 100 + i * 120);
  });
}

// ─────────────────────── Predict ───────────────────────
async function predict() {
  const rm = parseFloat(document.getElementById("slider-rm").value);
  const lstat = parseFloat(document.getElementById("slider-lstat").value);
  const ptratio = parseFloat(document.getElementById("slider-ptratio").value);
  const model = document.getElementById("model-select").value;

  const btn = document.getElementById("btn-predict");
  btn.classList.add("loading");
  btn.disabled = true;

  const data = await apiFetch(`${API}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rm, lstat, ptratio, model }),
  });

  btn.classList.remove("loading");
  btn.disabled = false;

  if (!data) return;
  showPrediction(data);
}

function showPrediction({ prediction, model, metrics, inputs }) {
  document.getElementById("result-empty").classList.add("hidden");
  const filled = document.getElementById("result-filled");
  filled.classList.remove("hidden");

  document.getElementById("result-model-badge").textContent = model;
  document.getElementById("res-r2").textContent = metrics.r2.toFixed(4);
  document.getElementById("res-rmse").textContent = `$${formatK(metrics.rmse)}`;
  document.getElementById("res-mae").textContent = `$${formatK(metrics.mae)}`;
  document.getElementById("result-inputs").textContent =
    `RM: ${inputs.rm} · LSTAT: ${inputs.lstat} · PTRATIO: ${inputs.ptratio}`;

  // Animated counter
  animateCounter(document.getElementById("result-price"), prediction);

  // Gauge pointer
  const pct = Math.min(Math.max((prediction - 100000) / 900000, 0), 1) * 100;
  document.getElementById("gauge-pointer").style.left = pct + "%";
  document.getElementById("gauge-fill").style.width = pct + "%";

  // Pulse the card
  const card = document.getElementById("result-card");
  card.style.borderColor = "rgba(0,212,255,0.5)";
  card.style.boxShadow = "0 0 40px rgba(0,212,255,0.2)";
  setTimeout(() => {
    card.style.borderColor = "";
    card.style.boxShadow = "";
  }, 1500);
}

function animateCounter(el, target) {
  const duration = 1200;
  const start = Date.now();
  const startVal = 0;

  const tick = () => {
    const elapsed = Date.now() - start;
    const progress = Math.min(elapsed / duration, 1);
    const ease = 1 - Math.pow(1 - progress, 3);
    const current = startVal + (target - startVal) * ease;
    el.textContent = "$" + Math.round(current).toLocaleString();
    if (progress < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// ─────────────────────── Chart.js helpers ───────────────────────
const chartDefaults = {
  font: { family: "Inter" },
  color: "#8892b0",
};
Chart.defaults.font.family = "Inter";
Chart.defaults.color = "#8892b0";

function destroyChart(id) {
  if (chartsInstances[id]) { chartsInstances[id].destroy(); delete chartsInstances[id]; }
}

function getChartTextColor() {
  return document.body.classList.contains("light") ? "#5a6480" : "#8892b0";
}

function commonGridOpts() {
  const c = document.body.classList.contains("light")
    ? "rgba(0,0,0,0.06)" : "rgba(255,255,255,0.04)";
  return { color: c, borderColor: c };
}

// ─── R² Bar Chart ───
function renderR2Chart(models) {
  destroyChart("chart-r2");
  const ctx = document.getElementById("chart-r2").getContext("2d");
  const tc = getChartTextColor();
  chartsInstances["chart-r2"] = new Chart(ctx, {
    type: "bar",
    data: {
      labels: models.map(m => m.name),
      datasets: [{
        label: "R² Score",
        data: models.map(m => m.r2),
        backgroundColor: [
          "rgba(0,212,255,0.7)", "rgba(123,47,247,0.7)",
          "rgba(0,212,255,0.9)", "rgba(255,107,107,0.7)"
        ],
        borderColor: ["#00d4ff", "#7b2ff7", "#00d4ff", "#ff6b6b"],
        borderWidth: 2, borderRadius: 8,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { min: 0, max: 1, grid: commonGridOpts(), ticks: { color: tc } },
        x: { grid: { display: false }, ticks: { color: tc, maxRotation: 20 } }
      },
    },
  });
}

// ─── Error Comparison Chart ───
function renderErrorChart(models) {
  destroyChart("chart-error");
  const ctx = document.getElementById("chart-error").getContext("2d");
  const tc = getChartTextColor();
  chartsInstances["chart-error"] = new Chart(ctx, {
    type: "bar",
    data: {
      labels: models.map(m => m.name),
      datasets: [
        {
          label: "RMSE ($)",
          data: models.map(m => m.rmse),
          backgroundColor: "rgba(255,107,107,0.7)",
          borderColor: "#ff6b6b", borderWidth: 2, borderRadius: 8,
        },
        {
          label: "MAE ($)",
          data: models.map(m => m.mae),
          backgroundColor: "rgba(243,156,18,0.7)",
          borderColor: "#f39c12", borderWidth: 2, borderRadius: 8,
        }
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: tc, boxWidth: 12 } } },
      scales: {
        y: { grid: commonGridOpts(), ticks: { color: tc, callback: v => "$" + formatK(v) } },
        x: { grid: { display: false }, ticks: { color: tc, maxRotation: 20 } }
      },
    },
  });
}

// ─── Actual vs Predicted ───
async function loadActualVsPredicted() {
  const modelName = document.getElementById("avp-model-select").value;
  const data = await apiFetch(`${API}/data/actual_vs_predicted?model=${encodeURIComponent(modelName)}`);
  if (!data) return;

  destroyChart("chart-avp");
  const ctx = document.getElementById("chart-avp").getContext("2d");

  const points = data.actual.map((a, i) => ({ x: a, y: data.predicted[i] }));
  const minVal = Math.min(...data.actual, ...data.predicted);
  const maxVal = Math.max(...data.actual, ...data.predicted);

  const tc = getChartTextColor();
  chartsInstances["chart-avp"] = new Chart(ctx, {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Predictions",
          data: points,
          backgroundColor: "rgba(0,212,255,0.4)",
          borderColor: "rgba(0,212,255,0.8)",
          pointRadius: 4, pointHoverRadius: 6,
        },
        {
          label: "Perfect Fit",
          data: [{ x: minVal, y: minVal }, { x: maxVal, y: maxVal }],
          type: "line",
          borderColor: "rgba(255,107,107,0.8)",
          borderDash: [6, 3],
          pointRadius: 0, borderWidth: 2,
          fill: false,
        }
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: tc, boxWidth: 12, pointStyle: "circle" } } },
      scales: {
        x: { grid: commonGridOpts(), ticks: { color: tc, callback: v => "$" + formatK(v) }, title: { display: true, text: "Actual Price", color: tc } },
        y: { grid: commonGridOpts(), ticks: { color: tc, callback: v => "$" + formatK(v) }, title: { display: true, text: "Predicted Price", color: tc } },
      },
    },
  });
}

// ─── Feature Importance ───
function loadFeatureImportance() {
  const modelName = document.getElementById("fi-model-select").value;
  const model = modelsData.find(m => m.name === modelName);
  if (!model || !model.importances) return;

  const feats = Object.keys(model.importances);
  const vals = Object.values(model.importances);

  destroyChart("chart-fi");
  const ctx = document.getElementById("chart-fi").getContext("2d");
  const tc = getChartTextColor();
  chartsInstances["chart-fi"] = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: feats,
      datasets: [{
        data: vals,
        backgroundColor: ["rgba(0,212,255,0.8)", "rgba(123,47,247,0.8)", "rgba(255,107,107,0.8)"],
        borderColor: ["#00d4ff", "#7b2ff7", "#ff6b6b"],
        borderWidth: 2, hoverOffset: 8,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom", labels: { color: tc, padding: 16, boxWidth: 12 } },
        tooltip: { callbacks: { label: ctx => `${ctx.label}: ${(ctx.parsed * 100).toFixed(1)}%` } }
      },
      cutout: "65%",
    },
  });
}

// Store scatter data for re-render on theme switch
let scatterDataCache = null;

// ─── Scatter Plots ───
async function loadScatterData() {
  const data = await apiFetch(`${API}/data/scatter`);
  if (!data) return;
  scatterDataCache = data;
  renderScatterCharts(data);
  loadStats();
}

function reloadScatterCharts() {
  if (scatterDataCache) renderScatterCharts(scatterDataCache);
}

function renderScatterCharts(data) {
  const tc = getChartTextColor();
  const configs = [
    { feat: "RM", canvasId: "scatter-rm", color: "#00d4ff" },
    { feat: "LSTAT", canvasId: "scatter-lstat", color: "#7b2ff7" },
    { feat: "PTRATIO", canvasId: "scatter-ptratio", color: "#ff6b6b" },
  ];

  configs.forEach(({ feat, canvasId, color }) => {
    destroyChart(canvasId);
    const ctx = document.getElementById(canvasId).getContext("2d");
    const pts = data[feat].x.map((x, i) => ({ x, y: data[feat].y[i] }));

    chartsInstances[canvasId] = new Chart(ctx, {
      type: "scatter",
      data: {
        datasets: [{
          label: `${feat} vs Price`,
          data: pts,
          backgroundColor: hexToRgba(color, 0.35),
          borderColor: color,
          pointRadius: 3, pointHoverRadius: 5,
        }],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: commonGridOpts(), ticks: { color: tc }, title: { display: true, text: feat, color: tc } },
          y: { grid: commonGridOpts(), ticks: { color: tc, callback: v => "$" + formatK(v) }, title: { display: true, text: "Price", color: tc } },
        },
      },
    });
  });
}

// ─── Stats Cards ───
async function loadStats() {
  const data = await apiFetch(`${API}/data/stats`);
  if (!data) return;

  const grid = document.getElementById("stats-grid");
  const features = ["RM", "LSTAT", "PTRATIO", "MEDV"];
  const labels = { RM: "Avg Rooms", LSTAT: "Lower Status %", PTRATIO: "Pupil/Teacher", MEDV: "Price (MEDV)" };
  const colors = ["#00d4ff", "#7b2ff7", "#ff6b6b", "#2ecc71"];

  grid.innerHTML = features.map((f, i) => {
    const s = data.stats;
    const fmt = (val) => {
      if (val == null) return "—";
      const n = parseFloat(val);
      // For MEDV (price), show dollar format
      if (f === "MEDV") return "$" + n.toLocaleString(undefined, { maximumFractionDigits: 0 });
      return n.toLocaleString(undefined, { maximumFractionDigits: 2 });
    };
    return `
      <div class="stat-card glass-card reveal visible">
        <div class="stat-card-feature" style="color:${colors[i]}">${labels[f]}</div>
        <div class="stat-card-title">${f}</div>
        <div class="stat-row"><span class="stat-key">Min</span><span class="stat-num-sm" style="color:${colors[i]}">${fmt(s[f]?.["min"])}</span></div>
        <div class="stat-row"><span class="stat-key">Max</span><span class="stat-num-sm" style="color:${colors[i]}">${fmt(s[f]?.["max"])}</span></div>
        <div class="stat-row"><span class="stat-key">Mean</span><span class="stat-num-sm" style="color:${colors[i]}">${fmt(s[f]?.["mean"])}</span></div>
        <div class="stat-row"><span class="stat-key">Std Dev</span><span class="stat-num-sm" style="color:${colors[i]}">${fmt(s[f]?.["std"])}</span></div>
      </div>
    `;
  }).join("");
}

// ─────────────────────── Utilities ───────────────────────
function formatK(n) {
  if (n >= 1000000) return (n / 1000000).toFixed(2) + "M";
  if (n >= 1000) return (n / 1000).toFixed(1) + "K";
  return n.toFixed(0);
}

function hexToRgba(hex, alpha) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}
