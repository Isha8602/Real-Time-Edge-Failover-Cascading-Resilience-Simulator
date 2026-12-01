const PLAN_NAMES = [
  "Plan A (FailLite)",
  "Plan B (Pre-Planned)",
  "Plan C (CERO)",
];
const PLAN_COLORS = ["#55d6be", "#70a7ff", "#c99aff"];
const NODE_COLORS = {
  Healthy: "#55d6be",
  Stressed: "#ffbd5b",
  Failed: "#ff6b73",
};

const notice = document.getElementById("notice");
let refreshing = false;
let latestState = null;

function showNotice(message, success = false) {
  notice.textContent = message;
  notice.classList.toggle("success", success);
  notice.classList.add("visible");
}

function clearNotice() {
  notice.textContent = "";
  notice.classList.remove("visible", "success");
}

async function requestJson(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });
  const body = await response.json();
  if (!response.ok) {
    throw new Error(body.error || `Request failed (${response.status}).`);
  }
  return body;
}

function formatNumber(value, digits = 1) {
  return Number(value || 0).toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function updatePlanCards(plans) {
  document.querySelectorAll(".strategy-card").forEach((card) => {
    const plan = plans[card.dataset.plan];
    if (!plan) return;
    card.querySelector('[data-metric="mttr_ms"]').textContent =
      `${formatNumber(plan.mttr_ms)} ms`;
    card.querySelector('[data-metric="data_loss_pct"]').textContent =
      `${formatNumber(plan.data_loss_pct)}%`;
    card.querySelector('[data-metric="energy_joules"]').textContent =
      `${formatNumber(plan.energy_joules, 0)} J`;
    drawNodes(card.querySelector(".node-chart"), plan.nodes);
  });
}

function updateStatus(state) {
  document.getElementById("tick-value").textContent = state.tick.toLocaleString();
  const isSurge = state.surge_ticks > 0;
  document.getElementById("traffic-value").textContent = isSurge ? "SURGE" : "Normal";
  document.getElementById("traffic-foot").textContent = isSurge
    ? `Arrival rate λ = 10.0 · ${state.surge_ticks} slots remaining`
    : "Arrival rate λ = 4.0";
  const status = document.getElementById("run-status");
  status.classList.toggle("running", state.running);
  document.getElementById("run-status-text").textContent = state.running ? "Running" : "Paused";
  const canExportGraphs = state.history.length > 0 && !state.running;
  document.getElementById("live-export-button").disabled = state.history.length === 0;
  document.getElementById("png-export-button").disabled = !canExportGraphs;
  const speed = document.getElementById("speed-input");
  if (document.activeElement !== speed) {
    speed.value = state.tick_delay;
    document.getElementById("speed-value").textContent = `${Number(state.tick_delay).toFixed(2)} s`;
  }
}

function canvasContext(canvas) {
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * ratio));
  canvas.height = Math.max(1, Math.round(rect.height * ratio));
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { context, width: rect.width, height: rect.height };
}

function drawNodes(canvas, nodes) {
  const { context: ctx, width, height } = canvasContext(canvas);
  ctx.clearRect(0, 0, width, height);
  if (!nodes || !nodes.length) return;

  const left = 5;
  const top = 7;
  const bottom = height - 23;
  const chartHeight = bottom - top;
  const gap = 7;
  const barWidth = (width - left * 2 - gap * (nodes.length - 1)) / nodes.length;

  ctx.strokeStyle = "#2c3946";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(left, bottom);
  ctx.lineTo(width - left, bottom);
  ctx.stroke();

  nodes.forEach((node, index) => {
    const x = left + index * (barWidth + gap);
    const barHeight = Math.max(2, Math.min(1, node.stress) * chartHeight);
    ctx.fillStyle = "#202a34";
    ctx.beginPath();
    ctx.roundRect(x, top, barWidth, chartHeight, 3);
    ctx.fill();
    ctx.fillStyle = NODE_COLORS[node.status] || "#55d6be";
    ctx.globalAlpha = 0.9;
    ctx.beginPath();
    ctx.roundRect(x, bottom - barHeight, barWidth, barHeight, 3);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#a9b5c2";
    ctx.font = "9px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`N${index}`, x + barWidth / 2, height - 7);
    ctx.fillStyle = "#d4dde6";
    ctx.fillText(`${Math.round(node.stress * 100)}%`, x + barWidth / 2, Math.max(top + 10, bottom - barHeight - 4));
  });
}

function drawLineChart(canvas, history, series, options = {}) {
  const { context: ctx, width, height } = canvasContext(canvas);
  ctx.clearRect(0, 0, width, height);

  const padding = { left: 39, right: 12, top: 31, bottom: 24 };
  const chartWidth = Math.max(1, width - padding.left - padding.right);
  const chartHeight = Math.max(1, height - padding.top - padding.bottom);
  const rawMax = options.maxY ?? Math.max(
    1,
    ...history.flatMap((row) => series.map((item) => Number(row[item.key]) || 0)),
  );
  const maxY = rawMax === 100 ? 100 : rawMax * 1.12;

  ctx.font = "9px system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let step = 0; step <= 4; step += 1) {
    const y = padding.top + (chartHeight * step) / 4;
    const value = maxY * (1 - step / 4);
    ctx.strokeStyle = "#2a3541";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(width - padding.right, y);
    ctx.stroke();
    ctx.fillStyle = "#8190a0";
    ctx.fillText(options.formatY ? options.formatY(value) : formatNumber(value, 0), padding.left - 6, y);
  }

  if (history.length === 0) {
    ctx.textAlign = "center";
    ctx.fillStyle = "#758496";
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillText("Start the simulation to collect data", width / 2, height / 2);
    return;
  }

  const xFor = (index) => padding.left + (history.length < 2 ? chartWidth / 2 : (index / (history.length - 1)) * chartWidth);
  series.forEach((item) => {
    ctx.strokeStyle = item.color;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    history.forEach((row, index) => {
      const value = Math.max(0, Number(row[item.key]) || 0);
      const x = xFor(index);
      const y = padding.top + chartHeight * (1 - Math.min(value, maxY) / maxY);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });

  ctx.textBaseline = "alphabetic";
  ctx.textAlign = "left";
  let legendX = padding.left;
  series.forEach((item) => {
    ctx.fillStyle = item.color;
    ctx.fillRect(legendX, 9, 8, 8);
    ctx.fillStyle = "#aab6c3";
    ctx.font = "9px system-ui, sans-serif";
    ctx.fillText(item.name, legendX + 12, 17);
    legendX += 16 + ctx.measureText(item.name).width + 17;
  });
  ctx.textAlign = "left";
  ctx.fillStyle = "#8190a0";
  ctx.fillText(`Tick ${history[0].Tick}`, padding.left, height - 5);
  ctx.textAlign = "right";
  ctx.fillText(`Tick ${history[history.length - 1].Tick}`, width - padding.right, height - 5);
}

function updateCharts(history) {
  drawLineChart(
    document.getElementById("key-chart"),
    history,
    PLAN_NAMES.map((name, index) => ({
      key: `${name}_KR`,
      name: ["FailLite", "Pre-Planned", "CERO"][index],
      color: PLAN_COLORS[index],
    })),
    { maxY: 100, formatY: (value) => `${Math.round(value)}%` },
  );
  drawLineChart(
    document.getElementById("loss-chart"),
    history,
    PLAN_NAMES.map((name, index) => ({
      key: `${name}_Loss`,
      name: ["FailLite", "Pre-Planned", "CERO"][index],
      color: PLAN_COLORS[index],
    })),
    { maxY: 100, formatY: (value) => `${Math.round(value)}%` },
  );
  drawLineChart(
    document.getElementById("host-chart"),
    history,
    [
      { key: "Host_CPU_%", name: "CPU", color: "#55d6be" },
      { key: "Host_RAM_%", name: "Memory", color: "#70a7ff" },
    ],
    { maxY: 100, formatY: (value) => `${Math.round(value)}%` },
  );
  drawLineChart(
    document.getElementById("network-chart"),
    history,
    [{ key: "Host_Network_Packets_Per_Sec", name: "Packets/s", color: "#c99aff" }],
    { formatY: (value) => Math.round(value).toLocaleString() },
  );
}

function renderState(state) {
  latestState = state;
  updateStatus(state);
  updatePlanCards(state.plans);
  updateCharts(state.history);
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadGraphsPng() {
  if (!latestState || latestState.running || latestState.history.length === 0) return;
  const sources = [
    ["Key-task completion rate", document.getElementById("key-chart")],
    ["Cumulative data loss", document.getElementById("loss-chart")],
    ["Host CPU and memory", document.getElementById("host-chart")],
    ["Host network activity", document.getElementById("network-chart")],
  ];
  const canvas = document.createElement("canvas");
  canvas.width = 1800;
  canvas.height = 1120;
  const context = canvas.getContext("2d");
  context.fillStyle = "#10151c";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#f0f4f8";
  context.font = "700 36px system-ui, sans-serif";
  context.fillText("Live Edge Failover Metrics", 65, 66);
  context.fillStyle = "#9aa9b8";
  context.font = "18px system-ui, sans-serif";
  context.fillText(`Simulation stopped at tick ${latestState.tick}`, 65, 98);

  const tileWidth = 815;
  const tileHeight = 440;
  const positions = [
    [65, 145],
    [920, 145],
    [65, 630],
    [920, 630],
  ];
  sources.forEach(([title, source], index) => {
    const [x, y] = positions[index];
    context.fillStyle = "#1c2530";
    context.strokeStyle = "#2a3542";
    context.lineWidth = 2;
    context.beginPath();
    context.roundRect(x, y, tileWidth, tileHeight, 18);
    context.fill();
    context.stroke();
    context.fillStyle = "#dfe7ef";
    context.font = "600 21px system-ui, sans-serif";
    context.fillText(title, x + 24, y + 36);
    context.drawImage(source, x + 17, y + 54, tileWidth - 34, tileHeight - 70);
  });

  canvas.toBlob((blob) => {
    if (!blob) {
      showNotice("Could not create the graph image.");
      return;
    }
    downloadBlob(blob, "realtime_failover_graphs.png");
    showNotice("Downloaded the paused simulation graphs as a PNG image.", true);
  }, "image/png");
}

async function refreshState() {
  if (refreshing) return;
  refreshing = true;
  try {
    renderState(await requestJson("/api/state"));
  } catch (error) {
    showNotice(error.message);
  } finally {
    refreshing = false;
  }
}

async function runAction(path, body = {}, successMessage = "") {
  clearNotice();
  try {
    const state = await requestJson(path, {
      method: "POST",
      body: JSON.stringify(body),
    });
    renderState(state);
    if (successMessage) showNotice(successMessage, true);
  } catch (error) {
    showNotice(error.message);
  }
}

document.getElementById("start-button").addEventListener("click", () => {
  runAction("/api/start");
});
document.getElementById("pause-button").addEventListener("click", () => {
  runAction("/api/pause");
});
document.getElementById("reset-button").addEventListener("click", () => {
  runAction("/api/reset", {}, "Simulation reset.");
});
document.getElementById("speed-input").addEventListener("input", (event) => {
  document.getElementById("speed-value").textContent = `${Number(event.target.value).toFixed(2)} s`;
});
document.getElementById("speed-input").addEventListener("change", (event) => {
  runAction("/api/speed", { seconds: Number(event.target.value) });
});
document.getElementById("crash-button").addEventListener("click", () => {
  const node = Number(document.getElementById("node-select").value);
  runAction("/api/crash", { node }, `Crash scheduled for Edge Server ${node}.`);
});
document.getElementById("surge-button").addEventListener("click", () => {
  runAction("/api/surge", { combo: false }, "Traffic surge activated for 20 slots.");
});
document.getElementById("combo-button").addEventListener("click", () => {
  runAction("/api/surge", { combo: true }, "Combo crisis scheduled: Node 0 failure and traffic surge.");
});
document.getElementById("live-export-button").addEventListener("click", () => {
  window.location.assign("/api/export/live");
});
document.getElementById("png-export-button").addEventListener("click", downloadGraphsPng);
document.getElementById("batch-export-button").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  button.disabled = true;
  button.textContent = "Generating scenario data…";
  clearNotice();
  try {
    const files = await requestJson("/api/export/scenarios", {
      method: "POST",
      body: JSON.stringify({}),
    });
    Object.entries(files).forEach(([filename, contents]) => {
      const url = URL.createObjectURL(new Blob([contents], { type: "text/csv;charset=utf-8" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      link.click();
      URL.revokeObjectURL(url);
    });
    showNotice("Generated and downloaded all three 100-slot scenario CSVs.", true);
  } catch (error) {
    showNotice(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Generate scenario CSVs";
  }
});

window.addEventListener("resize", () => {
  if (latestState) renderState(latestState);
});

refreshState();
window.setInterval(refreshState, 500);
