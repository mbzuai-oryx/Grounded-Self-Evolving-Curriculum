/* ==========================================================================
   Interactive Charts, Tabs, Filters, Lightbox, and BibTeX Copy
   All data verbatim from the paper tables (Tables 1-3, S2, S5, S10-S13)
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initStepper();
  initQualFilters();
  initLightbox();
  initBibtexCopy();
  initScrollSpy();
  initCharts();
});

/* ---------- Generic Tab Groups ---------- */
function initTabs() {
  document.querySelectorAll("[data-tab-group]").forEach((group) => {
    const buttons = group.querySelectorAll(":scope > .tabs .tab-btn");
    const panels = group.querySelectorAll(":scope > .tab-panel");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        buttons.forEach((b) => b.classList.toggle("active", b === btn));
        panels.forEach((p) => p.classList.toggle("active", p.dataset.panel === target));
      });
    });
  });
}

/* ---------- Method 4-Step Stepper (Auto-Looping) ---------- */
function initStepper() {
  const container = document.getElementById("method-stepper") || document.querySelector(".stepper");
  if (!container) return;

  const buttons = Array.from(container.querySelectorAll(".step-btn"));
  const details = Array.from(container.querySelectorAll(".step-detail"));
  const toggleBtn = document.getElementById("stepper-toggle");
  const statusText = document.getElementById("stepper-status-text");
  if (!buttons.length) return;

  const STEP_MS = 5200;
  let currentIndex = 0;
  let remainingMs = STEP_MS;
  let startedAt = null;
  let timerId = null;
  let userPaused = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let hoverPaused = false;

  function restartProgressBar(btn) {
    const bar = btn.querySelector(".step-progress");
    if (!bar) return;
    bar.style.animation = "none";
    void bar.offsetWidth;
    bar.style.animation = "";
  }

  function updateStatusUI() {
    container.classList.toggle("paused", userPaused);
    container.classList.toggle("hover-paused", hoverPaused && !userPaused);
    if (toggleBtn) {
      toggleBtn.setAttribute("aria-pressed", String(userPaused));
      const icon = toggleBtn.querySelector(".toggle-icon");
      const label = toggleBtn.querySelector(".toggle-label");
      if (icon) icon.innerHTML = userPaused ? "&#9654;" : "&#10074;&#10074;";
      if (label) label.textContent = userPaused ? "Play" : "Pause";
    }
    if (statusText) {
      if (userPaused) {
        statusText.textContent = "Walkthrough paused · Click Play or any step to explore";
      } else if (hoverPaused) {
        statusText.textContent = "Paused while reading · Move pointer away to resume loop";
      } else {
        statusText.textContent = "Looping 4-stage walkthrough · Hover or click any step to inspect";
      }
    }
  }

  function clearTimer() {
    if (timerId !== null) {
      clearTimeout(timerId);
      timerId = null;
    }
  }

  function scheduleNext() {
    clearTimer();
    if (userPaused || hoverPaused) return;
    startedAt = performance.now();
    timerId = setTimeout(() => {
      goToStep((currentIndex + 1) % buttons.length);
    }, Math.max(80, remainingMs));
  }

  function goToStep(index) {
    currentIndex = index;
    remainingMs = STEP_MS;
    const activeBtn = buttons[currentIndex];
    const targetStep = activeBtn.dataset.step;

    buttons.forEach((b) => b.classList.toggle("active", b === activeBtn));
    details.forEach((d) => d.classList.toggle("active", d.dataset.step === targetStep));
    restartProgressBar(activeBtn);
    scheduleNext();
  }

  buttons.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      goToStep(idx);
    });
  });

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      userPaused = !userPaused;
      if (userPaused) {
        if (startedAt !== null && !hoverPaused) {
          remainingMs = Math.max(80, remainingMs - (performance.now() - startedAt));
        }
        clearTimer();
      } else {
        scheduleNext();
      }
      updateStatusUI();
    });
  }

  container.addEventListener("mouseenter", () => {
    hoverPaused = true;
    if (!userPaused && startedAt !== null) {
      remainingMs = Math.max(80, remainingMs - (performance.now() - startedAt));
    }
    clearTimer();
    updateStatusUI();
  });

  container.addEventListener("mouseleave", () => {
    hoverPaused = false;
    updateStatusUI();
    scheduleNext();
  });

  updateStatusUI();
  goToStep(0);
}

/* ---------- Qualitative Gallery Filters ---------- */
function initQualFilters() {
  const pills = document.querySelectorAll("#qual-filters .pill-btn");
  const cards = document.querySelectorAll("#qual-grid .qual-card");
  pills.forEach((pill) => {
    pill.addEventListener("click", () => {
      const cat = pill.dataset.filter;
      pills.forEach((p) => p.classList.toggle("active", p === pill));
      cards.forEach((card) => {
        const match = cat === "all" || card.dataset.category === cat;
        card.classList.toggle("hidden", !match);
      });
    });
  });
}

/* ---------- Image Lightbox ---------- */
function initLightbox() {
  const modal = document.getElementById("lightbox");
  const modalImg = document.getElementById("lightbox-img");
  const modalCap = document.getElementById("lightbox-caption");
  const closeBtn = document.getElementById("lightbox-close");
  if (!modal) return;

  function open(src, cap) {
    modalImg.src = src;
    modalCap.textContent = cap || "";
    modal.classList.add("open");
    document.body.style.overflow = "hidden";
  }

  function close() {
    modal.classList.remove("open");
    document.body.style.overflow = "";
  }

  document.querySelectorAll(".zoomable").forEach((img) => {
    img.addEventListener("click", () => {
      open(img.src, img.dataset.caption || img.alt);
    });
  });

  closeBtn.addEventListener("click", close);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) close();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && modal.classList.contains("open")) close();
  });
}

/* ---------- BibTeX Copy ---------- */
function initBibtexCopy() {
  const btn = document.getElementById("copy-bibtex");
  const pre = document.getElementById("bibtex-code");
  if (!btn || !pre) return;

  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(pre.textContent.trim());
      btn.classList.add("copied");
      btn.querySelector("span").textContent = "Copied!";
      setTimeout(() => {
        btn.classList.remove("copied");
        btn.querySelector("span").textContent = "Copy BibTeX";
      }, 1800);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(pre);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
    }
  });
}

/* ---------- Active Nav Link on Scroll ---------- */
function initScrollSpy() {
  const links = Array.from(document.querySelectorAll(".nav-links a"));
  const sections = links
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);

  function update() {
    const pos = window.scrollY + 110;
    let current = sections[0];
    for (const sec of sections) {
      if (sec.offsetTop <= pos) current = sec;
    }
    links.forEach((a) => {
      a.classList.toggle("active", current && a.getAttribute("href") === `#${current.id}`);
    });
  }
  window.addEventListener("scroll", update, { passive: true });
  update();
}

/* ---------- Interactive Charts (Chart.js) ---------- */
function initCharts() {
  if (typeof Chart === "undefined") return;

  Chart.defaults.font.family = '"Google Sans", -apple-system, BlinkMacSystemFont, sans-serif';
  Chart.defaults.color = "#475569";

  // 1. Solver Bias Chart (Table S2)
  const solverCtx = document.getElementById("solverBiasChart");
  if (solverCtx) {
    const models = [
      "Qwen2.5-VL-3B",
      "Qwen2.5-VL-7B",
      "Qwen2.5-VL-32B",
      "Qwen3.5-4B",
      "Qwen3.5-27B",
      "InternVL3.5-8B",
      "LLaVA-OV-7B",
    ];
    const popeCounts = ["89/213", "159/270", "168/219", "85/169", "81/158", "116/176", "57/164"];
    const hallCounts = ["48/330", "114/303", "133/257", "83/228", "82/194", "157/251", "133/405"];

    new Chart(solverCtx, {
      type: "bar",
      data: {
        labels: models,
        datasets: [
          {
            label: "POPE (% unanimous among wrong majority)",
            data: [41.78, 58.89, 76.71, 50.30, 51.27, 65.91, 34.76],
            backgroundColor: "#3b82f6",
            borderRadius: 5,
            barPercentage: 0.78,
          },
          {
            label: "HallusionBench (% unanimous among wrong majority)",
            data: [14.55, 37.62, 51.75, 36.40, 42.27, 62.55, 32.84],
            backgroundColor: "#a78bfa",
            borderRadius: 5,
            barPercentage: 0.78,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            min: 0,
            max: 90,
            grid: { color: "#f1f5f9" },
            title: { display: true, text: "% of wrong majority answers where all 5 draws agree", font: { weight: 600 } },
          },
          y: { grid: { display: false } },
        },
        plugins: {
          legend: { position: "top", labels: { boxWidth: 12, usePointStyle: true } },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const counts = ctx.datasetIndex === 0 ? popeCounts : hallCounts;
                return `${ctx.dataset.label.split(" ")[0]}: ${ctx.raw.toFixed(2)}% (${counts[ctx.dataIndex]} wrong majority)`;
              },
            },
          },
        },
      },
    });
  }

  // 2. Main Results Delta Bar Chart (Table 1)
  const deltaCtx = document.getElementById("qwenDeltaChart");
  if (deltaCtx) {
    const benchmarks = [
      "CV-Bench",
      "MMBench",
      "MathVista",
      "MMMU",
      "MMStar",
      "HallB",
      "RWQA",
      "AI2D",
      "A-OKVQA",
      "POPE",
      "ChartQA",
    ];
    const deltaByBackbone = {
      "qwen35": {
        label: "Qwen3.5-9B (+3.03 avg)",
        deltas: [4.85, 4.80, 4.13, 3.41, 3.20, 3.16, 2.91, 2.65, 2.19, 1.60, 0.40],
      },
      "qwen3": {
        label: "Qwen3-VL-8B (+2.60 avg)",
        deltas: [4.50, 4.15, 2.33, 3.25, 3.00, 2.70, 2.39, 2.58, 1.85, 1.58, 0.32],
      },
      "qwen25": {
        label: "Qwen2.5-VL-7B (+2.88 avg)",
        deltas: [4.70, 4.46, 3.27, 3.07, 3.05, 3.33, 3.09, 2.50, 2.38, 1.41, 0.44],
      },
    };

    const deltaChart = new Chart(deltaCtx, {
      type: "bar",
      data: {
        labels: benchmarks,
        datasets: [
          {
            label: deltaByBackbone.qwen35.label,
            data: deltaByBackbone.qwen35.deltas,
            backgroundColor: (ctx) => (ctx.raw >= 3.0 ? "#1f9d68" : ctx.raw >= 1.5 ? "#3b82f6" : "#94a3b8"),
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            max: 5.5,
            grid: { color: "#f1f5f9" },
            title: { display: true, text: "Gain over Base (percentage points)", font: { weight: 600 } },
          },
          x: { grid: { display: false } },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `Ours vs. Base: +${ctx.raw.toFixed(2)} pp`,
            },
          },
        },
      },
    });

    document.querySelectorAll("#backbone-pills .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#backbone-pills .pill-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const cfg = deltaByBackbone[btn.dataset.backbone];
        deltaChart.data.datasets[0].label = cfg.label;
        deltaChart.data.datasets[0].data = cfg.deltas;
        deltaChart.update();
      });
    });
  }

  // 3. Cross-Family Generality Chart (Table 2)
  const genCtx = document.getElementById("generalityChart");
  if (genCtx) {
    new Chart(genCtx, {
      type: "bar",
      data: {
        labels: ["InternVL3.5-8B", "LLaVA-OneVision-7B", "Gemma3-12B-IT"],
        datasets: [
          {
            label: "Base (7-benchmark avg.)",
            data: [70.30, 63.09, 58.87],
            backgroundColor: "#cbd5e1",
            borderRadius: 6,
          },
          {
            label: "+ Grounded Curriculum (Ours)",
            data: [73.27, 66.92, 62.63],
            backgroundColor: "#1f9d68",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            min: 50,
            max: 78,
            grid: { color: "#f1f5f9" },
            title: { display: true, text: "7-Benchmark Average Accuracy (%)", font: { weight: 600 } },
          },
          x: { grid: { display: false } },
        },
        plugins: {
          legend: { position: "top", labels: { boxWidth: 12, usePointStyle: true } },
          tooltip: {
            callbacks: {
              afterBody: (items) => {
                const idx = items[0].dataIndex;
                const gains = ["+2.97 pp", "+3.83 pp", "+3.76 pp"];
                return `Gain over Base: ${gains[idx]}`;
              },
            },
          },
        },
      },
    });
  }

  // 4. Training Dynamics Chart (Figure 4 / Table S5 — paper pgfplots style)
  const dynCtx = document.getElementById("dynamicsChart");
  if (dynCtx) {
    const steps = ["0", "128", "256", "500", "1k", "2.5k", "5k", "8k"];
    const paperSerif = '"STIX Two Text", "KaTeX_Main", Georgia, serif';
    new Chart(dynCtx, {
      type: "line",
      data: {
        labels: steps,
        datasets: [
          {
            label: "Ours (Evidence + Progress)",
            data: [69.82, 76.07, 79.30, 80.79, 81.77, 82.22, 84.09, 84.63],
            borderColor: "#4285F4",
            backgroundColor: "#4285F4",
            pointBackgroundColor: "#4285F4",
            pointBorderColor: "#4285F4",
            borderWidth: 2.5,
            pointRadius: 4,
            pointHoverRadius: 5.5,
            tension: 0,
          },
          {
            label: "Evidence + Frozen",
            data: [69.82, 75.64, 78.56, 79.72, 80.32, 80.35, 81.82, 82.29],
            borderColor: "#F2A950",
            backgroundColor: "#F2A950",
            pointBackgroundColor: "#F2A950",
            pointBorderColor: "#F2A950",
            borderWidth: 2.2,
            pointRadius: 3.5,
            pointHoverRadius: 5,
            tension: 0,
          },
          {
            label: "Evidence + Entropy",
            data: [69.82, 75.51, 78.21, 79.17, 79.55, 79.48, 80.61, 80.90],
            borderColor: "#A580F2",
            backgroundColor: "#A580F2",
            pointBackgroundColor: "#A580F2",
            pointBorderColor: "#A580F2",
            borderWidth: 2.2,
            pointRadius: 3.5,
            pointHoverRadius: 5,
            tension: 0,
          },
          {
            label: "Agreement + Progress",
            data: [69.82, 71.00, 71.60, 72.00, 72.20, 72.27, 72.36, 72.41],
            borderColor: "#D9483E",
            backgroundColor: "#D9483E",
            pointBackgroundColor: "#D9483E",
            pointBorderColor: "#D9483E",
            borderWidth: 2,
            borderDash: [5, 4],
            pointRadius: 3.2,
            pointHoverRadius: 4.8,
            tension: 0,
          },
          {
            label: "Base model (69.82%)",
            data: [69.82, 69.82, 69.82, 69.82, 69.82, 69.82, 69.82, 69.82],
            borderColor: "#94A3B8",
            backgroundColor: "#94A3B8",
            borderWidth: 1.4,
            borderDash: [5, 5],
            pointRadius: 0,
            pointHoverRadius: 0,
            tension: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          y: {
            min: 68,
            max: 86,
            border: { display: true, color: "#1e293b", width: 1.2 },
            grid: { color: "rgba(148, 163, 184, 0.24)", tickLength: 4 },
            ticks: {
              stepSize: 5,
              color: "#1e293b",
              font: { family: paperSerif, size: 12.5 },
            },
            title: {
              display: true,
              text: "In-domain accuracy (%)",
              color: "#0f172a",
              font: { family: paperSerif, size: 13.5, weight: 600 },
            },
          },
          x: {
            border: { display: true, color: "#1e293b", width: 1.2 },
            grid: { color: "rgba(148, 163, 184, 0.16)", tickLength: 4 },
            ticks: {
              color: "#1e293b",
              font: { family: paperSerif, size: 12.5 },
            },
            title: {
              display: true,
              text: "Solver updates",
              color: "#0f172a",
              font: { family: paperSerif, size: 13.5, weight: 600 },
            },
          },
        },
        plugins: {
          legend: {
            position: "top",
            labels: {
              usePointStyle: true,
              pointStyle: "circle",
              boxWidth: 8,
              boxHeight: 8,
              padding: 14,
              color: "#1e293b",
              font: { family: paperSerif, size: 12.5 },
            },
          },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${ctx.raw.toFixed(2)}%`,
            },
          },
        },
      },
    });
  }
}
