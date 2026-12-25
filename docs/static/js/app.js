/* ==========================================================================
   What to Trust, What to Learn — Interactive Project Page Logic
   All paper metrics verbatim from Tables 1-3, S2, S5, S10, S11
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  initVideoChapters();
  initTabs();
  initSceneFilter();
  initStepper();
  initTeachingWindow();
  initDumbbellChart();
  initQualFilters();
  initLightbox();
  initBibtexCopy();
  initCharts();
});

/* ---------- 1. Chaptered Video Player (AstroWM-inspired) ---------- */
function initVideoChapters() {
  const video = document.getElementById("explainer-video");
  const bar = document.getElementById("video-chapters");
  if (!video || !bar) return;

  const buttons = Array.from(bar.querySelectorAll(".chapter-btn"));
  const times = buttons.map((b) => parseFloat(b.dataset.time || "0"));

  function setActiveByTime(t) {
    let activeIdx = 0;
    for (let i = 0; i < times.length; i++) {
      if (t + 0.15 >= times[i]) activeIdx = i;
    }
    buttons.forEach((b, i) => b.classList.toggle("active", i === activeIdx));
  }

  function seekAndPlay(target) {
    const doSeek = () => {
      try {
        video.currentTime = target;
      } catch (_) {}
      setActiveByTime(target);
      const p = video.play();
      if (p && typeof p.catch === "function") p.catch(() => {});
    };
    if (video.readyState >= 1) {
      doSeek();
    } else {
      video.addEventListener("loadedmetadata", doSeek, { once: true });
      video.load();
    }
  }

  buttons.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      seekAndPlay(times[idx]);
    });
  });

  video.addEventListener("timeupdate", () => setActiveByTime(video.currentTime));
}

/* ---------- 2. Generic Tab Groups ---------- */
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

/* ---------- 3. Proposer Bias Scene Filter ---------- */
function initSceneFilter() {
  const pills = document.querySelectorAll("#scene-filter-pills .pill-btn");
  const cards = document.querySelectorAll("#scene-grid .scene-card");
  if (!pills.length) return;

  pills.forEach((pill) => {
    pill.addEventListener("click", () => {
      const f = pill.dataset.sfilter;
      pills.forEach((p) => p.classList.toggle("active", p === pill));
      cards.forEach((c) => {
        const match = f === "all" || c.dataset.stype === f;
        c.classList.toggle("dimmed", !match);
      });
    });
  });
}

/* ---------- 4. Animated Main Architecture Figure + 5-Stage Stepper ---------- */
function initStepper() {
  const container = document.getElementById("method-stepper");
  if (!container) return;

  const buttons = Array.from(container.querySelectorAll(".step-btn"));
  const details = Array.from(container.querySelectorAll(".step-detail"));
  const hotspots = Array.from(container.querySelectorAll(".arch-hotspot"));
  const archStage = document.getElementById("arch-stage");
  const archCutout = document.getElementById("arch-cutout");
  const archRing = document.getElementById("arch-ring");
  const spotlightBtn = document.getElementById("arch-spotlight-btn");
  const spotlightLabel = document.getElementById("arch-spotlight-label");
  const toggleBtn = document.getElementById("stepper-toggle");
  const paperFigBtn = document.getElementById("view-paper-fig-btn");
  const paperFigImg = document.getElementById("paper-framework-src");
  if (!buttons.length) return;

  // Exact panel coordinates in framework.png (1000 x 479.5 viewBox, verified from ArchSteady.tsx)
  const regions = [
    { x: 4, y: 2.5, w: 296, h: 358, color: "#0d9488" },   // Stage 1: Grounded candidates
    { x: 308, y: 2.5, w: 248, h: 358, color: "#0284c7" }, // Stage 2: Learned selection
    { x: 574, y: 2.5, w: 227, h: 358, color: "#1565c0" }, // Stage 3: Matched Solver trials
    { x: 813, y: 2.5, w: 181, h: 358, color: "#d9483e" }, // Stage 4: Commit & credit
    { x: 122, y: 398, w: 872, h: 78, color: "#1b8a5a" },  // Stage 5: Objectives & Inference
  ];

  const STEP_MS = 5200;
  let currentIndex = 0;
  let remainingMs = STEP_MS;
  let startedAt = null;
  let timerId = null;
  let userPaused = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let hoverPaused = false;
  let spotlightOn = true;
  let spotAnimId = null;
  let curRect = { ...regions[0] };

  function setSvgRect(el, r) {
    if (!el) return;
    el.setAttribute("x", r.x.toFixed(1));
    el.setAttribute("y", r.y.toFixed(1));
    el.setAttribute("width", r.w.toFixed(1));
    el.setAttribute("height", r.h.toFixed(1));
  }

  function animateSpotlightTo(target) {
    if (!archCutout || !archRing) return;
    if (spotAnimId !== null) cancelAnimationFrame(spotAnimId);

    const from = { ...curRect };
    const start = performance.now();
    const dur = 460;
    archRing.setAttribute("stroke", target.color);

    function frame(now) {
      const t = Math.min(1, (now - start) / dur);
      const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      curRect = {
        x: from.x + (target.x - from.x) * ease,
        y: from.y + (target.y - from.y) * ease,
        w: from.w + (target.w - from.w) * ease,
        h: from.h + (target.h - from.h) * ease,
        color: target.color,
      };
      setSvgRect(archCutout, curRect);
      setSvgRect(archRing, curRect);
      if (t < 1) {
        spotAnimId = requestAnimationFrame(frame);
      } else {
        spotAnimId = null;
      }
    }
    spotAnimId = requestAnimationFrame(frame);
  }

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

    buttons.forEach((b) => {
      const isActive = b === activeBtn;
      b.classList.toggle("active", isActive);
      b.setAttribute("aria-selected", String(isActive));
    });
    details.forEach((d) => d.classList.toggle("active", d.dataset.step === targetStep));
    restartProgressBar(activeBtn);
    animateSpotlightTo(regions[currentIndex] || regions[0]);
    scheduleNext();
  }

  buttons.forEach((btn, idx) => btn.addEventListener("click", () => goToStep(idx)));
  hotspots.forEach((hs) => {
    hs.addEventListener("click", () => {
      const idx = parseInt(hs.dataset.stepIdx, 10);
      if (!Number.isNaN(idx)) goToStep(idx);
    });
  });

  if (spotlightBtn && archStage) {
    spotlightBtn.addEventListener("click", () => {
      spotlightOn = !spotlightOn;
      archStage.classList.toggle("spotlight-off", !spotlightOn);
      spotlightBtn.classList.toggle("active-pill", spotlightOn);
      spotlightBtn.setAttribute("aria-pressed", String(spotlightOn));
      if (spotlightLabel) spotlightLabel.textContent = spotlightOn ? "Spotlight: On" : "Spotlight: Off";
    });
  }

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

  if (paperFigBtn && paperFigImg) {
    paperFigBtn.addEventListener("click", () => {
      if (typeof window.__openLightbox === "function") {
        window.__openLightbox(paperFigImg.src, paperFigImg.dataset.caption);
      }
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

  setSvgRect(archCutout, regions[0]);
  setSvgRect(archRing, regions[0]);
  updateStatusUI();
  goToStep(0);
}

/* ---------- 5. Signature Interactive Teaching Window (Step 1,480) ---------- */
function initTeachingWindow() {
  const root = document.getElementById("window-instrument");
  if (!root) return;

  // Real COCO Step-1,480 photos with visually verified anchor & witness box coordinates (%)
  const scenes = [
    {
      id: "Photo 1 of 4 · Living Room",
      img: "static/images/qual/window_000000226296.jpg",
      b0: {
        question: "“Which object is left of the chair and below the tv?”",
        anchorsText: "chair, tv",
        witnessText: "{ couch }",
        anchors: [
          { label: "chair", x: 42, y: 62, w: 10, h: 19 },
          { label: "tv", x: 65, y: 35, w: 23, h: 23 },
        ],
        witness: { label: "couch (witness)", x: 22, y: 62, w: 18, h: 17, labelBelow: true },
      },
      b1: {
        question: "“Which object is right of the chair and above the couch?”",
        anchorsText: "chair, couch",
        witnessText: "{ tv }",
        anchors: [
          { label: "chair", x: 42, y: 62, w: 10, h: 19 },
          { label: "couch", x: 22, y: 62, w: 18, h: 17 },
        ],
        witness: { label: "tv (witness)", x: 65, y: 35, w: 23, h: 23 },
      },
    },
    {
      id: "Photo 2 of 4 · Lounge",
      img: "static/images/qual/window_000000292871.jpg",
      b0: {
        question: "“Which object is right of the tv and below the tv?”",
        anchorsText: "tv",
        witnessText: "{ chair }",
        anchors: [{ label: "tv", x: 60, y: 37, w: 13, h: 14 }],
        witness: { label: "chair (witness)", x: 79, y: 52, w: 20, h: 36 },
      },
      b1: {
        question: "“Which object is left of the chair and below the tv?”",
        anchorsText: "chair, tv",
        witnessText: "{ couch }",
        anchors: [
          { label: "chair", x: 79, y: 52, w: 20, h: 36 },
          { label: "tv", x: 60, y: 37, w: 13, h: 14 },
        ],
        witness: { label: "couch (witness)", x: 16, y: 56, w: 36, h: 42 },
      },
    },
    {
      id: "Photo 3 of 4 · Desk Setup",
      img: "static/images/qual/window_000000376078.jpg",
      b0: {
        question: "“Which object is left of the tv and below the tv?”",
        anchorsText: "tv (monitor)",
        witnessText: "{ keyboard }",
        anchors: [{ label: "tv", x: 60, y: 15, w: 29, h: 44 }],
        witness: { label: "keyboard (witness)", x: 17, y: 52, w: 39, h: 35 },
      },
      b1: {
        question: "“Which object is right of the keyboard and below the tv?”",
        anchorsText: "keyboard, tv",
        witnessText: "{ mouse }",
        anchors: [
          { label: "keyboard", x: 17, y: 52, w: 39, h: 35 },
          { label: "tv", x: 60, y: 15, w: 29, h: 44 },
        ],
        witness: { label: "mouse (witness)", x: 59, y: 65, w: 9, h: 25 },
      },
    },
    {
      id: "Photo 4 of 4 · Banquet Table",
      img: "static/images/qual/window_000000426844.jpg",
      b0: {
        question: "“Which object is left of the person and below the wine glass?”",
        anchorsText: "person, wine glass",
        witnessText: "{ knife } (shared by B₀ & B₁)",
        anchors: [
          { label: "person", x: 84, y: 32, w: 15, h: 48 },
          { label: "wine glass", x: 62, y: 46, w: 6, h: 14 },
        ],
        witness: { label: "knife (witness)", x: 58, y: 84, w: 6, h: 13 },
      },
      b1: {
        question: "“Which object is left of the person and below the wine glass?”",
        anchorsText: "person, wine glass",
        witnessText: "{ knife } (shared by B₀ & B₁)",
        anchors: [
          { label: "person", x: 84, y: 32, w: 15, h: 48 },
          { label: "wine glass", x: 62, y: 46, w: 6, h: 14 },
        ],
        witness: { label: "knife (witness)", x: 58, y: 84, w: 6, h: 13 },
      },
    },
  ];

  let activeScene = 0;
  let activeBranch = "b0";

  const mainImg = document.getElementById("wi-main-img");
  const svg = document.getElementById("wi-overlay-svg");
  const viewBadge = document.getElementById("wi-view-badge");
  const showBoxes = document.getElementById("wi-show-boxes");
  const branchPill = document.getElementById("wi-branch-pill");
  const sceneIdEl = document.getElementById("wi-scene-id");
  const questionEl = document.getElementById("wi-question");
  const anchorsEl = document.getElementById("wi-anchors");
  const witnessEl = document.getElementById("wi-witness");
  const thumbs = Array.from(document.querySelectorAll("#wi-filmstrip .wi-thumb"));
  const branchBtns = Array.from(document.querySelectorAll("#wi-branch-toggle .seg-btn"));

  function renderSvgBoxes(item) {
    const parts = [];
    item.anchors.forEach((a) => {
      const ly = Math.max(4, a.y - 1.5);
      parts.push(
        `<rect x="${a.x}" y="${a.y}" width="${a.w}" height="${a.h}" rx="1.2" fill="rgba(37, 99, 235, 0.14)" stroke="#60a5fa" stroke-width="0.65" stroke-dasharray="1.8 1.2" />`,
        `<rect x="${a.x}" y="${ly - 3.6}" width="${Math.max(10, a.label.length * 1.45 + 3)}" height="4.2" rx="0.9" fill="#1d4ed8" />`,
        `<text x="${a.x + 1.4}" y="${ly - 0.7}" fill="#ffffff" font-size="2.7" font-family="Google Sans, sans-serif" font-weight="600">${a.label}</text>`
      );
    });
    const w = item.witness;
    const wly = w.labelBelow || w.y <= 10 ? Math.min(96, w.y + w.h + 4.8) : w.y - 1.5;
    const wWidth = Math.min(28, w.label.length * 1.28 + 3.0);
    const wX = Math.max(1, Math.min(w.x, 99 - wWidth));
    parts.push(
      `<rect x="${w.x}" y="${w.y}" width="${w.w}" height="${w.h}" rx="1.2" fill="rgba(27, 138, 90, 0.20)" stroke="#34d399" stroke-width="0.85" />`,
      `<rect x="${wX}" y="${wly - 3.8}" width="${wWidth}" height="4.4" rx="0.9" fill="#157347" />`,
      `<text x="${wX + 1.4}" y="${wly - 0.8}" fill="#ffffff" font-size="2.6" font-family="Google Sans, sans-serif" font-weight="700">${w.label}</text>`
    );
    svg.innerHTML = parts.join("");
  }

  function render() {
    const s = scenes[activeScene];
    const item = s[activeBranch];
    mainImg.src = s.img;
    sceneIdEl.textContent = s.id;
    questionEl.textContent = item.question;
    anchorsEl.textContent = item.anchorsText;
    witnessEl.textContent = item.witnessText;

    branchPill.textContent = activeBranch === "b0" ? "Branch B₀" : "Branch B₁";
    branchPill.className = `branch-tag ${activeBranch}`;

    renderSvgBoxes(item);
    const boxesOn = showBoxes ? showBoxes.checked : true;
    svg.classList.toggle("hidden-boxes", !boxesOn);
    viewBadge.textContent = boxesOn
      ? "Compiler view: RT-DETRv2 anchors & witness"
      : "Solver view: raw image + question only (zero boxes)";

    thumbs.forEach((t, i) => t.classList.toggle("active", i === activeScene));
    branchBtns.forEach((b) => b.classList.toggle("active", b.dataset.branch === activeBranch));
  }

  thumbs.forEach((t, idx) => {
    t.addEventListener("click", () => {
      activeScene = idx;
      render();
    });
  });

  branchBtns.forEach((b) => {
    b.addEventListener("click", () => {
      activeBranch = b.dataset.branch;
      render();
    });
  });

  if (showBoxes) showBoxes.addEventListener("change", render);

  // Interactive Fair Coin Flipper
  const coinBtn = document.getElementById("wi-coin-btn");
  const coinDisc = document.getElementById("wi-coin-disc");
  const coinResult = document.getElementById("wi-coin-result");
  let flips = 0;

  if (coinBtn && coinDisc && coinResult) {
    coinBtn.addEventListener("click", () => {
      flips += 1;
      coinDisc.classList.remove("spinning");
      void coinDisc.offsetWidth;
      coinDisc.classList.add("spinning");
      const pick = Math.random() < 0.5 ? 0 : 1;
      coinDisc.textContent = pick === 0 ? "θ₀" : "θ₁";
      coinResult.innerHTML =
        pick === 0
          ? `Simulated flip #${flips}: coin picks <strong>&theta;&#8320;</strong> (also matches higher probe utility U&#8320;)`
          : `Simulated flip #${flips}: coin picks <strong>&theta;&#8321;</strong> (keeps updates on-policy despite U&#8320; &gt; U&#8321;)`;
    });
  }

  render();
}

/* ---------- 6. Visual Dumbbell Delta Chart (Table 1, S2-JEPA style) ---------- */
function initDumbbellChart() {
  const listEl = document.getElementById("dumbbell-list");
  const summaryEl = document.getElementById("dumbbell-summary");
  const pills = document.querySelectorAll("#dumbbell-pills .pill-btn");
  if (!listEl) return;

  const data = {
    qwen35: {
      summary:
        "Qwen3.5-9B improves from <strong>75.58% &rarr; 78.61% (+3.03 avg)</strong>, led by CV-Bench (+4.85) and MMBench (+4.80), while out-of-grammar ChartQA shifts +0.40.",
      rows: [
        { name: "CV-Bench", base: 86.16, ours: 91.01 },
        { name: "MMBench", base: 83.51, ours: 88.31 },
        { name: "MathVista", base: 53.80, ours: 57.93 },
        { name: "MMMU", base: 64.11, ours: 67.52 },
        { name: "MMStar", base: 70.87, ours: 74.07 },
        { name: "HallB", base: 72.13, ours: 75.29 },
        { name: "RWQA", base: 75.56, ours: 78.47 },
        { name: "AI2D", base: 85.36, ours: 88.01 },
        { name: "A-OKVQA", base: 64.50, ours: 66.69 },
        { name: "POPE", base: 89.28, ours: 90.88 },
        { name: "ChartQA", base: 86.12, ours: 86.52 },
      ],
    },
    qwen3: {
      summary:
        "Qwen3-VL-8B improves from <strong>74.88% &rarr; 77.48% (+2.60 avg)</strong>, with top gains on CV-Bench (+4.50) and MMBench (+4.15).",
      rows: [
        { name: "CV-Bench", base: 86.72, ours: 91.22 },
        { name: "MMBench", base: 85.14, ours: 89.29 },
        { name: "MMMU", base: 60.56, ours: 63.81 },
        { name: "MMStar", base: 65.33, ours: 68.33 },
        { name: "HallB", base: 71.82, ours: 74.52 },
        { name: "AI2D", base: 83.74, ours: 86.32 },
        { name: "RWQA", base: 70.59, ours: 72.98 },
        { name: "MathVista", base: 60.60, ours: 62.93 },
        { name: "A-OKVQA", base: 65.64, ours: 67.49 },
        { name: "POPE", base: 88.63, ours: 90.21 },
        { name: "ChartQA", base: 84.92, ours: 85.24 },
      ],
    },
    qwen25: {
      summary:
        "Qwen2.5-VL-7B improves from <strong>73.63% &rarr; 76.51% (+2.88 avg)</strong>, led by CV-Bench (+4.70) and MMBench (+4.46).",
      rows: [
        { name: "CV-Bench", base: 80.17, ours: 84.87 },
        { name: "MMBench", base: 83.08, ours: 87.54 },
        { name: "HallB", base: 69.51, ours: 72.84 },
        { name: "MathVista", base: 69.00, ours: 72.27 },
        { name: "RWQA", base: 70.07, ours: 73.16 },
        { name: "MMMU", base: 51.78, ours: 54.85 },
        { name: "MMStar", base: 62.33, ours: 65.38 },
        { name: "AI2D", base: 82.90, ours: 85.40 },
        { name: "A-OKVQA", base: 66.57, ours: 68.95 },
        { name: "POPE", base: 88.16, ours: 89.57 },
        { name: "ChartQA", base: 86.40, ours: 86.84 },
      ],
    },
  };

  function renderBackbone(key) {
    const cfg = data[key];
    if (!cfg) return;
    if (summaryEl) summaryEl.innerHTML = cfg.summary;

    const minV = 48;
    const maxV = 95;
    const toPct = (v) => Math.max(0, Math.min(100, ((v - minV) / (maxV - minV)) * 100));

    listEl.innerHTML = cfg.rows
      .map((r) => {
        const delta = r.ours - r.base;
        const pBase = toPct(r.base);
        const pOurs = toPct(r.ours);
        const left = Math.min(pBase, pOurs);
        const width = Math.abs(pOurs - pBase);
        const mildClass = delta < 1.0 ? " mild" : "";
        return `
          <div class="db-row" title="${r.name}: Base ${r.base.toFixed(2)}% → Ours ${r.ours.toFixed(2)}% (+${delta.toFixed(2)})">
            <span class="db-name">${r.name}</span>
            <div class="db-track">
              <div class="db-axis"></div>
              <div class="db-bar" style="left:${left.toFixed(1)}%;width:${Math.max(1.2, width).toFixed(1)}%;"></div>
              <div class="db-dot base" style="left:${pBase.toFixed(1)}%;"></div>
              <div class="db-dot ours" style="left:${pOurs.toFixed(1)}%;"></div>
            </div>
            <div class="db-vals">
              <span class="db-score">${r.ours.toFixed(1)}</span>
              <span class="db-delta${mildClass}">+${delta.toFixed(2)}</span>
            </div>
          </div>
        `;
      })
      .join("");
  }

  pills.forEach((p) => {
    p.addEventListener("click", () => {
      pills.forEach((b) => b.classList.toggle("active", b === p));
      renderBackbone(p.dataset.backbone);
    });
  });

  renderBackbone("qwen35");
}

/* ---------- 7. Qualitative Gallery Filters ---------- */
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

/* ---------- 8. Image Lightbox ---------- */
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

  window.__openLightbox = open;

  document.querySelectorAll(".zoomable").forEach((img) => {
    img.addEventListener("click", () => open(img.src, img.dataset.caption || img.alt));
  });

  closeBtn.addEventListener("click", close);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) close();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && modal.classList.contains("open")) close();
  });
}

/* ---------- 9. BibTeX Copy ---------- */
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

/* ---------- 10. Interactive Charts (Solver Bias + Playable Training Replay) ---------- */
function initCharts() {
  if (typeof Chart === "undefined") return;

  Chart.defaults.font.family = '"Google Sans", -apple-system, BlinkMacSystemFont, sans-serif';
  Chart.defaults.color = "#475569";

  /* 10A. Solver Bias Chart synced with Model Scale Inspector (Table S2) */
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
    const popeVals = [41.78, 58.89, 76.71, 50.30, 51.27, 65.91, 34.76];
    const hallVals = [14.55, 37.62, 51.75, 36.40, 42.27, 62.55, 32.84];
    const popeCounts = ["89 of 213", "159 of 270", "168 of 219", "85 of 169", "81 of 158", "116 of 176", "57 of 164"];
    const hallCounts = ["48 of 330", "114 of 303", "133 of 257", "83 of 228", "82 of 194", "157 of 251", "133 of 405"];

    let selectedIdx = 2; // Highlight Qwen2.5-VL-32B peak (76.71%)

    const solverChart = new Chart(solverCtx, {
      type: "bar",
      data: {
        labels: models,
        datasets: [
          {
            label: "POPE (% unanimous among wrong majority)",
            data: popeVals,
            backgroundColor: (ctx) => (ctx.dataIndex === selectedIdx ? "#d9483e" : "rgba(59, 130, 246, 0.72)"),
            borderRadius: 0,
            categoryPercentage: 0.84,
            barPercentage: 0.90,
          },
          {
            label: "HallusionBench (% unanimous among wrong majority)",
            data: hallVals,
            backgroundColor: (ctx) => (ctx.dataIndex === selectedIdx ? "#7c3aed" : "rgba(167, 139, 250, 0.65)"),
            borderRadius: 0,
            categoryPercentage: 0.84,
            barPercentage: 0.90,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        onClick: (_, elements) => {
          if (elements && elements.length > 0) {
            selectModel(elements[0].index);
          }
        },
        scales: {
          x: {
            min: 0,
            max: 90,
            ticks: { stepSize: 10 },
            grid: { color: "#f1f5f9" },
            title: { display: true, text: "% of wrong majority answers where all 5 draws agree", font: { weight: 600 } },
          },
          y: { grid: { display: false } },
        },
        plugins: {
          legend: { position: "top", labels: { boxWidth: 14, boxHeight: 10, usePointStyle: false } },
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

    const modelPills = Array.from(document.querySelectorAll("#solver-model-pills .pill-btn"));
    const nameEl = document.getElementById("sb-model-name");
    const popePctEl = document.getElementById("sb-pope-pct");
    const popeCntEl = document.getElementById("sb-pope-cnt");
    const hallPctEl = document.getElementById("sb-hall-pct");
    const hallCntEl = document.getElementById("sb-hall-cnt");
    const popeMatEl = document.getElementById("sb-pope-matrix");
    const hallMatEl = document.getElementById("sb-hall-matrix");

    function renderMatrix(el, pct) {
      if (!el) return;
      const lit = Math.round((pct / 100) * 20);
      el.innerHTML = Array.from({ length: 20 }, (_, i) => `<span class="vm-cell${i < lit ? " unanimous" : ""}"></span>`).join("");
    }

    function selectModel(idx) {
      selectedIdx = idx;
      if (nameEl) nameEl.textContent = models[idx];
      if (popePctEl) popePctEl.textContent = `${popeVals[idx].toFixed(2)}%`;
      if (popeCntEl) popeCntEl.textContent = `${popeCounts[idx]} wrong majorities are 5/5 unanimous`;
      if (hallPctEl) hallPctEl.textContent = `${hallVals[idx].toFixed(2)}%`;
      if (hallCntEl) hallCntEl.textContent = `${hallCounts[idx]} wrong majorities are 5/5 unanimous`;
      renderMatrix(popeMatEl, popeVals[idx]);
      renderMatrix(hallMatEl, hallVals[idx]);
      modelPills.forEach((p, i) => p.classList.toggle("active", i === idx));
      solverChart.update();
    }

    modelPills.forEach((p) => {
      p.addEventListener("click", () => selectModel(parseInt(p.dataset.idx, 10)));
    });

    // Mini 5-draw consensus vs detector evidence toggle
    const drawBtn = document.getElementById("draw-mode-btn");
    const drawRow = document.getElementById("draw-demo-row");
    const drawVerdict = document.getElementById("draw-demo-verdict");
    let groundedMode = false;
    if (drawBtn && drawRow && drawVerdict) {
      drawBtn.addEventListener("click", () => {
        groundedMode = !groundedMode;
        if (groundedMode) {
          drawBtn.textContent = "Back to Majority Vote";
          drawRow.innerHTML =
            '<span class="draw-chip grounded">RT-DETRv2: dog (0.94)</span>' +
            '<span class="draw-chip grounded">RT-DETRv2: bench (0.91)</span>' +
            '<span class="draw-chip grounded">Supported W(I,q) = { dog }</span>';
          drawVerdict.innerHTML =
            '<strong>Detector evidence sees:</strong> verified visual witnesses override the 5/5 hallucinated consensus &rarr; <span class="delta-pos">corrects 36% of unanimous errors</span>.';
        } else {
          drawBtn.textContent = "Switch to Detector Evidence";
          drawRow.innerHTML =
            '<span class="draw-chip wrong">Draw 1: &ldquo;Yes&rdquo;</span>' +
            '<span class="draw-chip wrong">Draw 2: &ldquo;Yes&rdquo;</span>' +
            '<span class="draw-chip wrong">Draw 3: &ldquo;Yes&rdquo;</span>' +
            '<span class="draw-chip wrong">Draw 4: &ldquo;Yes&rdquo;</span>' +
            '<span class="draw-chip wrong">Draw 5: &ldquo;Yes&rdquo;</span>';
          drawVerdict.innerHTML =
            '<strong>Majority vote sees:</strong> 5/5 agreement (100% confidence) &rarr; <span class="delta-neg">wrong answer certified as ground truth</span>.';
        }
      });
    }

    selectModel(selectedIdx);
  }

  /* 10B. Training Dynamics Figure (Figure 4 / Table S5 — Paper Serif Style) */
  const dynCtx = document.getElementById("dynamicsChart");
  if (dynCtx) {
    const stepLabels = ["0", "128", "256", "500", "1k", "2.5k", "5k", "8k"];
    const paperSerif = '"STIX Two Text", "KaTeX_Main", Georgia, serif';
    new Chart(dynCtx, {
      type: "line",
      data: {
        labels: stepLabels,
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
