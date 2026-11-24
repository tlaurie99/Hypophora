/* Chip · Mission Control — shared runtime for all tabs.
 *
 * Tab contract (tabs/*.js):
 *   App.register({ id, label, order, mount(el), update(state) })
 *     mount(el)      called once, the first time the tab is shown; el is the tab's <section>
 *     update(state)  called after mount and on every poll while the tab is visible (state = /api/state)
 * Helpers: App.api(path), App.state, App.colors, App.fmt, App.chart(canvas, config), App.legend(el, items, onToggle),
 *          App.openDoc(path, title), App.el(html), App.stageMeta, App.cellLabel(run)
 */
(function () {
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const tabs = [];
  const mounted = new Set();
  let active = null;
  const POLL_MS = 10000;

  // ------------------------------------------------------------------ api
  // Which attempt is shown: live runs/ (default) or an archived attempt (?attempt=<name> in the page URL).
  const ATTEMPT = new URLSearchParams(location.search).get("attempt") || "";
  async function api(path) {
    if (ATTEMPT && path.startsWith("/api/")) path += (path.includes("?") ? "&" : "?") + `attempt=${encodeURIComponent(ATTEMPT)}`;
    const r = await fetch(path, { cache: "no-store" });
    if (!r.ok) throw new Error(`${path}: ${r.status}`);
    return r.json();
  }

  // ------------------------------------------------------------------ colors (dataviz palette; identity = entity)
  const VARIANT_SLOT = { hudson: "--series-1", lga: "--series-2", teb: "--series-3" };
  const colors = {
    css,
    variant: (v) => css(VARIANT_SLOT[v] || "--series-7"),
    // cell = variant hue + fairness dash (composite encoding: 3 hues validate all-pairs)
    cell: (run) => ({ color: colors.variant(run.variant), dash: run.fairness === "nodelay" ? [] : [6, 4] }),
    series: (i) => css(`--series-${(i % 8) + 1}`),
    // reward term groups (by term type in the spec), fixed order
    termType: { penalty: "--series-8", bonus: "--series-3", potential: "--series-1", progress: "--series-6", event: "--series-4", terminal: "--series-7", outcome: "--series-5" },
    term: (type) => css(colors.termType[type] || "--text-muted"),
    status: { good: css("--good"), warning: css("--warning"), serious: css("--serious"), critical: css("--critical") },
    alpha: (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; },
  };

  // ------------------------------------------------------------------ formatting
  const fmt = {
    num: (v, d = 2) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d)),
    int: (v) => (v == null ? "—" : Math.round(v).toLocaleString("en-US")),
    steps: (v) => v == null ? "—" : v >= 1e6 ? `${(v / 1e6).toFixed(v >= 1e7 ? 0 : 1)}M` : v >= 1e3 ? `${Math.round(v / 1e3)}k` : `${v}`,
    pct: (v, d = 0) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`),
    usd: (v) => (v == null ? "—" : `$${Number(v).toFixed(2)}`),
    dur: (s) => { if (s == null || !isFinite(s)) return "—"; s = Math.max(0, Math.round(s));
      const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
      return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(s % 60).padStart(2, "0")}s` : `${s}s`; },
    ago: (t) => (t == null ? "—" : fmt.dur(Date.now() / 1000 - t) + " ago"),
    esc: (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])),
  };

  const stageMeta = {
    control: { n: 1, label: "Control", chapter: "Keep a dead-stick A320 flying", shared: true },
    energy: { n: 2, label: "Energy", chapter: "Best glide: speed is altitude", shared: true },
    navigation: { n: 3, label: "Navigation", chapter: "Turn for the runway / river", shared: false },
    touchdown: { n: 4, label: "Touchdown", chapter: "Flare: land it or ditch it", shared: false },
    waypoints: { n: 5, label: "Waypoints", chapter: "Fly the route, waypoint by waypoint, and land", shared: false },
  };
  /** Stages trained once and shared by every cell: [] in the two-phase curriculum. An archived attempt that has a
   * shared dir keeps showing it even when the current config shares nothing. */
  const sharedStages = (s) => (s && s.shared) ? ["control", "energy"]
    : ((((s && s.train_config) || {}).shared || {}).stages ?? ["control", "energy"]);
  /** Stages the current curriculum trains, in order (two-phase: navigation, touchdown). */
  const activeStages = (s) => {
    const cell = ((s && s.train_config) || {}).cell_stages;
    return [...sharedStages(s), ...(cell && !(s && s.shared) ? cell : ["navigation", "touchdown"])];
  };
  /** Renumber stageMeta for the active curriculum, so two-phase shows navigation = 1, touchdown = 2. */
  function applyCurriculum(s) {
    const act = activeStages(s), shared = sharedStages(s);
    Object.keys(stageMeta).forEach((k) => {
      const i = act.indexOf(k);
      stageMeta[k].n = i >= 0 ? i + 1 : null;
      stageMeta[k].shared = shared.includes(k);
    });
  }
  const VARIANT_NAME = { hudson: "Hudson", lga: "LaGuardia", teb: "Teterboro" };
  const cellLabel = (r) => `${VARIANT_NAME[r.variant] || r.variant} · ${r.fairness === "nodelay" ? "no delay" : "35 s delay"}`;

  // ------------------------------------------------------------------ charts
  let tipEl = null;
  function tooltipEl() {
    if (!tipEl) { tipEl = document.createElement("div"); tipEl.className = "tip"; tipEl.style.display = "none"; document.body.appendChild(tipEl); }
    return tipEl;
  }
  function externalTooltip(ctx) {
    const t = ctx.tooltip, el = tooltipEl();
    if (!t || t.opacity === 0) { el.style.display = "none"; return; }
    const title = (t.title || []).join(" ");
    // value axis: y normally, x on horizontal bars (indexAxis "y"), where parsed.y is the category index
    const vAx = ctx.chart.options.indexAxis === "y" ? "x" : "y";
    const rows = (t.dataPoints || []).filter((p) => p.raw != null && (p.parsed[vAx] != null)).map((p) => {
      const ds = p.dataset, v = p.parsed[vAx];
      const isBar = (ds.type || ctx.chart.config.type) === "bar";   // bar borders are the surface-coloured gaps
      const sw = !isBar && ds.borderColor && typeof ds.borderColor === "string" ? ds.borderColor : ds.backgroundColor;
      const val = ds.tooltipFormat ? ds.tooltipFormat(v, p) : fmt.num(v, Math.abs(v) >= 100 ? 0 : 3);
      return `<div class="row"><span class="k"><span style="width:8px;height:8px;border-radius:2px;background:${sw}"></span>${fmt.esc(ds.label)}</span><span class="v">${val}</span></div>`;
    });
    if (!rows.length) { el.style.display = "none"; return; }
    el.innerHTML = `<div class="tt">${fmt.esc(title)}</div>${rows.join("")}`;
    el.style.display = "block";
    const r = ctx.chart.canvas.getBoundingClientRect();
    let x = r.left + t.caretX + 14, y = r.top + t.caretY - 10;
    const w = el.offsetWidth, h = el.offsetHeight;
    if (x + w > window.innerWidth - 8) x = r.left + t.caretX - w - 14;
    if (y + h > window.innerHeight - 8) y = window.innerHeight - h - 8;
    el.style.left = `${x}px`; el.style.top = `${Math.max(8, y)}px`;
  }
  const crosshair = {
    id: "crosshair",
    afterDatasetsDraw(chart) {
      const a = chart.tooltip && chart.tooltip.getActiveElements();
      if (!a || !a.length || chart.config.type === "bar" || chart.options.plugins.crosshair === false) return;
      const x = a[0].element.x, { top, bottom } = chart.chartArea, c = chart.ctx;
      c.save(); c.strokeStyle = "rgba(255,255,255,.18)"; c.lineWidth = 1; c.setLineDash([3, 3]);
      c.beginPath(); c.moveTo(x, top); c.lineTo(x, bottom); c.stroke(); c.restore();
    },
  };
  // horizontal threshold lines: options.plugins.thresholds = [{y, label, color}]
  const thresholds = {
    id: "thresholds",
    afterDraw(chart, _a, opts) {
      const list = (opts && opts.lines) || [];
      if (!list.length || !chart.scales.y) return;
      const c = chart.ctx, { left, right } = chart.chartArea;
      list.forEach((t) => {
        const y = chart.scales.y.getPixelForValue(t.y);
        if (y < chart.chartArea.top || y > chart.chartArea.bottom) return;
        c.save(); c.strokeStyle = t.color || "rgba(250,178,25,.7)"; c.setLineDash([5, 4]); c.lineWidth = 1;
        c.beginPath(); c.moveTo(left, y); c.lineTo(right, y); c.stroke();
        if (t.label) { c.fillStyle = t.color || "rgba(250,178,25,.9)"; c.font = "11px Geist Mono, monospace"; c.textAlign = "right";
          c.fillText(t.label, right - 4, y - 4); }
        c.restore();
      });
    },
  };
  // vertical bands: options.plugins.bands = {items:[{x0,x1,label}]}  (e.g. stage boundaries)
  const bands = {
    id: "bands",
    beforeDatasetsDraw(chart, _a, opts) {
      const list = (opts && opts.items) || [];
      if (!list.length || !chart.scales.x) return;
      const c = chart.ctx, { top, bottom } = chart.chartArea;
      list.forEach((b, i) => {
        const x0 = chart.scales.x.getPixelForValue(b.x0), x1 = chart.scales.x.getPixelForValue(b.x1);
        c.save(); c.fillStyle = i % 2 ? "rgba(255,255,255,.025)" : "rgba(255,255,255,0)"; c.fillRect(x0, top, x1 - x0, bottom - top);
        c.strokeStyle = "rgba(255,255,255,.12)"; c.beginPath(); c.moveTo(x0, top); c.lineTo(x0, bottom); c.stroke();
        if (b.label) { c.fillStyle = css("--text-muted"); c.font = "11px Geist Mono, monospace"; c.fillText(b.label, x0 + 6, top + 12); }
        c.restore();
      });
    },
  };

  function setupChartDefaults() {
    if (!window.Chart) return;
    const C = window.Chart;
    C.register(crosshair, thresholds, bands);
    C.defaults.color = css("--text-secondary");
    C.defaults.font.family = "Geist, ui-sans-serif, system-ui";
    C.defaults.font.size = 11;
    C.defaults.borderColor = "rgba(255,255,255,.06)";
    C.defaults.animation = { duration: 250 };
    C.defaults.maintainAspectRatio = false;
    C.defaults.interaction = { mode: "index", intersect: false };
    C.defaults.plugins.legend.display = false;          // tabs render HTML legends (App.legend)
    C.defaults.plugins.tooltip.enabled = false;
    C.defaults.plugins.tooltip.external = externalTooltip;
    C.defaults.elements.line.borderWidth = 2;
    C.defaults.elements.line.tension = 0.25;
    C.defaults.elements.point.radius = 0;
    C.defaults.elements.point.hoverRadius = 4;
    C.defaults.elements.point.hitRadius = 8;
    C.defaults.elements.bar.borderRadius = 4;
    C.defaults.scale.grid.color = "rgba(255,255,255,.05)";
    C.defaults.scale.grid.drawTicks = false;
    C.defaults.scale.border = { display: false };
    C.defaults.scale.ticks.padding = 6;
    C.defaults.scale.ticks.color = css("--text-muted");
  }

  /** Create or update a chart on a canvas. Re-uses the instance so polling doesn't flicker. */
  function chart(canvas, config) {
    if (!window.Chart) { canvas.replaceWith(App.el(`<div class="empty">Chart library failed to load (offline?)</div>`)); return null; }
    const existing = window.Chart.getChart(canvas);
    if (existing && existing.config.type === config.type) {
      existing.data = config.data;
      existing.options = config.options || {};
      existing.update("none");
      return existing;
    }
    if (existing) existing.destroy();
    return new window.Chart(canvas, config);
  }

  /** HTML legend: items = [{label, color, dash, key, off}]; onToggle(key, off) */
  function legend(el, items, onToggle) {
    el.classList.add("legend");
    el.innerHTML = items.map((it) =>
      `<span class="item ${it.off ? "off" : ""}" data-k="${fmt.esc(it.key ?? it.label)}" style="color:${it.color}">
        <span class="sw ${it.dash ? "dash" : ""}" style="background:${it.color}"></span><span class="secondary">${fmt.esc(it.label)}</span></span>`).join("");
    if (onToggle) el.querySelectorAll(".item").forEach((n) => n.addEventListener("click", () => {
      n.classList.toggle("off"); onToggle(n.dataset.k, n.classList.contains("off"));
    }));
  }

  function el(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; }

  // ------------------------------------------------------------------ document viewer
  async function openDoc(path, title) {
    const url = `/files/${path.split("/").map(encodeURIComponent).join("/")}`;
    if (path.toLowerCase().endsWith(".pdf")) { window.open(url, "_blank", "noopener"); return; }
    const m = document.getElementById("modal");
    document.getElementById("modal-title").textContent = title || path;
    document.getElementById("modal-raw").href = url;
    const body = document.getElementById("modal-body");
    body.innerHTML = `<div class="muted">Loading…</div>`;
    m.hidden = false;
    try {
      const r = await fetch(url, { cache: "no-store" });
      const text = await r.text();
      if (path.endsWith(".md") && window.marked) body.innerHTML = window.marked.parse(text);
      else body.innerHTML = `<pre class="raw">${fmt.esc(text)}</pre>`;
      body.scrollTop = 0;
    } catch (e) { body.innerHTML = `<div class="empty">Could not load ${fmt.esc(path)}</div>`; }
  }
  function closeDoc() { document.getElementById("modal").hidden = true; }

  // ------------------------------------------------------------------ status bar
  function renderStatus(s) {
    const runs = s.runs || [];
    const done = runs.filter((r) => r.status === "done").length;
    const failed = runs.filter((r) => r.status === "failed").length;
    const cur = runs.filter((r) => r.status === "running").sort((a, b) => (b.updated || 0) - (a.updated || 0))[0];
    const sh = s.shared;
    const last = cur && cur.last;
    const stage = last ? stageMeta[last.stage] : null;
    const budget = (s.train_config || {}).cell_budget_steps;
    // ETA: current cell remaining + remaining full cells at the current rate (shared stages ignored once done)
    let eta = null;
    if (cur && last && last.chunk_fps && budget) {
      const pending = runs.filter((r) => r.status === "pending" || r.status === "failed").length;
      const curRemain = stage && !stage.shared ? Math.max(budget - cur.cell_steps, 0) : budget;
      eta = (curRemain + pending * budget) / last.chunk_fps;
    }
    const k = (label, value, sub, extra = "") => `<div class="kpi ${extra}"><div class="label">${label}</div><div class="value">${value}</div><div class="sub">${sub}</div></div>`;
    document.getElementById("statusbar").innerHTML = [
      k("Cells", `${done}<span class="muted" style="font-size:15px"> / ${runs.length}</span>`,
        `${failed ? `<span style="color:var(--critical)">${failed} failed</span> · ` : ""}${runs.filter((r) => r.status === "pending").length} queued`),
      k("Now training", cur ? fmt.esc(cellLabel(cur)) : "idle",
        cur && stage ? `Stage ${stage.n} · ${stage.label}${stage.shared ? " (shared)" : ""} · ${fmt.steps(last.stage_steps)} steps` : (cur ? "starting…" : "—")),
      k("Throughput", last ? `${fmt.int(last.chunk_fps)}<span class="muted" style="font-size:13px"> steps/s</span>` : "—",
        last ? `${fmt.dur(last.wall_s)} wall · ${fmt.int(last.episodes_total)} episodes` : "—"),
      k("Worst-case ETA", eta ? fmt.dur(eta) : "—", budget ? `budget ${fmt.steps(budget)} steps / cell` : "budget not set"),
      sharedStages(s).length
        ? k("Shared stages 1–2", sh ? (sh.done ? "trained" : "training") : "not started",
            sh ? `${sh.n_lines} evals · ${fmt.esc((sh.dir || "").split("/").pop())}` : "—")
        : k("Curriculum", "two-phase", "navigation → touchdown · fresh policy per cell"),
      k("API spend", `${fmt.usd(s.cost && s.cost.usd)}<span class="muted" style="font-size:13px"> / ${fmt.usd(s.cost && s.cost.cap_usd)}</span>`,
        "training itself is local · $0"),
    ].join("");
  }

  // ------------------------------------------------------------------ attempt picker (live vs archived attempts)
  let attemptDrawn = false;
  function renderAttempt(s) {
    if (attemptDrawn || (s.attempts || []).length < 2) return;   // live only (server without --archives): no picker
    attemptDrawn = true;
    const live = document.getElementById("live");
    const sel = el(`<select class="attempt mono" aria-label="Attempt" title="Show the live runs or an archived attempt">${s.attempts.map((a) =>
      `<option value="${fmt.esc(a.id)}" ${a.id === ATTEMPT ? "selected" : ""}>${fmt.esc(a.live ? "● live" : "archive · " + a.label)}</option>`).join("")}</select>`);
    sel.addEventListener("change", () => {
      const u = new URL(location.href);
      if (sel.value) u.searchParams.set("attempt", sel.value); else u.searchParams.delete("attempt");
      location.href = u.toString();
    });
    live.parentNode.insertBefore(sel, live);
    if (ATTEMPT) {
      const a = s.attempts.find((x) => x.id === ATTEMPT) || {};
      const banner = el(`<div class="archive-banner"><span>Viewing archived attempt <b class="mono">${fmt.esc(ATTEMPT)}</b> — not the live runs.</span>
        ${a.diagnosis ? `<a href="#" data-doc="${fmt.esc(a.diagnosis)}">read the diagnosis</a>` : ""}<a href="${location.pathname}${location.hash}">back to live</a></div>`);
      const d = banner.querySelector("[data-doc]");
      if (d) d.addEventListener("click", (e) => { e.preventDefault(); openDoc(d.dataset.doc, "Diagnosis"); });
      document.querySelector(".topbar").after(banner);
    }
  }

  // ------------------------------------------------------------------ tabs & polling
  function register(tab) { tabs.push(tab); }

  function show(id) {
    const tab = tabs.find((t) => t.id === id) || tabs[0];
    active = tab.id;
    document.querySelectorAll(".tab").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.id === tab.id)));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${tab.id}`));
    const view = document.getElementById(`view-${tab.id}`);
    if (!mounted.has(tab.id)) { mounted.add(tab.id); try { tab.mount(view); } catch (e) { console.error(e); view.innerHTML = `<div class="empty">Tab failed: ${fmt.esc(e.message)}</div>`; } }
    if (App.state) safeUpdate(tab);
    if (location.hash !== `#${tab.id}`) history.replaceState(null, "", `#${tab.id}`);
  }
  function safeUpdate(tab) { try { tab.update && tab.update(App.state); } catch (e) { console.error(`${tab.id}.update`, e); } }

  async function poll() {
    const live = document.getElementById("live"), txt = document.getElementById("live-text");
    try {
      const s = await api("/api/state");
      applyCurriculum(s);
      App.state = s;
      document.getElementById("ep-title").textContent = s.title || s.episode;
      document.getElementById("ep-id").textContent = `episode ${s.episode}`;
      renderStatus(s);
      renderAttempt(s);
      live.className = "live mono ok"; txt.textContent = `live · ${new Date().toLocaleTimeString()}`;
      const tab = tabs.find((t) => t.id === active);
      if (tab && mounted.has(tab.id)) safeUpdate(tab);
    } catch (e) {
      live.className = "live mono err"; txt.textContent = "server offline";
    }
  }

  function start() {
    setupChartDefaults();
    tabs.sort((a, b) => (a.order || 0) - (b.order || 0));
    const nav = document.getElementById("tabs"), views = document.getElementById("views");
    tabs.forEach((t) => {
      const b = el(`<button class="tab" role="tab" data-id="${t.id}">${fmt.esc(t.label)}</button>`);
      b.addEventListener("click", () => show(t.id));
      nav.appendChild(b);
      views.appendChild(el(`<section class="view" id="view-${t.id}" role="tabpanel"></section>`));
    });
    document.getElementById("modal-close").addEventListener("click", closeDoc);
    document.getElementById("modal").addEventListener("click", (e) => { if (e.target.id === "modal") closeDoc(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDoc(); });
    window.addEventListener("hashchange", () => show(location.hash.slice(1)));
    poll().then(() => show(location.hash.slice(1) || tabs[0].id));
    setInterval(poll, POLL_MS);
  }

  window.App = { sharedStages, activeStages, register, start, api, colors, fmt, chart, legend, el, openDoc, stageMeta, cellLabel, VARIANT_NAME, state: null, attempt: ATTEMPT };
})();
