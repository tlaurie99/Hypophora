/* Training tab — run matrix, shared stages 1–2, per-cell stages 3–4 overlays, policy health.
 * Reads only /api/state, /api/metrics?src=…, /api/diag?src=…, /api/reward_spec. Contract: see core.js header. */
(function () {
  const { fmt, colors } = App;
  const OUTCOMES = ["success", "overrun", "hard_landing", "ditched_instead", "crash"];
  const OUTCOME_LABEL = { success: "success", overrun: "overrun", hard_landing: "hard landing", ditched_instead: "ditched instead", crash: "crash" };
  const outcomeColor = (o) => ({ success: colors.css("--good"), overrun: colors.css("--warning"), hard_landing: colors.css("--serious"),
    ditched_instead: colors.css("--series-7"), crash: colors.css("--critical") }[o]);
  const METRIC_LABEL = {
    loc_free_rate: "No loss of control", frac_time_aoa_below_prot: "Time below α-prot", frac_time_bank_le_45: "Time |bank| ≤ 45°",
    max_nz_g: "Load factor p95 (g)", frac_glide_time_in_band: "Glide time in 190–220 kt", mean_energy_sink_fpm_t60_150: "Energy sink t60–150 (fpm)",
    target_area_contact_rate: "Arrival rate", success_rate: "Success rate",
  };
  const isRate = (m) => /rate|frac_/.test(m);

  let root, spec = null, focus = null;
  const cache = {};               // src -> {n, lines}
  let lastState = null;

  // ------------------------------------------------------------------ data
  async function fetchSource(src, n) {
    const c = cache[src];
    if (c && c.n === n) return c.lines;
    if (c && c.inflight) return c.lines;
    cache[src] = { ...(c || { lines: [] }), inflight: true };
    try {
      const r = await App.api(`/api/metrics?src=${encodeURIComponent(src)}`);
      cache[src] = { n, lines: r.lines || [] };
    } catch (e) { cache[src] = { n: -1, lines: (c && c.lines) || [] }; }
    return cache[src].lines;
  }
  const linesOf = (src) => (cache[src] && cache[src].lines) || [];
  const byStage = (lines, st) => lines.filter((l) => l.stage === st);
  // Per-cell stages of the active curriculum (set in render; v3: ["waypoints"]). The two per-cell cards are laid out
  // for navigation -> touchdown; with a single cell stage both cards read that stage (route/arrival + landing).
  let CELL = ["navigation", "touchdown"];
  const cardStage = (card) => (CELL.includes(card) ? card : (CELL.length === 1 ? CELL[0] : card));
  const isCellStage = (st) => CELL.includes(st) || st === "navigation" || st === "touchdown";
  const ruleValue = (line, rule) => {
    const c = (line.criteria || []).find((x) => x.metric === rule.metric);
    if (c && c.value != null) return c.value;
    const w = line.window || {};
    return rule.metric === "max_nz_g" ? w.max_nz_g_p95 : w[rule.metric];
  };
  const pass = (v, op, t) => v != null && ({ ">=": v >= t, "<=": v <= t, ">": v > t, "<": v < t }[op]);

  const REAL_FLIGHT_S = 211.6, SHORT_S = 60;
  /** median eval-flight length (s since strike) and the end reasons, from line.eval.per_seed */
  function evalLen(line) {
    const ps = ((line && line.eval) || {}).per_seed || [];
    const L = ps.map((p) => p.length_s).filter((v) => v != null).sort((a, b) => a - b);
    if (!L.length) return null;
    const med = L.length % 2 ? L[(L.length - 1) / 2] : (L[L.length / 2 - 1] + L[L.length / 2]) / 2;
    const reasons = {};
    ps.forEach((p) => { if (p.reason) reasons[p.reason] = (reasons[p.reason] || 0) + 1; });
    return { med, reasons, short: med < SHORT_S };
  }
  const reasonTxt = (r) => Object.entries(r).map(([k, n]) => `${k.replace(/_/g, " ")}${n > 1 ? ` ×${n}` : ""}`).join(", ");
  function alertShort(elId, info, extra) {
    const a = root.querySelector(`#${elId}`); if (!a) return;
    if (!info || !info.short) { a.hidden = true; return; }
    a.hidden = false;
    a.innerHTML = `<span><b>Short episodes</b> — median eval flight ${fmt.num(info.med, 0)} s vs ${REAL_FLIGHT_S} s real flight${info.reasons ? ` · ends: ${fmt.esc(reasonTxt(info.reasons))}` : ""}. ${extra || "Criteria may be passing on a degenerate policy (e.g. diving into the surface)."}</span>`;
  }

  /** evals since the series last improved by > max(1%, 0.01 abs) */
  function evalsSinceBest(ys) {
    let best = -Infinity, since = 0;
    ys.forEach((y) => { if (y == null) return; if (y > best + Math.max(Math.abs(best) * 0.01, 0.01)) { best = y; since = 0; } else since++; });
    return since;
  }

  // ------------------------------------------------------------------ chart helpers
  function lineChart(canvas, datasets, o = {}) {
    const empty = !datasets.some((d) => d.data.length);
    const box = canvas.parentElement;
    box.classList.toggle("is-empty", empty);
    let note = box.querySelector(".chart-empty");
    if (empty) {
      if (!note) { note = App.el(`<div class="chart-empty"></div>`); box.appendChild(note); }
      note.textContent = o.emptyText || "No data yet";
    } else if (note) note.remove();
    const yFmt = o.yFmt || ((v) => (o.rate ? fmt.pct(v) : Math.abs(v) >= 1000 ? fmt.steps(v) : fmt.num(v, Math.abs(v) >= 10 ? 0 : 2)));
    datasets.forEach((d) => { d.tooltipFormat = d.tooltipFormat || ((v) => (o.rate ? fmt.pct(v, 1) : fmt.num(v, Math.abs(v) >= 100 ? 0 : 3))); });
    return App.chart(canvas, {
      type: "line",
      data: { datasets },
      options: {
        parsing: false, normalized: true, spanGaps: true,
        scales: {
          x: { type: "linear", min: o.xMin, ticks: { callback: (v) => fmt.steps(v), maxTicksLimit: 6 } },
          y: { min: o.yMin, max: o.yMax, suggestedMin: o.sMin, suggestedMax: o.sMax, ticks: { callback: yFmt, maxTicksLimit: 5 } },
        },
        plugins: {
          thresholds: { lines: o.thresholds || [] },
          bands: { items: o.bands || [] },
          tooltip: { callbacks: { title: (items) => items.length ? `${o.xLabel || "steps"} ${fmt.steps(items[0].parsed.x)}` : "" } },
        },
      },
    });
  }
  const pts = (lines, f, x = "stage_steps") => lines.map((l) => ({ x: l[x], y: f(l) })).filter((p) => p.y != null && isFinite(p.y));
  function single(label, data, color) {
    return { label, data, borderColor: color || colors.css("--accent"), backgroundColor: colors.alpha(color || colors.css("--accent"), 0.08), fill: false };
  }
  function cellDs(run, data, dim) {
    const c = App.colors.cell(run);
    return { label: App.cellLabel(run), data, borderColor: dim ? colors.alpha(c.color, 0.3) : c.color, borderDash: c.dash, borderWidth: dim ? 1.5 : 2 };
  }
  function stageBands(lines) {
    const out = [];
    lines.forEach((l) => {
      const last = out[out.length - 1];
      if (!last || last.stage !== l.stage) out.push({ stage: l.stage, x0: l.timesteps - (l.stage_steps || 0), x1: l.timesteps });
      else last.x1 = l.timesteps;
    });
    return out.map((b) => ({ x0: b.x0, x1: b.x1, label: `S${App.stageMeta[b.stage]?.n ?? "?"}` }));
  }

  // ------------------------------------------------------------------ layout
  const STYLE = `
  #view-training .lede{color:var(--text-secondary);margin:4px 0 0;max-width:820px}
  #view-training .grid > *, #view-training .mini > *{min-width:0}
  #view-training .chart-box canvas{max-width:100%}
  #view-training .section-head{flex-wrap:wrap}
  #view-training .matrix td{vertical-align:middle;white-space:nowrap}
  #view-training .matrix tr.row{cursor:pointer}
  #view-training .matrix tr.row.focus td{background:rgba(57,135,229,.07)}
  #view-training .matrix tr.row.focus td:first-child{box-shadow:inset 2px 0 0 var(--accent)}
  #view-training .cellname{display:flex;align-items:center;gap:10px}
  #view-training .cellname .sw{width:18px;height:3px;border-radius:2px;flex:none}
  #view-training .cellname .sw.dash{background:repeating-linear-gradient(90deg,var(--c) 0 5px,transparent 5px 8px)!important}
  #view-training .rid{font-size:11px;color:var(--text-muted)}
  #view-training .pips{display:inline-flex;gap:4px}
  #view-training .pip{width:22px;height:6px;border-radius:3px;background:var(--surface-3);position:relative}
  #view-training .pip.done{background:var(--accent)}
  #view-training .pip.active{background:linear-gradient(90deg,var(--accent) 50%,var(--surface-3) 50%);box-shadow:0 0 8px rgba(57,135,229,.5)}
  #view-training .pip.forced{background:var(--warning)}
  #view-training .budget{display:flex;align-items:center;gap:8px;min-width:150px}
  #view-training .budget .bar{flex:1;min-width:70px}
  #view-training .opills{display:inline-flex;gap:4px;flex-wrap:wrap}
  #view-training .opill{font-family:var(--mono);font-size:11px;padding:0 6px;border-radius:5px;background:var(--surface-2);border:1px solid var(--border-strong);color:var(--text-secondary)}
  #view-training .opill i{display:inline-block;width:6px;height:6px;border-radius:50%;margin-right:5px;vertical-align:1px}
  #view-training .ev{display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--text-secondary);max-width:260px;overflow:hidden;text-overflow:ellipsis}
  #view-training .ev b{font-weight:500}
  #view-training .ev .n{font-family:var(--mono);font-size:11px;padding:0 5px;border-radius:4px}
  #view-training .ev .n.a{background:rgba(236,131,90,.14);color:var(--serious)}
  #view-training .ev .n.m{background:rgba(12,163,12,.14);color:var(--good)}
  #view-training .err{color:var(--critical);font-size:12px;font-family:var(--mono)}
  #view-training .status.stalled::before{background:var(--warning)}
  #view-training .status.starting::before{background:var(--accent)}
  #view-training .stage-card .card-head{align-items:flex-start}
  #view-training .stage-n{font-family:var(--mono);font-size:11px;color:var(--text-muted);letter-spacing:.04em;text-transform:uppercase}
  #view-training .verdict{display:flex;align-items:center;gap:8px;font-size:13px;padding:8px 10px;border-radius:8px;background:var(--surface-2);border:1px solid var(--border);margin-bottom:12px}
  #view-training .verdict::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--text-muted);flex:none}
  #view-training .verdict.good::before{background:var(--good);box-shadow:0 0 8px var(--good)}
  #view-training .verdict.warn::before{background:var(--warning)}
  #view-training .verdict.bad::before{background:var(--critical)}
  #view-training .verdict.run::before{background:var(--accent);box-shadow:0 0 8px var(--accent)}
  #view-training .verdict .why{color:var(--text-secondary)}
  #view-training .mini{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:10px}
  #view-training .mini .m{background:var(--surface-2);border:1px solid var(--border);border-radius:10px;padding:10px 10px 6px}
  #view-training .mini .mh{display:flex;justify-content:space-between;align-items:baseline;gap:6px;font-size:12px;margin-bottom:4px}
  #view-training .mini .mh .v{font-family:var(--mono);font-size:12px}
  #view-training .mini .chart-box{height:110px}
  #view-training .ok{color:var(--good)} #view-training .no{color:var(--serious)}
  #view-training .chart-box{position:relative}
  #view-training .chart-empty{position:absolute;inset:0;display:grid;place-items:center;color:var(--text-muted);font-size:12px;border:1px dashed var(--border-strong);border-radius:8px;text-align:center;padding:8px;pointer-events:none}
  #view-training .chart-box.is-empty canvas{opacity:.0}
  #view-training .ch-title{font-size:12px;color:var(--text-secondary);margin:2px 0 6px;display:flex;justify-content:space-between;gap:8px}
  #view-training .ch-title .v{font-family:var(--mono);color:var(--text-primary)}
  #view-training .grid.g3{grid-template-columns:repeat(3,minmax(0,1fr))}
  #view-training .grid.g4{grid-template-columns:repeat(4,minmax(0,1fr))} #view-training .grid.g4.five{grid-template-columns:repeat(5,minmax(0,1fr))}
  @media (max-width:1100px){#view-training .grid.g3,#view-training .grid.g4{grid-template-columns:repeat(2,minmax(0,1fr))}}
  @media (max-width:720px){#view-training .grid.g3,#view-training .grid.g4,#view-training .mini{grid-template-columns:1fr}}
  #view-training .alert{display:flex;gap:8px;align-items:flex-start;font-size:13px;padding:9px 12px;border-radius:8px;margin-bottom:12px;
    background:rgba(208,59,59,.10);border:1px solid rgba(208,59,59,.45);color:#f1b4b4}
  #view-training .alert::before{content:"!";flex:none;width:16px;height:16px;border-radius:50%;background:var(--critical);color:#000;font-weight:700;font-size:11px;display:grid;place-items:center;margin-top:1px}
  #view-training .alert b{color:#ffd6d6;font-weight:600}
  #view-training .alert[hidden]{display:none}
  #view-training .flen{font-family:var(--mono);font-size:12px}
  #view-training .flen.short{color:var(--critical);font-weight:600}
  #view-training .badge-short{font-family:var(--mono);font-size:10px;padding:0 5px;border-radius:4px;background:rgba(208,59,59,.16);color:var(--critical);margin-left:6px;border:1px solid rgba(208,59,59,.4)}
  #view-training .hist{font-size:12px;color:var(--text-secondary);margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
  #view-training .check{list-style:none;margin:10px 0 0;padding:0;font-size:12px}
  #view-training .check li{display:flex;justify-content:space-between;gap:10px;padding:5px 0;border-bottom:1px solid var(--border)}
  #view-training .check li:last-child{border-bottom:0}
  #view-training .check .mk{font-family:var(--mono);width:14px;display:inline-block}
  #view-training .focus-ctl{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  #view-training .seg{flex-wrap:wrap}
  #view-training .dgs{display:inline-flex;align-items:center;gap:6px;font-family:var(--mono);font-size:12px;white-space:nowrap}
  #view-training .dgs::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--text-muted);flex:none}
  #view-training .dgs.good::before{background:var(--good)} #view-training .dgs.warn::before{background:var(--warning)} #view-training .dgs.bad::before{background:var(--critical)}
  #view-training .dgs .lb{font-family:var(--sans,inherit);font-size:11px;color:var(--text-secondary)}
  #view-training .dg-fix{font-size:12px;color:var(--text-secondary);margin-top:8px;line-height:1.45}
  #view-training .dg-fix b{color:var(--text-primary);font-weight:500}
  #view-training .dg-verdict{margin:0 0 8px}
  #view-training .src-tag{font-size:11px;color:var(--text-muted)}
  `;

  function chartBox(id, cls = "") { return `<div class="chart-box ${cls}"><canvas id="${id}"></canvas></div>`; }
  function chartCard(id, title, cls = "short") {
    return `<div><div class="ch-title"><span>${title}</span><span class="v" id="${id}-v"></span></div>${chartBox(id, cls)}</div>`;
  }

  function mount(el) {
    root = el;
    el.innerHTML = `
      <style>${STYLE}</style>
      <div class="section-head"><div><h2>Training</h2>
        <p class="lede">Curriculum progress for all six cells. Stages 1–2 are trained once (Hudson · no delay) and shared; stages 3–4 fine-tune that checkpoint in every cell. Click a cell to focus it below.</p></div></div>
      <div class="card"><div class="table-wrap"><table class="t matrix">
        <thead><tr><th>Cell</th><th>Status</th><th>Stages</th><th>Cell steps / budget</th><th class="num">Success</th><th class="num">Eval score</th><th>Last eval</th><th class="num">Eval flight</th><th class="num">ETA</th><th>Updated</th><th>Watchdog</th></tr></thead>
        <tbody id="tr-matrix"></tbody></table></div></div>

      <div class="section-head" id="tr-shared-head"><div><h3>Shared curriculum · stages 1–2</h3>
        <p class="lede">One policy, Hudson · no delay, randomised starts. A stage advances when every criterion holds over the last 100 training episodes and the 5 exact-NTSB eval flights confirm.</p></div></div>
      <div class="grid cols-2" id="tr-shared"></div>

      <div class="section-head"><div><h3 id="tr-cell-head">Per-cell fine-tuning · stages 3–4</h3>
        <p class="lede">All cells overlaid on stage-relative steps. Hue = target (Hudson, LaGuardia, Teterboro); dashed = 35 s human-like delay.</p></div>
        <div id="tr-cell-legend"></div></div>
      <div class="card stage-card" style="margin-bottom:12px"><div class="card-head"><div><div class="stage-n"><span id="tr-n-navigation">Stage 3 · per cell</span><span class="cap" data-cap="navigation"></span></div><div class="card-title">Navigation — turn for the runway / river</div></div></div>
        <div class="alert" id="tr-a-navigation" hidden></div>
        <div class="verdict" id="tr-v-navigation"><span>Not started</span></div>
        <div class="grid g4">${chartCard("tr-nav-arr", "Arrival rate (target-area contact)")}${chartCard("tr-nav-loc", "No loss of control")}${chartCard("tr-nav-rew", "Episode reward (window mean)")}${chartCard("tr-nav-len", "Eval flight length (s)")}</div></div>
      <div class="card stage-card" style="margin-bottom:12px"><div class="card-head"><div><div class="stage-n"><span id="tr-n-touchdown">Stage 4 · per cell · final</span><span class="cap" data-cap="touchdown"></span></div><div class="card-title">Touchdown — flare: land it or ditch it</div></div></div>
        <div class="alert" id="tr-a-touchdown" hidden></div>
        <div class="verdict" id="tr-v-touchdown"><span>Not started</span></div>
        <div class="grid g4 five">${chartCard("tr-td-suc", "Success rate (train window)")}${chartCard("tr-td-score", "Mean score (train window)")}${chartCard("tr-td-eval", "Eval score (exact NTSB start)")}${chartCard("tr-td-sink", "Touchdown sink rate (fpm)")}${chartCard("tr-td-len", "Eval flight length (s)")}</div></div>
      <div class="card"><div class="card-head"><div><div class="card-title">Outcome mix · latest training window</div><div class="card-sub">Last 100 training episodes of each cell's current stage (navigation or touchdown)</div></div><div id="tr-out-legend"></div></div>
        <div class="chart-box" id="tr-out-box" style="height:200px"><canvas id="tr-out"></canvas></div></div>

      <div class="section-head"><div><h3>Policy health</h3><p class="lede">Normalised entropy (Watchdog floor 0.05 ≈ action σ 0.02), action noise, and throughput for the focused source. Shaded bands mark curriculum stages.</p></div>
        <div class="focus-ctl"><div class="seg" id="tr-focus"></div></div></div>
      <div class="grid g3">
        <div class="card">${chartCard("tr-ph-ent", "Normalised entropy", "")}</div>
        <div class="card">${chartCard("tr-ph-std", "Action σ (mean over 3 axes)", "")}</div>
        <div class="card">${chartCard("tr-ph-fps", "Throughput (steps/s)", "")}</div>
      </div>

      <div class="section-head"><div><h3>PPO update diagnostics · checklist</h3>
        <p class="lede" id="tr-dg-lede">What the gradient updates looked like, to pinpoint why a policy collapses. Click a row to focus a cell.</p></div></div>
      <div class="card" style="margin-bottom:12px"><div class="table-wrap"><table class="t matrix dg">
        <thead><tr><th>Cell</th><th>Source</th><th>1 · approx_kl spikes</th><th>2 · Explained variance</th><th>3 · Entropy jumps</th><th>4 · Clip fraction</th><th>5 · Feature rank</th><th>6 · Dead units</th><th>Collapse order</th></tr></thead>
        <tbody id="tr-dg-table"></tbody></table></div></div>
      <div class="grid g4" id="tr-dg-charts"></div>`;
    root.querySelector("#tr-dg-charts").innerHTML = DIAG_CHECKS.map((c) => `<div class="card">
        <div class="verdict dg-verdict" id="tr-dg-v-${c.id}"><span>No data</span></div>
        ${chartCard(`tr-dg-${c.id}`, `${c.n} · ${c.chartTitle}`, "")}
        <div class="dg-fix">${c.cause} → <b>${c.fix}</b></div></div>`).join("") +
      `<div class="card">${chartCard("tr-dg-succ", "Success / arrival rate (train window)", "")}<div class="dg-fix">For lining up a collapse with the checks.</div></div>
       <div class="card"><div class="ch-title"><span>Collapse mechanism</span></div><div class="verdict dg-verdict" id="tr-dg-mech"><span>No data</span></div>
         <div class="dg-fix" id="tr-dg-mech-why"></div>
         <div class="dg-fix">Representation collapse: actor feature rank falls <b>and</b> approx_kl spikes <b>before</b> the returns fall.</div></div>`;
    root.querySelector("#tr-dg-table").addEventListener("click", (e) => {
      const tr = e.target.closest("tr.row"); if (!tr) return;
      focus = tr.dataset.src; render();
    });
    root.querySelector("#tr-matrix").addEventListener("click", (e) => {
      const tr = e.target.closest("tr.row"); if (!tr) return;
      focus = tr.dataset.src; render();
    });
    App.api("/api/reward_spec").then((s) => { spec = s; buildShared(); render(); }).catch(() => {});
  }

  function stageSpec(name) { return spec && spec.stages.find((s) => s.name === name); }

  let builtTwo = null;
  function buildShared() {
    const host = root.querySelector("#tr-shared");
    const two = !!(lastState && !App.sharedStages(lastState).length);   // two-phase: no shared stages to show
    builtTwo = two;
    root.querySelector("#tr-shared-head").style.display = host.style.display = two ? "none" : "";   // .section-head sets display, so [hidden] alone is overridden
    const ph = root.querySelector("#tr-cell-head");
    if (ph) ph.textContent = two ? "Per-cell training · navigation → touchdown" : "Per-cell fine-tuning · stages 3–4";
    const nN = root.querySelector("#tr-n-navigation"), nT = root.querySelector("#tr-n-touchdown");
    if (nN) nN.textContent = `Stage ${App.stageMeta.navigation.n || "?"} · per cell`;
    if (nT) nT.textContent = `Stage ${App.stageMeta.touchdown.n || "?"} · per cell · final`;
    const lede = root.querySelector(".section-head .lede");
    if (two && lede) lede.textContent = "Curriculum progress for all six cells. Two-phase curriculum: each cell trains navigation then touchdown from a fresh policy (nothing shared). Click a cell to focus it below.";
    if (two) { host.innerHTML = ""; return; }
    host.innerHTML = ["control", "energy"].map((st) => {
      const m = App.stageMeta[st], rules = (stageSpec(st) || {}).advance_rules || [];
      return `<div class="card stage-card"><div class="card-head"><div><div class="stage-n">Stage ${m.n} · shared<span class="cap" data-cap="${st}"></span></div>
          <div class="card-title">${m.label} — ${fmt.esc((stageSpec(st) || {}).chapter || m.chapter)}</div></div></div>
        <div class="alert" id="tr-a-${st}" hidden></div>
        <div class="verdict" id="tr-v-${st}"><span>Not started</span></div>
        <div class="grid cols-2">${chartCard(`tr-${st}-rew`, "Episode reward (window mean)", "")}${chartCard(`tr-${st}-len`, "Eval flight length, median of 5 (s)", "")}</div>
        <div class="mini">${rules.map((r, i) => `<div class="m"><div class="mh"><span>${fmt.esc(METRIC_LABEL[r.metric] || r.metric)}</span><span class="v" id="tr-${st}-c${i}-v">—</span></div>${chartBox(`tr-${st}-c${i}`)}</div>`).join("")}</div>
        <ul class="check" id="tr-${st}-check"></ul>
        <div class="hist" id="tr-${st}-hist"></div></div>`;
    }).join("");
  }

  // ------------------------------------------------------------------ render pieces
  function stageHistory(state, src) {
    if (src === "_shared") return (state.shared && state.shared.stage_history) || [];
    const r = state.runs.find((x) => x.run_id === src);
    return (r && r.stage_history) || [];
  }

  function pipsFor(run, state) {
    const sh = state.shared, shHist = (sh && sh.stage_history) || [];
    const shared = App.sharedStages(state);
    return [...shared, ...CELL].map((st) => {
      let cls = "", tip = `Stage ${App.stageMeta[st].n} ${App.stageMeta[st].label}`;
      if (App.stageMeta[st].shared) {
        const h = shHist.find((x) => x.stage === st);
        if (h || (sh && sh.done)) { cls = h && !h.criteria_met ? "forced" : "done"; tip += h ? ` · ${h.reason}` : " · done"; }
        else if (sh && sh.last && sh.last.stage === st) { cls = "active"; tip += " · training (shared)"; }
        else if (sh && sh.last && st === "control" && sh.last.stage === "energy") cls = "done";
      } else {
        const h = (run.stage_history || []).find((x) => x.stage === st && !x.shared);
        const seen = (run.stages_seen || []).includes(st);
        if (h) { cls = h.criteria_met === false && h.reason !== "criteria_met" ? "forced" : "done"; tip += ` · ${h.reason}`; }
        else if (seen && run.last && run.last.stage === st && run.status === "running") { cls = "active"; tip += " · training"; }
        else if (seen && run.status === "done") cls = "done";
      }
      return `<span class="pip ${cls}" title="${fmt.esc(tip)}"></span>`;
    }).join("");
  }

  function renderMatrix(state) {
    const budget = (state.train_config || {}).cell_budget_steps;
    const rows = state.runs.map((r) => {
      const c = App.colors.cell(r), last = r.last || {};
      const inCell = isCellStage(last.stage);
      const frac = budget ? Math.min(r.cell_steps / budget, 1) : 0;
      const anomalies = (r.events || []).filter((e) => e.type === "anomaly");
      const miles = (r.events || []).filter((e) => e.type === "milestone");
      const latestA = anomalies[anomalies.length - 1];
      const ev = (r.events || []).length
        ? `<span class="ev" title="${fmt.esc((r.events || []).map((e) => `${e.type}: ${e.kind} @${fmt.steps(e.timesteps)} — ${e.msg}`).join("\n"))}">
            ${anomalies.length ? `<span class="n a">${anomalies.length} anomaly</span>` : ""}${miles.length ? `<span class="n m">${miles.length} milestone</span>` : ""}
            ${latestA ? `<b>${fmt.esc(latestA.kind.replace(/_/g, " "))}</b>` : ""}</span>` : `<span class="muted">—</span>`;
      const evo = last.eval_outcomes ? OUTCOMES.filter((o) => last.eval_outcomes[o]).map((o) =>
        `<span class="opill"><i style="background:${outcomeColor(o)}"></i>${last.eval_outcomes[o]} ${OUTCOME_LABEL[o]}</span>`).join("") : "";
      const src = r.n_lines ? r.run_id : null;
      const isFocus = focus === r.run_id;
      return `<tr class="row ${isFocus ? "focus" : ""}" data-src="${src || "_shared"}">
        <td><div class="cellname"><span class="sw ${c.dash.length ? "dash" : ""}" style="--c:${c.color};background:${c.color}"></span>
          <div><div>${fmt.esc(App.cellLabel(r))}</div><div class="rid mono">${fmt.esc(r.run_id)}</div></div></div></td>
        <td><span class="status ${r.status}">${r.status}</span>${r.error ? `<div class="err" title="${fmt.esc(r.error)}">${fmt.esc(r.error.slice(0, 40))}</div>` : ""}</td>
        <td><span class="pips">${pipsFor(r, state)}</span></td>
        <td><div class="budget"><div class="bar"><span style="width:${(frac * 100).toFixed(1)}%"></span></div><span class="mono muted" style="font-size:11px">${fmt.steps(r.cell_steps)} / ${fmt.steps(budget)}</span></div></td>
        <td class="num">${inCell ? fmt.pct(last.success_rate, 0) : "—"}</td>
        <td class="num">${inCell ? fmt.num(last.eval_mean_score, 2) : "—"}</td>
        <td><span class="opills">${evo || '<span class="muted">—</span>'}</span></td>
        <td class="num">${(() => { const L = linesOf(r.run_id), f = evalLen(L[L.length - 1]);
          return f ? `<span class="flen ${f.short ? "short" : ""}" title="${fmt.esc(reasonTxt(f.reasons))}">${fmt.num(f.med, 0)} s</span>${f.short ? '<span class="badge-short">SHORT</span>' : ""}` : '<span class="muted">—</span>'; })()}</td>
        <td class="num">${r.eta_s != null ? fmt.dur(r.eta_s) : "—"}</td>
        <td class="muted" style="font-size:12px">${r.updated ? fmt.ago(r.updated) : "—"}</td>
        <td>${ev}</td></tr>`;
    });
    root.querySelector("#tr-matrix").innerHTML = rows.join("");
  }

  function verdict(elId, cls, text, why) {
    const v = root.querySelector(`#${elId}`); if (!v) return;
    v.className = `verdict ${cls}`;
    v.innerHTML = `<span>${text}${why ? ` <span class="why">· ${why}</span>` : ""}</span>`;
  }

  function renderSharedStage(state, st) {
    const ss = stageSpec(st); if (!ss) return;
    const lines = byStage(linesOf("_shared"), st);
    const rules = ss.advance_rules || [];
    const last = lines[lines.length - 1];
    const hist = ((state.shared && state.shared.stage_history) || []).find((h) => h.stage === st);
    // reward chart
    const rew = pts(lines, (l) => l.ep_reward_mean);
    lineChart(root.querySelector(`#tr-${st}-rew`), [single("Episode reward", rew)], { emptyText: "Waiting for the first eval of this stage" });
    const rv = root.querySelector(`#tr-${st}-rew-v`); if (rv) rv.textContent = last ? fmt.num(last.ep_reward_mean, 3) : "";
    const lenPts = pts(lines, (l) => (evalLen(l) || {}).med);
    const lenDs = single("Eval flight length", lenPts);
    lenDs.tooltipFormat = (v, p) => { const f = evalLen(lines.find((l) => l.stage_steps === p.parsed.x)); return `${fmt.num(v, 0)} s${f ? ` · ${reasonTxt(f.reasons)}` : ""}`; };
    lineChart(root.querySelector(`#tr-${st}-len`), [lenDs], { sMin: 0, sMax: 230, thresholds: [{ y: REAL_FLIGHT_S, label: "real flight 211.6 s", color: "rgba(25,158,112,.8)" }, { y: SHORT_S, label: "short < 60 s", color: "rgba(208,59,59,.8)" }], emptyText: "Waiting for the first eval" });
    const lenNow = evalLen(last);
    const lv = root.querySelector(`#tr-${st}-len-v`); if (lv) { lv.textContent = lenNow ? `${fmt.num(lenNow.med, 0)} s` : ""; lv.style.color = lenNow && lenNow.short ? "var(--critical)" : ""; }
    alertShort(`tr-a-${st}`, lenNow, hist && hist.reason === "criteria_met" ? "This stage advanced with criteria met on a degenerate policy — treat the pass as suspect." : null);
    // criteria small multiples
    const met = [];
    rules.forEach((r, i) => {
      const data = pts(lines, (l) => ruleValue(l, r));
      const cur = last ? ruleValue(last, r) : null;
      const ok = pass(cur, r.op, r.value);
      met.push({ r, cur, ok });
      const rate = isRate(r.metric);
      const allNull = lines.length && !data.length;
      lineChart(root.querySelector(`#tr-${st}-c${i}`), [single(METRIC_LABEL[r.metric] || r.metric, data, ok ? colors.css("--series-1") : colors.css("--series-1"))], {
        rate, yMin: rate ? 0 : undefined, yMax: rate ? 1 : undefined,
        sMin: !rate ? Math.min(r.value * 0.8, ...data.map((p) => p.y)) : undefined, sMax: !rate ? Math.max(r.value * 1.1, ...data.map((p) => p.y)) : undefined,
        thresholds: [{ y: r.value, label: `${r.op} ${rate ? fmt.pct(r.value) : r.value}` }],
        emptyText: allNull ? (r.metric === "mean_energy_sink_fpm_t60_150" ? "n/a — episodes end before t = 150 s" : "n/a") : "No data yet",
      });
      const v = root.querySelector(`#tr-${st}-c${i}-v`);
      if (v) { v.className = `v ${cur == null ? "muted" : ok ? "ok" : "no"}`; v.textContent = cur == null ? "—" : rate ? fmt.pct(cur, 1) : fmt.num(cur, cur >= 100 ? 0 : 2); }
    });
    root.querySelector(`#tr-${st}-check`).innerHTML = met.map(({ r, cur, ok }) =>
      `<li><span><span class="mk ${cur == null ? "muted" : ok ? "ok" : "no"}">${cur == null ? "·" : ok ? "✓" : "✗"}</span>${fmt.esc(METRIC_LABEL[r.metric] || r.metric)}${r.stat === "p95" ? " (p95)" : ""}</span>
        <span class="mono secondary">${cur == null ? "—" : isRate(r.metric) ? fmt.pct(cur, 1) : fmt.num(cur, cur >= 100 ? 0 : 2)} <span class="muted">${r.op} ${isRate(r.metric) ? fmt.pct(r.value) : r.value}</span></span></li>`).join("");
    // verdict
    const n = met.length, k = met.filter((m) => m.ok).length;
    const blockers = met.filter((m) => !m.ok).map((m) => METRIC_LABEL[m.r.metric] || m.r.metric);
    const cfgStage = ((state.train_config || {}).stages || {})[st] || {};
    if (hist) {
      const good = hist.reason === "criteria_met";
      const lenEnd = evalLen(last);
      verdict(`tr-v-${st}`, lenEnd && lenEnd.short ? "bad" : good ? "good" : "warn", lenEnd && lenEnd.short ? `Advanced (${hist.reason.replace(/_/g, " ")}) on ${fmt.num(lenEnd.med, 0)} s eval flights — suspect pass` : good ? "Advanced — criteria met" : `Advanced on ${hist.reason.replace(/_/g, " ")} — criteria ${hist.criteria_met ? "met" : "NOT met"}`,
        `${fmt.steps(hist.steps)} steps · ${fmt.dur(hist.wall_s)}`);
    } else if (lines.length && st === "control" && byStage(linesOf("_shared"), "energy").length) {
      const lenEnd = evalLen(last), k2 = met.filter((m) => m.ok).length;
      verdict(`tr-v-${st}`, lenEnd && lenEnd.short ? "bad" : "good",
        lenEnd && lenEnd.short ? `Advanced to stage 2 on ${fmt.num(lenEnd.med, 0)} s eval flights — suspect pass` : "Advanced to stage 2",
        `${k2}/${met.length} criteria at last eval · ${fmt.steps(last.stage_steps)} steps · end reason recorded when the shared stages finish`);
    } else if (!lines.length) {
      verdict(`tr-v-${st}`, "", "Not started", st === "energy" ? "begins when stage 1 passes" : "");
    } else {
      const since = evalsSinceBest(lines.map((l) => l.ep_reward_mean));
      const eps = (last.window || {}).episodes || 0;
      const cap = cfgStage.max_steps;
      const capTxt = cap ? `${fmt.pct(last.stage_steps / cap)} of ${fmt.steps(cap)} cap` : "";
      if (lenNow && lenNow.short) verdict(`tr-v-${st}`, "bad", `${k}/${n} criteria met — but eval flights last ${fmt.num(lenNow.med, 0)} s`, `${capTxt}`);
      else if (k === n && n) verdict(`tr-v-${st}`, "good", `All ${n} criteria met`, `advances once the window is full (${eps}/100) and eval confirms · ${capTxt}`);
      else if (since >= 10) verdict(`tr-v-${st}`, "warn", `Stalled — no reward gain for ${since} evals`, `${k}/${n} criteria · blocking: ${blockers.join(", ")} · ${capTxt}`);
      else verdict(`tr-v-${st}`, "run", `Training — ${k}/${n} criteria met`, `${blockers.length ? `blocking: ${blockers.join(", ")} · ` : ""}${capTxt}`);
    }
    root.querySelector(`#tr-${st}-hist`).innerHTML = hist
      ? `<span class="pill">end: ${fmt.esc(hist.reason)}</span><span class="pill">${fmt.steps(hist.steps)} steps</span><span class="pill">${fmt.int(hist.fps)} steps/s</span>`
      : last ? `<span class="muted mono">${fmt.steps(last.stage_steps)} stage steps · window ${(last.window || {}).episodes || 0} eps · ${fmt.int(last.episodes_total)} episodes total</span>` : "";
  }

  function cellRuns(state) { return state.runs.filter((r) => linesOf(r.run_id).some((l) => isCellStage(l.stage))); }

  /** Step cap of each stage, so a stage panel's x-axis (stage-relative steps) is not read as the cell budget. */
  function stageCaps(state) {
    const cfg = state.train_config || {}, st = cfg.stages || {}, B = cfg.cell_budget_steps;
    const navFrac = (st.navigation || {}).max_frac_of_cell_budget;
    const navCap = B && navFrac ? B * navFrac : null;
    const caps = {
      control: (st.control || {}).max_steps ? `cap ${fmt.steps(st.control.max_steps)} steps` : "",
      energy: (st.energy || {}).max_steps ? `cap ${fmt.steps(st.energy.max_steps)} steps` : "",
      navigation: navCap ? `cap ${fmt.steps(navCap)} steps (${Math.round(navFrac * 100)}% of the ${fmt.steps(B)} cell budget)` : "",
      touchdown: B ? `up to ${fmt.steps(B - (navCap || 0))} steps (rest of the ${fmt.steps(B)} cell budget${(st.touchdown || {}).stop_success_rate ? `; stops early at ${Math.round(st.touchdown.stop_success_rate * 100)}% success` : ""})` : "",
    };
    if (CELL.length === 1 && B) {      // single per-cell stage: it gets the whole cell budget
      const s1 = st[CELL[0]] || {};
      caps.navigation = caps.touchdown = `up to ${fmt.steps(B)} steps (whole cell budget${s1.stop_success_rate ? `; stops early at ${Math.round(s1.stop_success_rate * 100)}% success` : ""})`;
    }
    root.querySelectorAll(".stage-n .cap[data-cap]").forEach((n) => {
      const t = caps[n.dataset.cap];
      n.textContent = t ? ` · ${t} · x = steps within this stage` : "";
    });
  }

  function renderCellStages(state) {
    stageCaps(state);
    const runs = cellRuns(state);
    const dimOthers = focus && runs.some((r) => r.run_id === focus);
    const ds = (st, f) => runs.map((r) => cellDs(r, pts(byStage(linesOf(r.run_id), cardStage(st)), f), dimOthers && r.run_id !== focus)).filter((d) => d.data.length);
    const wait = "No cell has reached this stage yet";
    lineChart(root.querySelector("#tr-nav-arr"), ds("navigation", (l) => (l.window || {}).target_area_contact_rate), { rate: true, yMin: 0, yMax: 1, thresholds: [{ y: 0.5, label: "advance ≥ 50%" }], emptyText: wait });
    lineChart(root.querySelector("#tr-nav-loc"), ds("navigation", (l) => (l.window || {}).loc_free_rate), { rate: true, yMin: 0, yMax: 1, thresholds: [{ y: 0.95, label: "≥ 95%" }], emptyText: wait });
    lineChart(root.querySelector("#tr-nav-rew"), ds("navigation", (l) => l.ep_reward_mean), { emptyText: wait });
    lineChart(root.querySelector("#tr-td-suc"), ds("touchdown", (l) => l.success_rate), { rate: true, yMin: 0, yMax: 1, thresholds: [{ y: 0.8, label: "stop ≥ 80%" }], emptyText: wait });
    lineChart(root.querySelector("#tr-td-score"), ds("touchdown", (l) => (l.window || {}).mean_score), { yMin: 0, yMax: 1, emptyText: wait });
    lineChart(root.querySelector("#tr-td-eval"), ds("touchdown", (l) => (l.eval || {}).mean_score), { yMin: 0, yMax: 1, emptyText: wait });
    lineChart(root.querySelector("#tr-td-sink"), ds("touchdown", (l) => (l.window || {}).mean_td_sink_rate_fpm), { sMin: 0, thresholds: [{ y: 787.5, label: "Hudson 787.5" }, { y: 600, label: "runway 600" }], emptyText: wait });
    [["navigation", "tr-nav-len"], ["touchdown", "tr-td-len"]].forEach(([st, id]) => {
      lineChart(root.querySelector(`#${id}`), ds(st, (l) => (evalLen(l) || {}).med), { sMin: 0, sMax: 230, thresholds: [{ y: REAL_FLIGHT_S, label: "real flight 211.6 s", color: "rgba(25,158,112,.8)" }, { y: SHORT_S, label: "short < 60 s", color: "rgba(208,59,59,.8)" }], emptyText: wait });
      const shortCells = runs.map((r) => { const L = byStage(linesOf(r.run_id), cardStage(st)); return { r, f: evalLen(L[L.length - 1]) }; }).filter((x) => x.f && x.f.short);
      const a = root.querySelector(`#tr-a-${st}`);
      if (!shortCells.length) a.hidden = true;
      else { a.hidden = false; a.innerHTML = `<span><b>Short episodes</b> — ${shortCells.map((x) => `${fmt.esc(App.cellLabel(x.r))}: ${fmt.num(x.f.med, 0)} s (${fmt.esc(reasonTxt(x.f.reasons))})`).join(" · ")} vs ${REAL_FLIGHT_S} s real flight.</span>`; }
    });
    App.legend(root.querySelector("#tr-cell-legend"), state.runs.map((r) => ({ label: App.cellLabel(r), ...App.colors.cell(r), dash: App.colors.cell(r).dash.length > 0, key: r.run_id })));

    // verdicts across cells
    ["navigation", "touchdown"].forEach((st) => {
      const active = runs.filter((r) => byStage(linesOf(r.run_id), cardStage(st)).length);
      if (!active.length) { verdict(`tr-v-${st}`, "", "Not started", st === "navigation" ? (App.sharedStages(state).length ? "starts after the shared stages finish" : "first stage of each cell") : `follows stage ${App.stageMeta.navigation.n || "?"} (navigation) in each cell`); return; }
      const key = st === "navigation" ? (l) => (l.window || {}).target_area_contact_rate : (l) => l.success_rate;
      const target = st === "navigation" ? 0.5 : 0.8;
      const parts = active.map((r) => {
        const L = byStage(linesOf(r.run_id), cardStage(st)), v = key(L[L.length - 1]);
        const since = evalsSinceBest(L.map(key));
        return { r, v, since };
      });
      const best = parts.reduce((a, b) => ((b.v ?? -1) > (a.v ?? -1) ? b : a));
      const stalled = parts.filter((p) => p.since >= 10);
      const reached = parts.filter((p) => (p.v ?? 0) >= target);
      const cls = reached.length ? "good" : stalled.length ? "warn" : "run";
      verdict(`tr-v-${st}`, cls,
        `${active.length} cell${active.length > 1 ? "s" : ""} in stage · ${reached.length} at target (${fmt.pct(target)})`,
        `best ${fmt.esc(App.cellLabel(best.r))} ${fmt.pct(best.v, 0)}${stalled.length ? ` · stalled ≥10 evals: ${stalled.map((p) => fmt.esc(App.cellLabel(p.r))).join(", ")}` : ""}`);
    });

    // outcome mix
    const mixRuns = runs.map((r) => { const L = linesOf(r.run_id).filter((l) => isCellStage(l.stage)); return { r, l: L[L.length - 1] }; }).filter((x) => x.l);
    const box = root.querySelector("#tr-out-box");
    box.style.height = `${Math.max(120, 44 + mixRuns.length * 34)}px`;
    const labels = mixRuns.map((x) => `${App.cellLabel(x.r)} · S${App.stageMeta[x.l.stage].n}`);
    const datasets = OUTCOMES.map((o) => ({
      label: OUTCOME_LABEL[o], backgroundColor: outcomeColor(o), borderColor: colors.css("--surface-1"), borderWidth: { right: 2 }, borderSkipped: false, borderRadius: 3,
      data: mixRuns.map((x) => { const oc = x.l.outcomes || {}, tot = Object.values(oc).reduce((a, b) => a + b, 0) || 1; return (oc[o] || 0) / tot; }),
      tooltipFormat: (v) => fmt.pct(v, 0), barThickness: 18,
    }));
    let note = box.querySelector(".chart-empty");
    box.classList.toggle("is-empty", !mixRuns.length);
    if (!mixRuns.length) { if (!note) box.appendChild(App.el(`<div class="chart-empty">Outcome mix appears once a cell reaches navigation</div>`)); }
    else if (note) note.remove();
    App.chart(root.querySelector("#tr-out"), {
      type: "bar", data: { labels, datasets },
      options: { indexAxis: "y", interaction: { mode: "index", axis: "y", intersect: false },
        scales: { x: { stacked: true, min: 0, max: 1, ticks: { callback: (v) => fmt.pct(v) } }, y: { stacked: true, grid: { display: false }, ticks: { color: colors.css("--text-secondary") } } },
        plugins: { crosshair: false } },
    });
    App.legend(root.querySelector("#tr-out-legend"), OUTCOMES.map((o) => ({ label: OUTCOME_LABEL[o], color: outcomeColor(o) })));
  }

  function renderHealth(state) {
    const sources = (App.sharedStages(state).length ? [{ src: "_shared", label: "Shared 1–2" }] : []).concat(
      state.runs.filter((r) => r.n_lines).map((r) => ({ src: r.run_id, label: App.cellLabel(r) })));
    if (!focus || !sources.some((s) => s.src === focus)) focus = linesOf("_shared").length && sources[0] && sources[0].src === "_shared" ? "_shared" : (sources.find((x) => x.src !== "_shared") || sources[0] || { src: "_shared" }).src;
    const seg = root.querySelector("#tr-focus");
    seg.innerHTML = sources.map((s) => `<button aria-pressed="${s.src === focus}" data-src="${fmt.esc(s.src)}">${fmt.esc(s.label)}</button>`).join("");
    seg.querySelectorAll("button").forEach((b) => b.onclick = () => { focus = b.dataset.src; render(); });
    const L = linesOf(focus), bands = stageBands(L);
    const run = state.runs.find((r) => r.run_id === focus);
    const color = run ? App.colors.cell(run).color : colors.css("--accent");
    const mk = (label, f) => [{ ...single(label, pts(L, f, "timesteps"), color), borderDash: run ? App.colors.cell(run).dash : [] }];
    const last = L[L.length - 1] || {};
    lineChart(root.querySelector("#tr-ph-ent"), mk("Entropy (norm.)", (l) => l.entropy), { yMin: 0, sMax: 1, thresholds: [{ y: 0.05, label: "floor 0.05", color: "rgba(208,59,59,.8)" }], bands, xLabel: "timesteps" });
    lineChart(root.querySelector("#tr-ph-std"), mk("Action σ", (l) => l.action_std), { yMin: 0, sMax: 0.7, bands, xLabel: "timesteps" });
    lineChart(root.querySelector("#tr-ph-fps"), mk("Steps/s", (l) => l.chunk_fps), { yMin: 0, bands, xLabel: "timesteps", yFmt: (v) => fmt.int(v) });
    const set = (id, t) => { const e = root.querySelector(`#${id}-v`); if (e) e.textContent = t; };
    set("tr-ph-ent", last.entropy != null ? fmt.num(last.entropy, 3) : "");
    set("tr-ph-std", last.action_std != null ? fmt.num(last.action_std, 3) : "");
    set("tr-ph-fps", last.chunk_fps != null ? fmt.int(last.chunk_fps) : "");
  }

  // ------------------------------------------------------------------ PPO update diagnostics checklist
  const diagCache = {};   // src -> {t, lines}: checkpoint-replay diagnostics (tools/backfill_ppo_diag.py)
  async function fetchDiag(src) {
    const c = diagCache[src];
    if (c && (c.inflight || Date.now() - c.t < 60000)) return;
    diagCache[src] = { ...(c || { lines: [], t: 0 }), inflight: true };
    try { const r = await App.api(`/api/diag?src=${encodeURIComponent(src)}`); diagCache[src] = { t: Date.now(), lines: r.lines || [] }; }
    catch (e) { diagCache[src] = { t: Date.now(), lines: (c && c.lines) || [] }; }
  }
  /** Per-update diagnostics of a source: the trainer's own logged `ppo_diag` (every update, aggregated per 50k-step
   *  eval) when present, else the checkpoint replay (one real PPO update replayed from each saved checkpoint). */
  function diagOf(src) {
    const logged = linesOf(src).filter((l) => l.ppo_diag && l.ppo_diag.n_updates)
      .map((l) => ({ timesteps: l.timesteps, stage: l.stage, ...l.ppo_diag }));
    if (logged.length) return { kind: "logged", rows: logged };
    const bf = (diagCache[src] && diagCache[src].lines) || [];
    return { kind: bf.length ? "replay" : "none", rows: bf };
  }
  const SRC_LABEL = { logged: "logged every update", replay: "replayed from checkpoints", none: "—" };
  const entropyOf = (r) => (r.entropy_loss != null ? -r.entropy_loss : null);   // SB3 entropy_loss = −mean entropy (nats)
  /** change in policy entropy over the trailing ≤1M steps, at each row */
  function entropyDelta(rows, i) {
    const e = entropyOf(rows[i]); if (e == null) return null;
    let j = i; while (j > 0 && rows[i].timesteps - rows[j - 1].timesteps <= 1.0e6) j--;
    if (j === i) return null;
    const e0 = entropyOf(rows[j]); return e0 == null ? null : e - e0;
  }
  const DIAG_CHECKS = [
    { id: "kl", n: 1, chartTitle: "approx_kl (max per update batch)", val: (rows, i) => rows[i].approx_kl_max ?? rows[i].approx_kl,
      warn: 0.03, bad: 0.05, up: true, f: (v) => fmt.num(v, 4),
      cause: "Learning rate or clip range too large.", fix: "Add LR annealing and target_kl." },
    { id: "ev", n: 2, chartTitle: "Explained variance (min)", val: (rows, i) => rows[i].explained_variance_min ?? rows[i].explained_variance,
      warn: 0.5, bad: 0.0, up: false, f: (v) => fmt.num(v, 2),
      cause: "Critic failing to predict returns.", fix: "Normalise rewards, separate actor/critic networks, or increase critic capacity." },
    { id: "ent", n: 3, chartTitle: "Policy entropy (nats)", val: (rows, i) => { const d = entropyDelta(rows, i); return d == null ? null : Math.abs(d); },
      plot: (rows, i) => entropyOf(rows[i]), warn: 0.75, bad: 1.5, up: true, f: (v) => `Δ${fmt.num(v, 2)}`,
      cause: "Exploration destabilising (|Δ entropy| over 1M steps).", fix: "Clamp log_std or anneal ent_coef." },
    { id: "clip", n: 4, chartTitle: "Clip fraction (max)", val: (rows, i) => rows[i].clip_fraction_max ?? rows[i].clip_fraction,
      warn: 0.3, bad: 0.5, up: true, f: (v) => fmt.pct(v, 0),
      cause: "Updates keep hitting the trust-region boundary.", fix: "Reduce learning rate or increase batch size." },
    { id: "rank", n: 5, chartTitle: "Feature rank (srank / width, last hidden layer)", val: (rows, i) => rankVsPeak(rows, i),
      warn: 0.75, bad: 0.5, up: false, f: (v) => `${fmt.pct(v, 0)} of peak`,
      series: [["Actor", (r) => r.pi_feature_rank_frac, null, []], ["Critic", (r) => r.vf_feature_rank_frac, "--series-5", [4, 3]]],
      opt: { yMin: 0, yMax: 1, rate: true },
      cause: "Actor features collapsing (rank vs its own peak so far).", fix: "Fewer epochs / PFO, weight clipping, shrink-and-perturb or L2-to-init." },
    { id: "dead", n: 6, chartTitle: "Dormant + saturated units", val: (rows, i) => deadFrac(rows[i]),
      warn: 0.10, bad: 0.25, up: true, f: (v) => fmt.pct(v, 0),
      series: [["Actor dormant", (r) => r.pi_dormant_frac, null, []], ["Actor saturated", (r) => r.pi_saturated_frac, null, [2, 2]],
        ["Critic dormant", (r) => r.vf_dormant_frac, "--series-5", []], ["Critic saturated", (r) => r.vf_saturated_frac, "--series-5", [2, 2]]],
      opt: { yMin: 0, sMax: 0.3, rate: true },
      cause: "Units no longer respond (dormant: E|h| ≤ 2.5 % of the layer mean; saturated: tanh stuck at ±1). Worse of actor/critic.",
      fix: "Regenerative fixes: shrink-and-perturb, partial resets, L2 toward init." },
  ];
  function rankVsPeak(rows, i) {
    const v = rows[i].pi_feature_rank_frac; if (v == null) return null;
    let peak = 0; for (let j = 0; j <= i; j++) if (rows[j].pi_feature_rank_frac != null) peak = Math.max(peak, rows[j].pi_feature_rank_frac);
    return peak > 0 ? v / peak : null;
  }
  function deadFrac(r) {
    const a = (r.pi_dormant_frac ?? 0) + (r.pi_saturated_frac ?? 0), b = (r.vf_dormant_frac ?? 0) + (r.vf_saturated_frac ?? 0);
    return r.pi_dormant_frac == null && r.vf_dormant_frac == null ? null : Math.max(a, b);
  }
  /** first step the actor rank fell below 75 % of peak, the first KL warn, and the first return fall (train-window
   *  success or arrival rate dropping below half its peak after reaching >= 10 %; else window return dropping by
   *  more than half its range from the peak) */
  function collapseOrder(rows, L) {
    const first = (c) => { const i = rows.findIndex((r, k) => { const L2 = levelOf(c, c.val(rows, k)); return L2 && L2 !== "good"; }); return i < 0 ? null : rows[i].timesteps; };
    const tRank = first(DIAG_CHECKS.find((c) => c.id === "rank")), tKl = first(DIAG_CHECKS.find((c) => c.id === "kl"));
    // the success / arrival rates swing a lot eval-to-eval: smooth over 5 evals (250k steps), take the run's overall
    // peak, and the fall is the first point after that peak below half of it
    let tFall = null, what = null;
    for (const [name, get] of [["success rate", (l) => l.success_rate], ["arrival rate", (l) => (l.window || {}).controlled_arrival_rate]]) {
      const P = L.filter((l) => get(l) != null);
      const sm = P.map((_, i) => { const w = P.slice(Math.max(0, i - 4), i + 1).map(get); return w.reduce((a, b) => a + b, 0) / w.length; });
      if (!sm.length) continue;
      const ip = sm.indexOf(Math.max(...sm)), peak = sm[ip];
      if (peak < 0.10) continue;
      const k = sm.findIndex((v, i) => i > ip && v < 0.5 * peak);
      if (k >= 0) { tFall = P[k].timesteps; what = `${name} (5-eval mean) fell below half its ${fmt.pct(peak)} peak (at ${fmt.steps(P[ip].timesteps)})`; break; }
    }
    if (tFall == null) {
      const R = L.filter((l) => l.ep_reward_mean != null);
      if (R.length > 4) {
        const ys = R.map((l) => l.ep_reward_mean), lo = Math.min(...ys); let peak = -Infinity;
        for (const l of R) { if (l.ep_reward_mean > peak) peak = l.ep_reward_mean; else if (peak - l.ep_reward_mean > 0.5 * (peak - lo) && peak - lo > 1) { tFall = l.timesteps; what = "window return fell by over half its range"; break; } }
      }
    }
    return { tRank, tKl, tFall, what };
  }
  function mechVerdict(o) {
    if (o.tFall == null) return { cls: "", short: "no fall", text: "Returns have not fallen (no success/arrival or return collapse in the train window)." };
    const before = (t) => t != null && t <= o.tFall;
    const parts = `rank ${o.tRank != null ? `fell at ${fmt.steps(o.tRank)}` : "held"}, KL ${o.tKl != null ? `spiked at ${fmt.steps(o.tKl)}` : "never spiked"}, ${o.what} at ${fmt.steps(o.tFall)}`;
    if (before(o.tRank) && before(o.tKl)) return { cls: "bad", short: "rank+KL first", text: `Representation-collapse signature: ${parts}.` };
    if (before(o.tRank) || before(o.tKl)) return { cls: "warn", short: before(o.tRank) ? "rank first" : "KL first", text: `Partial signature: ${parts}.` };
    return { cls: "good", short: "returns first", text: `Not the representation mechanism: ${parts}.` };
  }
  const LEVEL_LABEL = { good: "OK", warn: "Warn", bad: "Alarm", none: "No data" };
  function levelOf(c, v) {
    if (v == null || !isFinite(v)) return null;
    if (c.up) return v > c.bad ? "bad" : v > c.warn ? "warn" : "good";
    return v < c.bad ? "bad" : v < c.warn ? "warn" : "good";
  }
  const RANK = { good: 0, warn: 1, bad: 2 };
  /** worst level over the run, where it first tripped, and the latest value */
  function assess(c, rows) {
    let worst = null, worstV = null, worstT = null, first = null, latest = null, latestL = null;
    rows.forEach((r, i) => {
      const v = c.val(rows, i), L = levelOf(c, v); if (!L) return;
      latest = v; latestL = L;
      if (L !== "good" && first == null) first = r.timesteps;
      if (worst == null || RANK[L] > RANK[worst] || (RANK[L] === RANK[worst] && L !== "good" && (c.up ? v > worstV : v < worstV))) { worst = L; worstV = v; worstT = r.timesteps; }
    });
    return { level: worst || "none", worstV, worstT, first, latest, latestL };
  }
  function dgCell(c, a) {
    if (a.level === "none") return `<span class="dgs"><span class="lb">no data</span></span>`;
    const at = a.level === "good" ? "" : ` <span class="lb">@ ${fmt.steps(a.worstT)}</span>`;
    return `<span class="dgs ${a.level}">${LEVEL_LABEL[a.level]} ${c.f(a.worstV)}${at}</span>`;
  }
  function renderDiag(state) {
    const runs = state.runs.filter((r) => r.n_lines);
    root.querySelector("#tr-dg-table").innerHTML = runs.map((r) => {
      const d = diagOf(r.run_id), c = App.colors.cell(r);
      return `<tr class="row" data-src="${fmt.esc(r.run_id)}"><td><div class="cellname"><span class="sw${c.dash.length ? " dash" : ""}" style="background:${c.color};--c:${c.color}"></span>${fmt.esc(App.cellLabel(r))}</div></td>
        <td class="src-tag">${SRC_LABEL[d.kind]}${d.rows.length ? ` · ${d.rows.length} pts` : ""}</td>
        ${DIAG_CHECKS.map((ck) => `<td>${dgCell(ck, assess(ck, d.rows))}</td>`).join("")}
        <td>${(() => { if (!d.rows.length) return `<span class="dgs"><span class="lb">no data</span></span>`; const m = mechVerdict(collapseOrder(d.rows, linesOf(r.run_id))); return `<span class="dgs ${m.cls}" title="${fmt.esc(m.text)}">${m.short}</span>`; })()}</td></tr>`;
    }).join("") || `<tr><td colspan="9" class="src-tag">No runs</td></tr>`;
    root.querySelectorAll("#tr-dg-table tr.row").forEach((tr) => tr.classList.toggle("focus", tr.dataset.src === focus));

    const run = state.runs.find((r) => r.run_id === focus);
    const d = diagOf(focus || ""), rows = d.rows, L = linesOf(focus || ""), bands = stageBands(L);
    const color = run ? App.colors.cell(run).color : colors.css("--accent");
    const dash = run ? App.colors.cell(run).dash : [];
    const lede = root.querySelector("#tr-dg-lede");
    lede.textContent = d.kind === "replay"
      ? `${run ? App.cellLabel(run) : focus}: this run did not log update statistics, so each point is one real PPO update replayed from a saved checkpoint (~266k steps apart). Click a row to focus a cell.`
      : d.kind === "logged" ? `${run ? App.cellLabel(run) : focus}: logged by the trainer, every gradient update, aggregated per 50k-step eval (max/min inside the chunk so a spike cannot average away). Click a row to focus a cell.`
      : "No update diagnostics for this source yet (run tools/backfill_ppo_diag.py for a run that did not log them).";
    const thr = (c) => [{ y: c.warn, label: `warn ${c.f(c.warn).replace("Δ", "")}`, color: colors.alpha(colors.css("--warning"), 0.9) },
      { y: c.bad, label: `alarm ${c.f(c.bad).replace("Δ", "")}`, color: colors.alpha(colors.css("--critical"), 0.9) }];
    DIAG_CHECKS.forEach((c) => {
      const data = rows.map((r, i) => ({ x: r.timesteps, y: (c.plot || c.val)(rows, i) })).filter((p) => p.y != null && isFinite(p.y));
      const opt = { bands, xLabel: "timesteps", xMin: 0, emptyText: "No diagnostics for this source", ...(c.opt || {}) };
      if (c.id === "ev") Object.assign(opt, { sMin: -0.2, yMax: 1, thresholds: thr(c) });
      else if (c.id === "clip") Object.assign(opt, { yMin: 0, sMax: 0.6, rate: true, thresholds: thr(c) });
      else if (c.id === "kl") Object.assign(opt, { yMin: 0, sMax: 0.06, yFmt: (v) => fmt.num(v, 3), thresholds: thr(c) });
      const pr = d.kind === "replay" ? 3 : 0;
      // the other cells, faint, behind the focused one (all cells tend to look alike on their own)
      const others = state.runs.filter((r) => r.n_lines && r.run_id !== focus).map((r) => {
        const rr = diagOf(r.run_id).rows, get = c.series ? (x) => c.series[0][1](x) : null;
        const pts2 = rr.map((x, i) => ({ x: x.timesteps, y: get ? get(x) : (c.plot || c.val)(rr, i) })).filter((q) => q.y != null && isFinite(q.y));
        return { ...cellDs(r, pts2, true), borderWidth: 1, pointRadius: 0, order: 2, label: `${App.cellLabel(r)} (other)` };
      });
      const ds0 = c.series
        ? c.series.map(([label, get, cvar, bd]) => ({ ...single(label, rows.map((r) => ({ x: r.timesteps, y: get(r) })).filter((p) => p.y != null && isFinite(p.y)), cvar ? colors.css(cvar) : color), borderDash: bd, pointRadius: pr }))
        : [{ ...single(c.chartTitle, data, color), borderDash: dash, pointRadius: pr }];
      const ds = ds0.map((x) => ({ ...x, order: 1 })).concat(others);   // lower order is drawn on top
      if (c.series && !c.opt.thresholds && c.id === "dead") opt.thresholds = thr(c);
      lineChart(root.querySelector(`#tr-dg-${c.id}`), ds, opt);
      const a = assess(c, rows);
      const vEl = root.querySelector(`#tr-dg-${c.id}-v`);
      if (vEl) vEl.textContent = a.latest != null ? c.f(a.latest) : "";
      const vd = root.querySelector(`#tr-dg-v-${c.id}`);
      vd.className = `verdict dg-verdict ${a.level === "none" ? "" : a.level}`;
      vd.innerHTML = a.level === "none" ? "<span>No data</span>"
        : a.level === "good" ? `<span><b>OK</b> <span class="why">— never past ${c.f(c.warn).replace("Δ", "")}</span></span>`
        : `<span><b>${LEVEL_LABEL[a.level]}</b> <span class="why">— worst ${c.f(a.worstV)} at ${fmt.steps(a.worstT)}; first tripped ${fmt.steps(a.first)} · latest ${c.f(a.latest)} (${LEVEL_LABEL[a.latestL]})</span></span>`;
    });
    const succ = [{ ...single("Success", pts(L, (l) => l.success_rate, "timesteps"), color), borderDash: dash },
      { ...single("Arrival", pts(L, (l) => (l.window || {}).controlled_arrival_rate, "timesteps"), colors.css("--series-3")), borderDash: [4, 3] }];
    const m = rows.length ? mechVerdict(collapseOrder(rows, L)) : null;
    const mv = root.querySelector("#tr-dg-mech");
    mv.className = `verdict dg-verdict ${m ? m.cls : ""}`;
    mv.innerHTML = m ? `<span><b>${fmt.esc(m.short)}</b></span>` : "<span>No data</span>";
    root.querySelector("#tr-dg-mech-why").textContent = m ? m.text : "";
    lineChart(root.querySelector("#tr-dg-succ"), succ, { yMin: 0, yMax: 1, rate: true, bands, xLabel: "timesteps", xMin: 0 });
  }

  /** Single per-cell stage (v3 waypoints): both cards show that stage, titled by what they measure. */
  function labelCellCards() {
    if (CELL.length !== 1) return;
    const st = CELL[0], m = App.stageMeta[st] || { label: st };
    const set = (card, n, title) => {
      const v = root.querySelector(`#tr-v-${card}`); if (!v) return;
      const c = v.closest(".stage-card");
      const ne = c.querySelector(`#tr-n-${card}`), te = c.querySelector(".card-title");
      if (ne) ne.textContent = n; if (te) te.textContent = title;
    };
    set("navigation", `Stage 1 · per cell · ${m.label}`, `${m.label} — route and arrival`);
    set("touchdown", `Stage 1 · per cell · ${m.label}`, `${m.label} — landing outcome`);
    const ph = root.querySelector("#tr-cell-head"); if (ph) ph.textContent = `Per-cell training · ${m.label} (single stage)`;
    const sub = root.querySelector("#tr-out-box") && root.querySelector("#tr-out-box").closest(".card").querySelector(".card-sub");
    if (sub) sub.textContent = `Last 100 training episodes of each cell (stage: ${m.label})`;
  }

  function render() {
    const state = lastState; if (!root || !state) return;
    const sh = App.sharedStages(state);
    CELL = App.activeStages(state).filter((s) => !sh.includes(s));
    if (!CELL.length) CELL = ["navigation", "touchdown"];
    if (spec && builtTwo !== !App.sharedStages(state).length) buildShared();   // config / attempt changed
    labelCellCards();
    renderMatrix(state);
    if (spec && App.sharedStages(state).length) { renderSharedStage(state, "control"); renderSharedStage(state, "energy"); }
    renderCellStages(state);
    renderHealth(state);
    renderDiag(state);
    // keep the focused row highlighted after a click
    root.querySelectorAll("#tr-matrix tr.row").forEach((tr) => tr.classList.toggle("focus", tr.dataset.src === focus));
  }

  async function update(state) {
    lastState = state;
    const jobs = [];
    if (state.shared) jobs.push(fetchSource("_shared", state.shared.n_lines));
    state.runs.filter((r) => r.n_lines).forEach((r) => { jobs.push(fetchSource(r.run_id, r.n_lines)); jobs.push(fetchDiag(r.run_id)); });
    render();                       // instant paint from cache, then refresh with any new lines
    await Promise.all(jobs);
    if (lastState === state) render();
  }

  App.register({ id: "training", label: "Training", order: 1, mount, update });
})();
