/* Reward tab — is the reward doing what it should?  Decomposition, dominance, hacking tells, spec explorer.
 * Data: /api/metrics (window-mean per-episode term totals), /api/reward_spec, /api/traj_index + /api/traj.
 * Only tabs/reward.js; styles injected under #view-reward. Contract: see core.js header. */
(function () {
  const F = App.fmt, C = App.colors;
  const TYPES = ["penalty", "event", "bonus", "potential", "progress", "terminal", "outcome"];
  const TYPE_LABEL = { penalty: "Envelope penalties", event: "Event penalties", bonus: "Shaping bonuses",
    potential: "Potentials Φ", progress: "Goal progress (3D closeness)", terminal: "Stage terminals", outcome: "Outcome (W_T·score + W_Q·q)" };
  const OUTCOMES = [["success", "--good", "✓"], ["overrun", "--warning", "↦"], ["hard_landing", "--serious", "▼"],
    ["ditched_instead", "--series-7", "≈"], ["crash", "--critical", "✕"]];
  const OUTCOME_TERMS = new Set(["terminal_score", "terminal_quality_bonus"]);
  const MAX_BINS = 140;

  const S = { src: null, srcPinned: false, group: "type", spec: null, cache: {}, idx: null, idxSig: "",
    flight: null, flightPinned: false, trajCache: {}, sig: "", el: null,
    best: { run: null, stage: null, pinned: false, idx: null, shownSig: "", data: null, clip: true } };

  // ---------------------------------------------------------------- styles
  const STYLE = `
  #view-reward .rw-head{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:12px;margin:20px 0 14px}
  #view-reward .stack>*,#view-reward .tells>*,#view-reward .row2>*,#view-reward .outc>*{min-width:0}
  #view-reward .tell .sub,#view-reward .flag,#view-reward .mini,#view-reward .note{overflow-wrap:anywhere}
  #view-reward .rw-head>div:first-child{flex:1 1 320px;min-width:0}
  #view-reward .rw-head .controls{flex-wrap:wrap}
  #view-reward .card-head{flex-wrap:wrap}
  @media (max-width:720px){#view-reward select{max-width:100%}#view-reward .seg button{padding:5px 8px}}
  #view-reward .rw-head p{margin:4px 0 0;color:var(--text-secondary);max-width:760px}
  #view-reward .guide{font-size:12px;color:var(--text-muted);margin:-4px 0 12px;line-height:1.45}
  #view-reward .guide b{color:var(--text-secondary);font-weight:500}
  #view-reward .tells{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:12px}
  @media (max-width:1100px){#view-reward .tells{grid-template-columns:repeat(2,minmax(0,1fr))}}
  @media (max-width:720px){#view-reward .tells{grid-template-columns:1fr}}
  #view-reward .tell{background:var(--surface-1);border:1px solid var(--border);border-radius:var(--radius);padding:12px 14px;position:relative;overflow:hidden}
  #view-reward .tell .label{font-size:12px;color:var(--text-secondary)}
  #view-reward .tell .value{font-size:20px;font-weight:600;letter-spacing:-.02em;margin-top:2px}
  #view-reward .tell .sub{font-size:12px;color:var(--text-muted);margin-top:2px;line-height:1.4}
  #view-reward .tell::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--border-strong)}
  #view-reward .tell.ok::before{background:var(--good)} #view-reward .tell.warn::before{background:var(--warning)}
  #view-reward .tell.bad::before{background:var(--critical)}
  #view-reward .sev{display:inline-flex;align-items:center;gap:5px;font-size:11px;font-family:var(--mono);padding:1px 7px;border-radius:999px;border:1px solid var(--border-strong);color:var(--text-secondary);margin-left:6px;vertical-align:middle}
  #view-reward .sev.ok{border-color:rgba(12,163,12,.45)} #view-reward .sev.warn{border-color:rgba(250,178,25,.5)} #view-reward .sev.bad{border-color:rgba(208,59,59,.6)}
  #view-reward .sev i{width:6px;height:6px;border-radius:50%;background:var(--text-muted);font-style:normal}
  #view-reward .sev.ok i{background:var(--good)} #view-reward .sev.warn i{background:var(--warning)} #view-reward .sev.bad i{background:var(--critical)}
  #view-reward .stack{display:grid;gap:12px}
  #view-reward .row2{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:12px}
  @media (max-width:1100px){#view-reward .row2{grid-template-columns:1fr}}
  #view-reward .lg{margin-top:10px}
  #view-reward .spec td.w{font-family:var(--mono);text-align:center;min-width:76px;cursor:default;border-left:1px solid var(--border)}
  #view-reward .spec td.w.zero{color:var(--text-muted)}
  #view-reward .spec th.st{text-align:center;border-left:1px solid var(--border)}
  #view-reward .spec td.tn{white-space:nowrap}
  #view-reward .spec tr.sep td{border-top:1px solid var(--border-strong);background:var(--surface-2)}
  #view-reward .spec .grp td{color:var(--text-muted);font-size:11px;text-transform:uppercase;letter-spacing:.06em;padding-top:14px}
  #view-reward .ttype{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:8px;vertical-align:middle}
  #view-reward .outc{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
  @media (max-width:1100px){#view-reward .outc{grid-template-columns:1fr}}
  #view-reward .outc table td:first-child{white-space:nowrap}
  #view-reward .formula{font-family:var(--mono);font-size:11.5px;color:var(--text-primary);word-break:break-word}
  #view-reward .inv{list-style:none;padding:0;margin:0;display:grid;gap:8px}
  #view-reward .inv li{display:flex;gap:10px;font-size:13px;color:var(--text-secondary);line-height:1.45}
  #view-reward .inv li::before{content:"✓";color:var(--good);font-weight:600;flex:none}
  #view-reward .linkish{cursor:pointer;border-bottom:1px dashed var(--border-strong)}
  #view-reward .linkish:hover{border-bottom-color:var(--text-secondary)}
  #view-reward .note{font-size:12px;color:var(--text-muted)}
  #view-reward .flag{font-size:12px;color:var(--text-secondary);margin-top:8px}
  #view-reward .mini{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);margin-top:8px}
  #view-reward .mini b{color:var(--text-primary);font-family:var(--mono);font-weight:500}
  .rw-tip{position:fixed;z-index:70;pointer-events:none;max-width:420px;background:rgba(17,17,17,.97);border:1px solid var(--border-strong);border-radius:10px;padding:10px 12px;font-size:12px;box-shadow:0 12px 30px rgba(0,0,0,.5);color:var(--text-secondary);line-height:1.45}
  .rw-tip .h{color:var(--text-primary);font-weight:600;margin-bottom:4px;font-family:var(--mono)}
  .rw-tip .f{font-family:var(--mono);color:var(--text-primary);margin:6px 0;word-break:break-word}
  .rw-tt{min-width:260px}
  .rw-tt .r{display:grid;grid-template-columns:10px minmax(0,1fr) auto auto;gap:6px;align-items:center;padding:1px 0}
  .rw-tt .r .sw{width:8px;height:8px;border-radius:2px}
  .rw-tt .r .k{color:var(--text-secondary);font-family:var(--mono);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .rw-tt .r .v{font-family:var(--mono);color:var(--text-primary);text-align:right}
  .rw-tt .r .s{font-family:var(--mono);color:var(--text-muted);text-align:right;min-width:38px}
  .rw-tt .r.top .k,.rw-tt .r.top .v{color:var(--text-primary);font-weight:600}
  .rw-tt .r.top{background:rgba(255,255,255,.05);border-radius:4px}
  .rw-tt .sum{border-top:1px solid var(--border-strong);margin-top:4px;padding-top:4px}
  .rw-tt .more{color:var(--text-muted);font-size:11px;margin-top:2px}
  #view-reward .best-cap{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);margin:-2px 0 10px}
  #view-reward .best-cap b{color:var(--text-primary);font-family:var(--mono);font-weight:500}
  #view-reward .best-cap .new{color:var(--good)}
  `;

  // ---------------------------------------------------------------- helpers
  const esc = F.esc;
  const typeOf = (id) => OUTCOME_TERMS.has(id) ? "outcome" : ((S.spec && S.spec.terms[id] && S.spec.terms[id].type) || "penalty");
  const termOrder = () => {
    const ids = Object.keys((S.spec && S.spec.terms) || {});
    return [...ids, "terminal_score", "terminal_quality_bonus"];
  };
  /** Fixed colour per term: its type's hue, alpha stepped by the term's fixed position within that type in the spec
   * (never by rank or by which terms happen to be present), so a term keeps its colour in every chart. */
  // Per-term colour (user request 2026-11-23: terms were indistinguishable shades of one hue). Each term gets its own
  // slot by its FIXED position in the spec (never by rank/presence): hue = position mod 8 over the categorical palette,
  // shade = position div 8 (base, lighter, darker) so 24 terms stay distinct and neighbours in the spec differ in hue.
  const SHADES = [0, 0.38, -0.38];
  function shade(hex, f) {
    const n = parseInt(hex.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255];
    const m = c.map((v) => Math.round(f >= 0 ? v + (255 - v) * f : v * (1 + f)));
    return "#" + m.map((v) => v.toString(16).padStart(2, "0")).join("");
  }
  function termColor(id) {
    const i = Math.max(0, termOrder().indexOf(id));
    return shade(C.series(i % 8), SHADES[Math.floor(i / 8) % SHADES.length]);
  }
  const sevCls = (lvl) => ({ ok: "ok", warn: "warn", bad: "bad" }[lvl] || "");
  const sev = (lvl, text) => `<span class="sev ${sevCls(lvl)}"><i></i>${esc(text)}</span>`;

  function sourceList(state) {
    const out = [];
    if (state.shared) out.push({ key: "_shared", label: "Shared · stages 1–2", n: state.shared.n_lines || 0, enabled: (state.shared.n_lines || 0) > 0 });
    (state.runs || []).forEach((r) => out.push({ key: r.run_id, label: App.cellLabel(r), n: r.n_lines || 0, enabled: (r.n_lines || 0) > 0, run: r }));
    return out;
  }
  function defaultSource(state) {
    const live = (state.runs || []).filter((r) => r.status === "running" && r.last && (r.last.stage === "navigation" || r.last.stage === "touchdown"))
      .sort((a, b) => (b.updated || 0) - (a.updated || 0))[0];
    if (live) return live.run_id;
    if (state.shared && state.shared.n_lines) return "_shared";
    const any = (state.runs || []).find((r) => r.n_lines > 0);
    return any ? any.run_id : "_shared";
  }

  async function metricsFor(src, n) {
    const c = S.cache[src];
    if (c && c.n === n) return c.lines;
    const { lines } = await App.api(`/api/metrics?src=${encodeURIComponent(src)}`);
    S.cache[src] = { n, lines };
    return lines;
  }

  /** Series definitions for the current grouping: [{key, label, color, type, ids}] (fixed order, never by rank). */
  function seriesDefs(lines) {
    const present = new Set();
    lines.forEach((m) => Object.entries(m.reward_terms || {}).forEach(([k, v]) => { if (v) present.add(k); }));
    if (S.group === "type") {
      return TYPES.filter((t) => [...present].some((id) => typeOf(id) === t))
        .map((t) => ({ key: t, label: TYPE_LABEL[t], color: C.term(t), type: t, ids: [...present].filter((id) => typeOf(id) === t) }));
    }
    const defs = [];
    TYPES.forEach((t) => {
      const ids = termOrder().filter((id) => present.has(id) && typeOf(id) === t);
      ids.forEach((id) => defs.push({ key: id, label: id, color: termColor(id), type: t, ids: [id] }));
    });
    return defs;
  }

  /** Bin metric lines into <= MAX_BINS columns (mean within bin, never crossing a stage boundary). */
  function binLines(lines) {
    if (lines.length <= MAX_BINS) return lines.map((m) => ({ items: [m], last: m }));
    const k = Math.ceil(lines.length / MAX_BINS), bins = [];
    let cur = [];
    lines.forEach((m) => {
      if (cur.length && (cur.length >= k || cur[cur.length - 1].stage !== m.stage)) { bins.push(cur); cur = []; }
      cur.push(m);
    });
    if (cur.length) bins.push(cur);
    return bins.map((items) => ({ items, last: items[items.length - 1] }));
  }
  const meanOf = (items, f) => { const v = items.map(f).filter((x) => x != null && isFinite(x)); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };

  function stageBands(bins) {
    const out = [];
    bins.forEach((b, i) => {
      const st = b.last.stage, prev = out[out.length - 1];
      if (prev && prev.stage === st) prev.x1 = i + 0.5;
      else out.push({ stage: st, x0: i - 0.5, x1: i + 0.5, label: `S${(App.stageMeta[st] || {}).n || "?"} ${(App.stageMeta[st] || {}).label || st}` });
    });
    // label only bands wide enough to hold their text (narrow stages would collide on small screens)
    const narrow = window.innerWidth < 720 ? 0.3 : 0.12;
    out.forEach((b) => { if ((b.x1 - b.x0) / Math.max(bins.length, 1) < narrow) b.label = `S${(App.stageMeta[b.stage] || {}).n || "?"}`; });
    return out;
  }

  const xTicks = { autoSkip: true, maxTicksLimit: 8, maxRotation: 0 };

  /** Tooltip listing EVERY term (not just the chart's series): sorted by |value|, sign shown, share of sum|terms|,
   * the dominant term highlighted, then the total. rows = [{id, v}] */
  const TT_MAX = 18;
  function termsTooltipHtml(title, rows, extra) {
    const nz = rows.filter((r) => r.v && isFinite(r.v)).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
    const abs = nz.reduce((a, r) => a + Math.abs(r.v), 0), tot = nz.reduce((a, r) => a + r.v, 0);
    const fmtV = (v) => (v >= 0 ? "+" : "−") + F.num(Math.abs(v), Math.abs(v) >= 10 ? 2 : Math.abs(v) >= 0.01 ? 3 : 5);
    const shown = nz.slice(0, TT_MAX);
    const body = shown.map((r, i) => `<div class="r ${i === 0 ? "top" : ""}"><span class="sw" style="background:${termColor(r.id)}"></span>` +
      `<span class="k" title="${esc(r.id)}">${esc(r.id)}${i === 0 ? " · dominant" : ""}</span><span class="v">${fmtV(r.v)}</span>` +
      `<span class="s">${abs ? F.pct(Math.abs(r.v) / abs) : ""}</span></div>`).join("");
    const more = nz.length > TT_MAX ? `<div class="more">+ ${nz.length - TT_MAX} smaller terms</div>` : "";
    return `<div class="h">${esc(title)}</div>${body || `<div class="muted">no reward paid here</div>`}${more}` +
      `<div class="r sum"><span></span><span class="k">total</span><span class="v">${fmtV(tot)}</span><span class="s"></span></div>${extra || ""}`;
  }
  let ttEl = null;
  function termsTooltip(ctx, build) {
    if (!ttEl) { ttEl = document.createElement("div"); ttEl.className = "rw-tip rw-tt"; document.body.appendChild(ttEl); }
    const t = ctx.tooltip;
    if (!t || t.opacity === 0 || !(t.dataPoints || []).length) { ttEl.style.display = "none"; return; }
    const html = build(t.dataPoints[0].dataIndex);
    if (!html) { ttEl.style.display = "none"; return; }
    ttEl.innerHTML = html; ttEl.style.display = "block";
    const r = ctx.chart.canvas.getBoundingClientRect();
    let x = r.left + t.caretX + 16, y = r.top + t.caretY - 20;
    const w = ttEl.offsetWidth, h = ttEl.offsetHeight;
    if (x + w > window.innerWidth - 8) x = r.left + t.caretX - w - 16;
    if (y + h > window.innerHeight - 8) y = window.innerHeight - h - 8;
    ttEl.style.left = `${Math.max(8, x)}px`; ttEl.style.top = `${Math.max(8, y)}px`;
  }

  // ---------------------------------------------------------------- mount
  function mount(el) {
    S.el = el;
    if (!document.getElementById("rw-style")) {
      const st = document.createElement("style"); st.id = "rw-style"; st.textContent = STYLE; document.head.appendChild(st);
    }
    el.innerHTML = `
    <div class="rw-head">
      <div><h2>Reward</h2>
        <p>Is the reward paying for the behaviour we want? Decomposition per term, single-term dominance, where in a flight reward is earned, and the spec itself.</p></div>
      <div class="controls" style="margin:0">
        <select id="rw-src" aria-label="Source"></select>
        <div class="seg" id="rw-group" role="group" aria-label="Grouping">
          <button data-g="type" aria-pressed="true">By term type</button><button data-g="term" aria-pressed="false">Individual terms</button>
        </div>
      </div>
    </div>

    <div class="tells" id="rw-tells"></div>

    <div class="stack">
      <div class="card">
        <div class="card-head"><div><div class="card-title">Reward decomposition over training</div>
          <div class="card-sub">Window-mean per-episode total of each term (last 100 training episodes) · positive above 0, negative below</div></div></div>
        <div class="guide"><b>Healthy:</b> shaping bonuses and potentials do the early work, and outcome terms take over as success rises. <b>Watch:</b> a penalty that still dominates late, or a terminal paid on every episode while nothing else moves.</div>
        <div class="chart-box tall"><canvas id="rw-decomp"></canvas></div>
        <div class="lg" id="rw-decomp-lg"></div>
      </div>

      <div class="row2">
        <div class="card">
          <div class="card-head"><div><div class="card-title">Net return</div><div class="card-sub">ep_reward_mean · sum of all terms · same x as above</div></div></div>
          <div class="guide"><b>Healthy:</b> rises within each stage. Drops at a stage boundary are expected, because each stage changes the reward.</div>
          <div class="chart-box short"><canvas id="rw-net"></canvas></div>
          <div class="mini" id="rw-net-mini"></div>
        </div>
        <div class="card">
          <div class="card-head"><div><div class="card-title">Outcome mix over training</div><div class="card-sub">Share of the last 100 training episodes</div></div></div>
          <div class="guide"><b>Healthy:</b> crash shrinks first, then success grows in touchdown. <b>Watch:</b> 100% crash with rising return means the reward pays for something other than flying.</div>
          <div class="chart-box short"><canvas id="rw-outc"></canvas></div>
          <div class="lg" id="rw-outc-lg"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head"><div><div class="card-title">Share of |reward|</div><div class="card-sub">Each series' share of total reward magnitude · the Watchdog flags any single term above 80%</div></div></div>
        <div class="guide"><b>Healthy:</b> no single term near the line once the stage is underway. <b>Watch:</b> one term above 80%. The policy is then optimising that term alone, which is a classic sign of reward hacking.</div>
        <div class="chart-box"><canvas id="rw-share"></canvas></div>
        <div class="flag" id="rw-share-flag"></div>
      </div>

      <div class="card">
        <div class="card-head"><div><div class="card-title">Where in the flight is reward earned?</div>
          <div class="card-sub">Cumulative reward per series along one deterministic eval flight (exact NTSB start state)</div></div>
          <div class="controls" style="margin:0"><select id="rw-flight" aria-label="Eval flight"></select><select id="rw-seed" aria-label="Seed"></select></div></div>
        <div class="guide"><b>Healthy:</b> potentials climb steadily toward 0 as the aircraft closes on the target, and the outcome step comes at a plausible flight time (Sully took 208 s). <b>Watch:</b> most of the return arriving in a single terminal jump after a short flight.</div>
        <div class="chart-box tall"><canvas id="rw-flightc"></canvas></div>
        <div class="lg" id="rw-flight-lg"></div>
        <div class="mini" id="rw-flight-mini"></div>
      </div>

      <div class="card">
        <div class="card-head"><div><div class="card-title">Best flight · reward per tick</div>
          <div class="card-sub">Highest-return eval flight of the stage so far · every 0.1 s tick, each term stacked (positive above 0, negative below) · redraws only when a new best is saved</div></div>
          <div class="controls" style="margin:0"><select id="rw-best-run" aria-label="Cell"></select><select id="rw-best-stage" aria-label="Stage"></select>
            <div class="seg" id="rw-best-clip" role="group" aria-label="Y range"><button data-c="1" aria-pressed="true">Per-tick flow</button><button data-c="0" aria-pressed="false">Full range</button></div></div></div>
        <div class="guide"><b>Read:</b> the tall band is what pays every tick. Terminal terms arrive as one spike at the last tick; <b>Per-tick flow</b> clips it and labels its value so the flow stays readable. Hover any tick for every term at that moment.</div>
        <div class="best-cap" id="rw-best-cap"></div>
        <div class="chart-box tall"><canvas id="rw-best"></canvas></div>
        <div class="lg" id="rw-best-lg"></div>
      </div>

      <div class="card">
        <div class="card-head"><div><div class="card-title">Reward spec explorer</div>
          <div class="card-sub">Active weight of every term per stage · |w| = the most that term can add or subtract over one episode · hover a cell for its formula and rationale</div></div>
          <span class="mono linkish" id="rw-specfile" title="Open the spec">rl_utils/rewards/us1549_reward.yaml ↗</span></div>
        <div class="table-wrap"><table class="t spec" id="rw-spec"></table></div>
      </div>

      <div class="card">
        <div class="card-head"><div><div class="card-title">Outcome scores per variant</div><div class="card-sub">The reported score with no shaping: the number in the 3×2 results matrix</div></div></div>
        <div class="outc" id="rw-outcomes"></div>
      </div>

      <div class="card">
        <div class="card-head"><div><div class="card-title">Invariants</div><div class="card-sub">Checked numerically by the reward self-check before GATE 2 (python -m rl_utils.rewards.us1549_reward), not live</div></div></div>
        <ul class="inv" id="rw-inv"></ul>
      </div>
    </div>`;

    el.querySelector("#rw-src").addEventListener("change", (e) => { S.src = e.target.value; S.srcPinned = true; S.sig = ""; S.flightPinned = false; refresh(); });
    el.querySelectorAll("#rw-group button").forEach((b) => b.addEventListener("click", () => {
      S.group = b.dataset.g;
      el.querySelectorAll("#rw-group button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      S.sig = ""; refresh(); renderFlight();
    }));
    el.querySelector("#rw-flight").addEventListener("change", (e) => {
      const [src, stage] = e.target.value.split("|"); S.flight = { src, stage, seed: null }; S.flightPinned = true; fillSeeds(); renderFlight();
    });
    el.querySelector("#rw-seed").addEventListener("change", (e) => { if (S.flight) { S.flight.seed = +e.target.value; renderFlight(); } });
    el.querySelector("#rw-best-run").addEventListener("change", (e) => { S.best.run = e.target.value; S.best.stage = null; S.best.pinned = true; S.best.shownSig = ""; renderBestPickers(); loadBest(); });
    el.querySelector("#rw-best-stage").addEventListener("change", (e) => { S.best.stage = e.target.value; S.best.pinned = true; S.best.shownSig = ""; loadBest(); });
    el.querySelectorAll("#rw-best-clip button").forEach((b) => b.addEventListener("click", () => {
      S.best.clip = b.dataset.c === "1";
      el.querySelectorAll("#rw-best-clip button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      drawBest();
    }));
    el.querySelector("#rw-specfile").addEventListener("click", () => App.openDoc("rl_utils/rewards/us1549_reward.yaml", "Reward spec"));
  }

  // ---------------------------------------------------------------- update loop
  async function update(state) {
    if (!S.el) return;
    try {
      if (!S.spec) { S.spec = await App.api("/api/reward_spec"); renderSpec(); }
    } catch (e) { /* spec optional for charts */ }
    const srcs = sourceList(state);
    if (!S.srcPinned || !srcs.some((s) => s.key === S.src && s.enabled)) { S.src = defaultSource(state); }
    const sel = S.el.querySelector("#rw-src");
    sel.innerHTML = srcs.map((s) => `<option value="${esc(s.key)}" ${s.enabled ? "" : "disabled"} ${s.key === S.src ? "selected" : ""}>${esc(s.label)}${s.enabled ? "" : " — no data yet"}</option>`).join("");
    S.state = state;
    await refresh();
    // trajectory index: refetch when anything new was logged
    const idxSig = srcs.map((s) => s.n).join(",");
    if (idxSig !== S.idxSig) {
      S.idxSig = idxSig;
      try { S.idx = await App.api("/api/traj_index"); } catch (e) { S.idx = S.idx || []; }
      fillFlights(); renderFlight();
    }
    try { S.best.idx = await App.api("/api/best_index"); } catch (e) { S.best.idx = S.best.idx || {}; }
    renderBestPickers();
    loadBest();
  }

  // ---------------------------------------------------------------- best flight: reward per tick
  const STAGE_N = (st) => (App.stageMeta[st] || {}).n || 0;
  function bestLabel(run) {
    if (run === "_shared") return "Shared · stages 1–2";
    const r = ((S.state && S.state.runs) || []).find((x) => x.run_id === run);
    return r ? App.cellLabel(r) : run;
  }
  function renderBestPickers() {
    const idx = S.best.idx || {}, B = S.best;
    const runs = Object.keys(idx);
    const has = (run) => (idx[run] || []).length > 0;
    const latest = (run) => (idx[run] || []).reduce((a, m) => Math.max(a, STAGE_N(m.stage) * 1e12 + (m.updated || 0)), 0);
    if (!B.pinned || !has(B.run)) {
      const cand = runs.filter(has);
      B.run = has(S.src) && S.src !== "_shared" ? S.src : (cand.sort((a, b) => latest(b) - latest(a))[0] || null);
    }
    const rs = S.el.querySelector("#rw-best-run"), ss = S.el.querySelector("#rw-best-stage");
    if (!runs.length || !B.run) {
      rs.innerHTML = `<option>No best flight yet</option>`; rs.disabled = true; ss.innerHTML = ""; ss.disabled = true; return;
    }
    rs.disabled = false;
    rs.innerHTML = runs.map((r) => `<option value="${esc(r)}" ${has(r) ? "" : "disabled"} ${r === B.run ? "selected" : ""}>${esc(bestLabel(r))}${has(r) ? "" : " — none yet"}</option>`).join("");
    const metas = [...(idx[B.run] || [])].sort((a, b) => STAGE_N(a.stage) - STAGE_N(b.stage));
    if (!B.stage || !metas.some((m) => m.stage === B.stage) || !B.pinned) B.stage = metas.length ? metas[metas.length - 1].stage : null;
    ss.disabled = !metas.length;
    ss.innerHTML = metas.map((m) => `<option value="${esc(m.stage)}" ${m.stage === B.stage ? "selected" : ""}>S${STAGE_N(m.stage)} ${esc((App.stageMeta[m.stage] || {}).label || m.stage)}</option>`).join("");
  }
  async function loadBest() {
    const B = S.best;
    const meta = ((B.idx || {})[B.run] || []).find((m) => m.stage === B.stage);
    if (!meta) { B.data = null; B.shownSig = ""; drawBest(); return; }
    const sig = `${B.run}|${B.stage}|${meta.updated}`;
    if (sig === B.shownSig) return;                 // only a NEW best (or a new selection) redraws
    try {
      B.data = await App.api(`/api/best_traj?run=${encodeURIComponent(B.run)}&stage=${encodeURIComponent(B.stage)}`);
      B.prevReturn = B.data && B.shownSig.split("|").slice(0, 2).join("|") === `${B.run}|${B.stage}` ? B.lastReturn : null;
      B.lastReturn = meta.return;
      B.shownSig = sig;
      B.newAt = Date.now();
    } catch (e) { B.data = null; }
    drawBest();
  }
  function drawBest() {
    if (!S.el) return;
    const B = S.best, d = B.data, cap = S.el.querySelector("#rw-best-cap"), lg = S.el.querySelector("#rw-best-lg");
    if (!d || !d.t_s || !d.t_s.length) {
      emptyCanvas("rw-best", "No best flight saved yet. The trainer saves the highest-return eval flight of each stage as it improves (every 50k steps).");
      cap.innerHTML = ""; lg.innerHTML = ""; return;
    }
    const m = d.meta || {}, t = d.t_s, n = t.length;
    const ids = termOrder().filter((id) => d.terms[id]).concat(Object.keys(d.terms).filter((id) => !termOrder().includes(id)));
    // per-tick positive / negative stack heights, for the clipped y-range
    const pos = new Array(n).fill(0), neg = new Array(n).fill(0);
    ids.forEach((id) => d.terms[id].forEach((v, i) => { if (v > 0) pos[i] += v; else neg[i] += v; }));
    const q = (arr, p) => { const s = [...arr].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))] : 0; };
    const body = n > 3 ? [...Array(n - 1).keys()] : [...Array(n).keys()];        // the final tick carries the terminal spike
    const yMax = Math.max(1e-6, q(body.map((i) => pos[i]), 0.995)) * 1.35, yMin = Math.min(-1e-6, q(body.map((i) => neg[i]), 0.005)) * 1.35;
    const spikes = [];
    for (let i = 0; i < n; i++) if (B.clip && (pos[i] > yMax || neg[i] < yMin)) spikes.push(i);
    const datasets = ids.map((id) => ({
      label: id, data: d.terms[id].map((v) => (v ? v : null)), backgroundColor: termColor(id), borderWidth: 0, borderRadius: 0,
      borderSkipped: false, barPercentage: 1, categoryPercentage: 1, stack: "s",
    }));
    const xLab = t.map((v) => v);
    const spikeLabels = {
      id: "rwSpikes",
      afterDatasetsDraw(chart) {
        const g = chart.ctx, { top, bottom } = chart.chartArea;
        spikes.forEach((i) => {
          const x = chart.scales.x.getPixelForValue(i);
          const up = pos[i] > yMax, val = up ? pos[i] : neg[i];
          const terms = ids.filter((id) => Math.abs(d.terms[id][i] || 0) > 1e-9).sort((a, b) => Math.abs(d.terms[b][i]) - Math.abs(d.terms[a][i]));
          g.save(); g.fillStyle = C.css("--text-primary"); g.font = "11px Geist Mono, monospace"; g.textAlign = "right";
          g.fillText(`${up ? "▲" : "▼"} ${val >= 0 ? "+" : ""}${F.num(val, 2)} at t=${F.num(t[i], 1)} s (${terms[0] || ""}) · clipped`, x - 4, up ? top + 12 : bottom - 6);
          g.restore();
        });
      },
    };
    const hoverLine = {
      id: "rwBestHover",
      afterDatasetsDraw(chart) {
        const a = chart.tooltip && chart.tooltip.getActiveElements(); if (!a || !a.length) return;
        const x = chart.scales.x.getPixelForValue(a[0].index), { top, bottom } = chart.chartArea, g = chart.ctx;
        g.save(); g.strokeStyle = "rgba(255,255,255,.35)"; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(x, top); g.lineTo(x, bottom); g.stroke(); g.restore();
      },
    };
    const replayBand = d.replay_until != null ? [{ x0: 0, x1: Math.max(0, t.findIndex((v) => v > d.replay_until)), label: "crew replay" }] : [];
    const cv = showCanvas("rw-best");
    const old = window.Chart && window.Chart.getChart(cv); if (old) old.destroy();
    if (!window.Chart) return;
    new window.Chart(cv, {
      type: "bar", data: { labels: xLab, datasets }, plugins: [spikeLabels, hoverLine],
      options: {
        animation: false,
        plugins: { bands: { items: replayBand }, thresholds: { lines: [{ y: 0, color: "rgba(255,255,255,.25)" }] },
          tooltip: { enabled: false, external: (ctx) => termsTooltip(ctx, (i) => termsTooltipHtml(`t = ${F.num(t[i], 1)} s after strike · tick ${i * (d.stride || 1)}`,
            ids.map((id) => ({ id, v: d.terms[id][i] || 0 })))) } },
        scales: {
          x: { stacked: true, grid: { display: false }, title: { display: true, text: "seconds after bird strike", color: C.css("--text-muted") },
            ticks: { autoSkip: true, maxTicksLimit: 10, maxRotation: 0, callback: (v, i) => F.num(t[i], 0) } },
          y: { stacked: true, ...(B.clip ? { min: yMin, max: yMax } : {}), title: { display: true, text: "reward per tick", color: C.css("--text-muted") }, ticks: { maxTicksLimit: 6 } },
        },
      },
    });
    App.legend(lg, ids.map((id) => ({ label: id, color: termColor(id), key: id })), (k, off) => {
      const ch = window.Chart.getChart(cv); const i = ids.indexOf(k); if (ch && i >= 0) { ch.setDatasetVisibility(i, !off); ch.update("none"); }
    });
    const st = App.stageMeta[m.stage] || {};
    const fresh = B.newAt && Date.now() - B.newAt < 15000 && B.prevReturn != null;
    cap.innerHTML = `<span>return <b>${F.num(m.return, 3)}</b>${m.previous_best_return != null ? ` <span class="muted">(previous best ${F.num(m.previous_best_return, 3)})</span>` : ""}${fresh ? ` <span class="new">new best</span>` : ""}</span>` +
      `<span>outcome <b>${esc(m.outcome || "—")}</b>${m.reason ? ` <span class="muted mono">${esc(m.reason)}</span>` : ""}</span>` +
      `<span>flight <b>${F.num(m.length_s, 1)} s</b></span>` +
      `<span>at <b>${F.steps(m.timesteps)}</b> total · <b>${F.steps(m.stage_steps)}</b> into S${st.n || "?"} ${esc(st.label || m.stage)}</span>` +
      `<span>best since <b>${F.ago(m.updated)}</b></span>` +
      `<span class="muted">seed ${esc(m.seed)} · ${F.int(d.n_ticks)} ticks${d.stride > 1 ? ` (every ${d.stride}th shown)` : ""}</span>`;
  }

  async function refresh() {
    if (!S.el || !S.state) return;
    const src = sourceList(S.state).find((s) => s.key === S.src);
    const n = src ? src.n : 0;
    let lines = [];
    if (n > 0) { try { lines = await metricsFor(S.src, n); } catch (e) { lines = (S.cache[S.src] || {}).lines || []; } }
    const sig = `${S.src}|${n}|${S.group}|${!!S.spec}`;
    if (sig === S.sig) return;
    S.sig = sig;
    renderTells(lines);
    renderCharts(lines);
  }

  // ---------------------------------------------------------------- hacking tells
  function renderTells(lines) {
    const box = S.el.querySelector("#rw-tells");
    if (!lines.length) {
      box.innerHTML = `<div class="tell" style="grid-column:1/-1"><div class="label">No reward data for this source yet</div><div class="sub">The trainer writes one metrics line per eval (every 50k steps, about a minute).</div></div>`;
      return;
    }
    const last = lines[lines.length - 1], terms = last.reward_terms || {};
    const tot = Object.values(terms).reduce((a, v) => a + Math.abs(v || 0), 0);
    const [topK, topV] = Object.entries(terms).reduce((b, kv) => Math.abs(kv[1] || 0) > Math.abs(b[1] || 0) ? kv : b, ["—", 0]);
    const share = tot ? Math.abs(topV) / tot : 0;
    const shareLvl = share >= 0.8 ? "bad" : share >= 0.6 ? "warn" : "ok";

    const Tnom = (((S.spec || {}).parameters || {}).T_nom_s || {}).value || 211.6;
    const per = ((last.eval || {}).per_seed) || [];
    const len = per.length ? per.reduce((a, e) => a + (e.length_s || 0), 0) / per.length : null;
    const lenRatio = len != null ? len / Tnom : null;
    const lenLvl = lenRatio == null ? "" : lenRatio < 0.25 ? "bad" : lenRatio < 0.6 ? "warn" : "ok";
    const reasons = [...new Set(per.map((e) => e.reason).filter(Boolean))];

    const oc = last.outcomes || {}, nEp = Object.values(oc).reduce((a, b) => a + b, 0) || 1;
    const crash = (oc.crash || 0) / nEp, succ = (oc.success || 0) / nEp;
    // return trend inside the current stage
    const stageLines = lines.filter((m) => m.stage === last.stage && m.ep_reward_mean != null);
    const r0 = stageLines.length ? stageLines[0].ep_reward_mean : null, r1 = last.ep_reward_mean;
    const rising = r0 != null && r1 != null && r1 - r0 > Math.max(0.02, Math.abs(r0) * 0.02);
    const hackLvl = crash >= 0.95 && rising ? "bad" : crash >= 0.95 && last.stage !== "control" ? "warn" : "ok";

    const events = watchdogEvents();
    const anomalies = events.filter((e) => e.type === "anomaly");

    const tell = (lvl, label, value, sub) => `<div class="tell ${sevCls(lvl)}"><div class="label">${label}</div><div class="value">${value}</div><div class="sub">${sub}</div></div>`;
    box.innerHTML = [
      tell(shareLvl, "Largest single term", `${F.pct(share)}`,
        `<span class="mono">${esc(topK)}</span> · ${shareLvl === "bad" ? "above the Watchdog's 80% line" : shareLvl === "warn" ? "approaching 80%" : "balanced"}`),
      tell(lenLvl, "Eval flight length", len != null ? `${F.num(len, 1)} s` : "—",
        `vs ${F.num(Tnom, 0)} s strike-to-touchdown${len != null ? ` · ${F.pct(lenRatio)}` : ""}${reasons.length ? ` · ends: <span class="mono">${esc(reasons.join(", "))}</span>` : ""}`),
      tell(hackLvl, "Return vs outcomes", `${F.pct(crash)} crash`,
        `${succ ? `${F.pct(succ)} success · ` : ""}return ${r0 != null ? F.num(r0, 2) : "—"} → ${F.num(r1, 2)} in ${esc((App.stageMeta[last.stage] || {}).label || last.stage)}${hackLvl === "bad" ? " · return rising while every episode crashes" : ""}`),
      tell(anomalies.length ? "bad" : "ok", "Watchdog", anomalies.length ? `${anomalies.length} anomal${anomalies.length > 1 ? "ies" : "y"}` : "quiet",
        anomalies.length ? anomalies.slice(-2).map((a) => `<span class="mono">${esc(a.kind)}</span> @ ${F.steps(a.timesteps)}: ${esc(a.msg)}`).join("<br>") : `${events.length} milestone${events.length === 1 ? "" : "s"}, no anomalies for this source`),
    ].join("");
  }

  function watchdogEvents() {
    const runs = (S.state && S.state.runs) || [];
    if (S.src === "_shared") {
      // the shared stages are logged by whichever run trained them
      return runs.filter((r) => (r.stages_seen || []).some((s) => s === "control" || s === "energy")).flatMap((r) => r.events || []);
    }
    const r = runs.find((x) => x.run_id === S.src);
    return (r && r.events) || [];
  }

  // ---------------------------------------------------------------- training charts
  function emptyCanvas(id, msg) {
    const cv = S.el.querySelector(`#${id}`);
    const ch = window.Chart && window.Chart.getChart(cv);
    if (ch) ch.destroy();
    const box = cv.parentElement;
    let em = box.querySelector(".empty");
    if (!em) { em = App.el(`<div class="empty"></div>`); box.appendChild(em); }
    em.textContent = msg; cv.style.display = "none";
  }
  function showCanvas(id) {
    const cv = S.el.querySelector(`#${id}`); cv.style.display = "";
    const em = cv.parentElement.querySelector(".empty"); if (em) em.remove();
    return cv;
  }

  function renderCharts(lines) {
    const ids = ["rw-decomp", "rw-net", "rw-share", "rw-outc"];
    if (!lines.length) {
      ids.forEach((id) => emptyCanvas(id, "Waiting for the first eval of this source"));
      ["#rw-decomp-lg", "#rw-outc-lg", "#rw-net-mini", "#rw-share-flag"].forEach((s) => { S.el.querySelector(s).innerHTML = ""; });
      return;
    }
    const surface = C.css("--surface-1");
    const defs = seriesDefs(lines);
    const bins = binLines(lines);
    const labels = bins.map((b) => F.steps(b.last.timesteps));
    const bandItems = stageBands(bins);
    const binVal = (b, def) => meanOf(b.items, (m) => def.ids.reduce((a, id) => a + ((m.reward_terms || {})[id] || 0), 0));
    const titleCb = (items) => {
      const b = bins[items[0].dataIndex]; const st = App.stageMeta[b.last.stage] || {};
      return `${F.int(b.last.timesteps)} steps · S${st.n || "?"} ${st.label || b.last.stage}${b.items.length > 1 ? ` · mean of ${b.items.length} evals` : ""}`;
    };
    const baseOpts = (yExtra = {}) => ({
      plugins: { bands: { items: bandItems }, tooltip: { callbacks: { title: titleCb } } },
      scales: { x: { stacked: true, ticks: xTicks, grid: { display: false } }, y: { stacked: true, ...yExtra } },
    });

    // 1) decomposition (diverging stacked bars)
    const decompDs = defs.map((d) => ({
      label: d.label, data: bins.map((b) => { const v = binVal(b, d); return v ? v : null; }),
      backgroundColor: d.color, borderColor: surface, borderWidth: 1, borderSkipped: false, borderRadius: 0,
      barPercentage: 1, categoryPercentage: 0.92, tooltipFormat: (v) => (v >= 0 ? "+" : "") + F.num(v, 3),
    }));
    const decompOpts = baseOpts({ title: { display: true, text: "reward / episode", color: C.css("--text-muted") } });
    const allIds = [...new Set(lines.flatMap((m) => Object.keys(m.reward_terms || {})))];
    decompOpts.plugins.tooltip = { enabled: false, external: (ctx) => termsTooltip(ctx, (i) => {
      const b = bins[i]; if (!b) return null;
      const rows = allIds.map((id) => ({ id, v: meanOf(b.items, (m) => (m.reward_terms || {})[id] || 0) || 0 }));
      const net = meanOf(b.items, (m) => m.ep_reward_mean);
      return termsTooltipHtml(titleCb([{ dataIndex: i }]), rows,
        `<div class="more">per-episode window mean · net return (logged) ${F.num(net, 3)}</div>`);
    }) };
    App.chart(showCanvas("rw-decomp"), { type: "bar", data: { labels, datasets: decompDs }, options: decompOpts });
    App.legend(S.el.querySelector("#rw-decomp-lg"), defs.map((d) => ({ label: d.label, color: d.color, key: d.key })), (k, off) => {
      const ch = window.Chart.getChart(S.el.querySelector("#rw-decomp"));
      const i = defs.findIndex((d) => d.key === k); if (ch && i >= 0) { ch.setDatasetVisibility(i, !off); ch.update("none"); }
    });

    // 2) net return
    const net = bins.map((b) => meanOf(b.items, (m) => m.ep_reward_mean));
    const ink = C.css("--text-primary");
    App.chart(showCanvas("rw-net"), {
      type: "line",
      data: { labels, datasets: [{ label: "net return", data: net, borderColor: C.css("--series-1"), backgroundColor: C.alpha(C.css("--series-1"), 0.12), fill: "origin", spanGaps: true, tooltipFormat: (v) => F.num(v, 3) }] },
      options: { plugins: { bands: { items: bandItems.map((b) => ({ ...b, x0: Math.max(b.x0, 0), x1: Math.min(b.x1, bins.length - 1) })) }, thresholds: { lines: [{ y: 0, color: "rgba(255,255,255,.22)" }] }, tooltip: { callbacks: { title: titleCb } } },
        scales: { x: { ticks: xTicks, grid: { display: false } }, y: { ticks: { maxTicksLimit: 4 } } } },
    });
    const first = lines.find((m) => m.ep_reward_mean != null), lastL = lines[lines.length - 1];
    S.el.querySelector("#rw-net-mini").innerHTML =
      `<span>latest <b>${F.num(lastL.ep_reward_mean, 3)}</b></span><span>first <b>${F.num(first && first.ep_reward_mean, 3)}</b></span>` +
      `<span>evals <b>${lines.length}</b></span><span class="note">Per-episode return spread isn't logged, only window means.</span>`;
    void ink;

    // 3) share of |reward| (100% stacked)
    const shareDs = defs.map((d) => ({
      label: d.label,
      data: bins.map((b) => meanOf(b.items, (m) => {
        const t = m.reward_terms || {}; const tot = Object.values(t).reduce((a, v) => a + Math.abs(v || 0), 0);
        return tot ? d.ids.reduce((a, id) => a + Math.abs(t[id] || 0), 0) / tot : null;
      })),
      backgroundColor: d.color, borderColor: surface, borderWidth: 1, borderSkipped: false, borderRadius: 0,
      barPercentage: 1, categoryPercentage: 0.92, tooltipFormat: (v) => F.pct(v, 1),
    }));
    const shareOpts = baseOpts({ min: 0, max: 1, ticks: { callback: (v) => F.pct(v), maxTicksLimit: 5 } });
    shareOpts.plugins.thresholds = { lines: [{ y: 0.8, label: "Watchdog 80%", color: C.alpha(C.css("--warning"), 0.85) }] };
    App.chart(showCanvas("rw-share"), { type: "bar", data: { labels, datasets: shareDs }, options: shareOpts });
    // flag per individual term (that's what the Watchdog checks), over every eval
    const over = [];
    lines.forEach((m) => {
      const t = m.reward_terms || {}; const tot = Object.values(t).reduce((a, v) => a + Math.abs(v || 0), 0); if (!tot) return;
      Object.entries(t).forEach(([k, v]) => { if (Math.abs(v || 0) / tot > 0.8) over.push({ k, s: Math.abs(v) / tot, m }); });
    });
    const flagEl = S.el.querySelector("#rw-share-flag");
    if (!over.length) flagEl.innerHTML = `${sev("ok", "clear")} No single term has exceeded 80% of |reward| for this source.`;
    else {
      const byTerm = {};
      over.forEach((o) => { (byTerm[o.k] = byTerm[o.k] || []).push(o); });
      flagEl.innerHTML = Object.entries(byTerm).map(([k, os]) => {
        const peak = os.reduce((a, o) => (o.s > a.s ? o : a));
        const stages = [...new Set(os.map((o) => (App.stageMeta[o.m.stage] || {}).label || o.m.stage))].join(", ");
        return `${sev("bad", "above 80%")} <span class="mono">${esc(k)}</span> exceeded the line in ${os.length} of ${lines.length} evals (peak ${F.pct(peak.s)}, ${esc(stages)}).`;
      }).join("<br>");
    }

    // 4) outcome mix
    const outDs = OUTCOMES.map(([o, tok]) => ({
      label: o.replace("_", " "),
      data: bins.map((b) => meanOf(b.items, (m) => { const oc = m.outcomes || {}; const n = Object.values(oc).reduce((a, x) => a + x, 0); return n ? (oc[o] || 0) / n : null; })),
      backgroundColor: C.css(tok), borderColor: surface, borderWidth: 1, borderSkipped: false, borderRadius: 0,
      barPercentage: 1, categoryPercentage: 0.92, tooltipFormat: (v) => F.pct(v, 0),
    }));
    App.chart(showCanvas("rw-outc"), { type: "bar", data: { labels, datasets: outDs }, options: baseOpts({ min: 0, max: 1, ticks: { callback: (v) => F.pct(v), maxTicksLimit: 3 } }) });
    App.legend(S.el.querySelector("#rw-outc-lg"), OUTCOMES.map(([o, tok, icon]) => ({ label: `${icon} ${o.replace("_", " ")}`, color: C.css(tok), key: o })));
  }

  // ---------------------------------------------------------------- flight (within-episode decomposition)
  function fillFlights() {
    const sel = S.el.querySelector("#rw-flight");
    const idx = (S.idx || []).filter((e) => e.seeds && e.seeds.length);
    if (!idx.length) { sel.innerHTML = `<option>No eval flights yet</option>`; sel.disabled = true; S.el.querySelector("#rw-seed").innerHTML = ""; S.flight = null; return; }
    sel.disabled = false;
    const stageN = (s) => (s === "final" ? 9 : (App.stageMeta[s] || {}).n || 0);
    const label = (e) => {
      const who = e.src === "_shared" ? "Shared" : App.cellLabel(((S.state && S.state.runs) || []).find((r) => r.run_id === e.src) || { variant: e.src, fairness: "" });
      return `${who} · ${e.stage === "final" ? "final policy" : `end of S${stageN(e.stage)} ${(App.stageMeta[e.stage] || {}).label || e.stage}`}`;
    };
    if (!S.flightPinned || !S.flight || !idx.some((e) => e.src === S.flight.src && e.stage === S.flight.stage)) {
      // prefer the newest flight of the selected source; else the latest stage anywhere
      const mine = idx.filter((e) => e.src === S.src).sort((a, b) => stageN(b.stage) - stageN(a.stage));
      const pick = mine[0] || [...idx].sort((a, b) => stageN(b.stage) - stageN(a.stage))[0];
      S.flight = { src: pick.src, stage: pick.stage, seed: null };
    }
    sel.innerHTML = idx.map((e) => `<option value="${esc(e.src)}|${esc(e.stage)}" ${S.flight.src === e.src && S.flight.stage === e.stage ? "selected" : ""}>${esc(label(e))}</option>`).join("");
    fillSeeds();
  }
  function fillSeeds() {
    const e = (S.idx || []).find((x) => S.flight && x.src === S.flight.src && x.stage === S.flight.stage);
    const sel = S.el.querySelector("#rw-seed");
    if (!e) { sel.innerHTML = ""; return; }
    if (S.flight.seed == null || !e.seeds.includes(S.flight.seed)) S.flight.seed = e.seeds[0];
    sel.innerHTML = e.seeds.map((s) => `<option value="${s}" ${s === S.flight.seed ? "selected" : ""}>seed ${s}</option>`).join("");
  }

  async function renderFlight() {
    if (!S.el) return;
    const lgEl = S.el.querySelector("#rw-flight-lg"), mini = S.el.querySelector("#rw-flight-mini");
    if (!S.flight || S.flight.seed == null) { emptyCanvas("rw-flightc", "No eval flight recorded yet. Each stage end records 5 eval flights."); lgEl.innerHTML = ""; mini.innerHTML = ""; return; }
    const key = `${S.flight.src}|${S.flight.stage}|${S.flight.seed}`;
    let tr = S.trajCache[key];
    if (!tr) {
      try { tr = await App.api(`/api/traj?src=${encodeURIComponent(S.flight.src)}&stage=${encodeURIComponent(S.flight.stage)}&seed=${S.flight.seed}`); S.trajCache[key] = tr; }
      catch (e) { emptyCanvas("rw-flightc", "Could not load this flight"); return; }
    }
    const c = tr.columns || {}, t = c.t_s || [], phase = c.phase || [], n = t.length;
    const rcols = Object.keys(c).filter((k) => k.startsWith("r_"));
    if (!n || !rcols.length) { emptyCanvas("rw-flightc", "This flight has no per-term reward columns"); return; }
    // series = current grouping, over the terms present in this flight
    const present = new Set(rcols.map((k) => k.slice(2)).filter((id) => (c["r_" + id] || []).some((v) => v)));
    const pseudo = [{ reward_terms: Object.fromEntries([...present].map((id) => [id, 1])) }];
    const defs = seriesDefs(pseudo);
    const step = Math.max(1, Math.ceil(n / 700));
    const cum = defs.map(() => 0), data = defs.map(() => []), total = [];
    let tot = 0, firstAgent = null, lastReplay = null, contact = null;
    const agl = c.alt_agl_ft || [];
    for (let i = 0; i < n; i++) {
      if (phase[i] === "replay") { lastReplay = t[i]; continue; }
      if (firstAgent == null) firstAgent = t[i];
      defs.forEach((d, j) => { d.ids.forEach((id) => { cum[j] += (c["r_" + id] || [])[i] || 0; }); });
      tot += c.reward ? (c.reward[i] || 0) : 0;
      if (contact == null && agl[i] != null && agl[i] <= 5 && i > 0) contact = t[i];
      if (i % step === 0 || i === n - 1) { defs.forEach((d, j) => data[j].push({ x: t[i], y: cum[j] })); total.push({ x: t[i], y: tot }); }
    }
    const datasets = defs.map((d, j) => ({ label: d.label, data: data[j], borderColor: d.color, backgroundColor: d.color, tension: 0, tooltipFormat: (v) => (v >= 0 ? "+" : "") + F.num(v, 3) }));
    datasets.push({ label: "net", data: total, borderColor: C.css("--text-secondary"), borderDash: [4, 4], borderWidth: 1.5, tension: 0, tooltipFormat: (v) => F.num(v, 3) });
    const items = [];
    if (lastReplay != null) items.push({ x0: t[0], x1: lastReplay, label: "crew replay" });
    if (firstAgent != null) items.push({ x0: firstAgent, x1: t[n - 1], label: "Chip flying" });
    const contactLine = {
      id: "rwContact",
      afterDatasetsDraw(chart) {
        if (contact == null) return;
        const x = chart.scales.x.getPixelForValue(contact), { top, bottom } = chart.chartArea, g = chart.ctx;
        g.save(); g.strokeStyle = C.alpha(C.css("--critical"), 0.8); g.setLineDash([2, 3]); g.beginPath(); g.moveTo(x, top); g.lineTo(x, bottom); g.stroke();
        g.fillStyle = C.css("--text-secondary"); g.font = "11px Geist Mono, monospace"; g.textAlign = "right"; g.fillText("contact", x - 4, bottom - 6); g.restore();
      },
    };
    const cv = showCanvas("rw-flightc");
    const old = window.Chart && window.Chart.getChart(cv); if (old) old.destroy();   // plugin differs per flight
    if (!window.Chart) return;
    new window.Chart(cv, {
      type: "line", data: { datasets }, plugins: [contactLine],
      options: {
        parsing: true, plugins: { bands: { items }, thresholds: { lines: [{ y: 0, color: "rgba(255,255,255,.2)" }] },
          tooltip: { callbacks: { title: (it) => `t = ${F.num(it[0].parsed.x, 1)} s after strike` } } },
        scales: { x: { type: "linear", min: t[0], max: t[n - 1], title: { display: true, text: "seconds after bird strike", color: C.css("--text-muted") }, ticks: { maxTicksLimit: 8 }, grid: { display: false } },
          y: { title: { display: true, text: "cumulative reward", color: C.css("--text-muted") }, ticks: { maxTicksLimit: 5 } } },
      },
    });
    App.legend(lgEl, [...defs.map((d) => ({ label: d.label, color: d.color, key: d.key })), { label: "net", color: C.css("--text-secondary"), dash: true, key: "net" }], (k, off) => {
      const ch = window.Chart.getChart(cv); const i = k === "net" ? datasets.length - 1 : defs.findIndex((d) => d.key === k);
      if (ch && i >= 0) { ch.setDatasetVisibility(i, !off); ch.update("none"); }
    });
    // terminal jump share: how much of the return arrives on the final step
    const lastIdx = n - 1, lastR = c.reward ? c.reward[lastIdx] || 0 : 0;
    const flightLen = firstAgent != null ? t[n - 1] - firstAgent : null;
    mini.innerHTML = `<span>agent flight <b>${F.num(flightLen, 1)} s</b></span><span>end <b>t = ${F.num(t[n - 1], 1)} s</b></span>` +
      `<span>net return <b>${F.num(tot, 3)}</b></span><span>paid on the final step <b>${F.num(lastR, 3)}</b>${tot ? ` (${F.pct(Math.abs(lastR) / (Math.abs(tot) || 1))} of |net|)` : ""}</span>`;
  }

  // ---------------------------------------------------------------- spec explorer
  let tipEl = null;
  function tip(html, ev) {
    if (!tipEl) { tipEl = document.createElement("div"); tipEl.className = "rw-tip"; document.body.appendChild(tipEl); }
    if (!html) { tipEl.style.display = "none"; return; }
    tipEl.innerHTML = html; tipEl.style.display = "block";
    let x = ev.clientX + 14, y = ev.clientY + 14;
    if (x + tipEl.offsetWidth > window.innerWidth - 8) x = ev.clientX - tipEl.offsetWidth - 14;
    if (y + tipEl.offsetHeight > window.innerHeight - 8) y = ev.clientY - tipEl.offsetHeight - 14;
    tipEl.style.left = `${Math.max(8, x)}px`; tipEl.style.top = `${Math.max(8, y)}px`;
  }

  function renderSpec() {
    const sp = S.spec; if (!sp || !S.el) return;
    const stages = sp.stages || [];
    const maxW = Math.max(1e-9, ...stages.flatMap((s) => Object.values(s.active_weights || {}).map((w) => Math.abs(w))),
      ...stages.flatMap((s) => [Math.abs((s.terminals || {}).W_T || 0), Math.abs((s.terminals || {}).W_Q || 0)]));
    const neg = C.css("--series-8"), pos = C.css("--series-1");
    const cell = (w, tid, st) => {
      if (w == null) return `<td class="w zero">·</td>`;
      if (w === 0) return `<td class="w zero" data-t="${esc(tid)}" data-s="${esc(st)}">0</td>`;
      const a = 0.12 + 0.55 * Math.sqrt(Math.abs(w) / maxW);
      return `<td class="w" data-t="${esc(tid)}" data-s="${esc(st)}" style="background:${C.alpha(w < 0 ? neg : pos, a)}">${w > 0 ? "+" : ""}${F.num(w, Math.abs(w) < 0.1 ? 2 : 1)}</td>`;
    };
    const head = `<thead><tr><th>term</th><th>unit</th>${stages.map((s) => `<th class="st">S${s.order} ${esc((App.stageMeta[s.name] || {}).label || s.name)}${s.shared ? ' <span class="muted">· shared</span>' : ""}</th>`).join("")}</tr></thead>`;
    const ids = Object.keys(sp.terms || {});
    const rowsByType = TYPES.filter((t) => t !== "outcome").map((t) => {
      const r = ids.filter((id) => (sp.terms[id].type || "penalty") === t);
      if (!r.length) return "";
      return `<tr class="grp"><td colspan="${stages.length + 2}">${esc(TYPE_LABEL[t])}</td></tr>` + r.map((id) => {
        const d = sp.terms[id];
        return `<tr><td class="tn mono"><span class="ttype" style="background:${C.term(t)}"></span>${esc(id)}${d.applies_to ? ` <span class="muted">(${esc(d.applies_to.join(", "))})</span>` : ""}</td><td class="muted">${esc(d.unit || "")}</td>${stages.map((s) => cell((s.active_weights || {})[id] ?? null, id, s.name)).join("")}</tr>`;
      }).join("");
    }).join("");
    const term = (k, label) => `<tr><td class="tn mono"><span class="ttype" style="background:${C.term("outcome")}"></span>${label}</td><td class="muted">outcome</td>${stages.map((s) => cell(((s.terminals || {})[k]) ?? null, k, s.name)).join("")}</tr>`;
    const outcomeRows = `<tr class="grp"><td colspan="${stages.length + 2}">${esc(TYPE_LABEL.outcome)}</td></tr>` + term("W_T", "W_T · outcome score") + term("W_Q", "W_Q · touchdown quality q");
    const chapters = `<tr class="sep"><td colspan="2" class="muted">story chapter</td>${stages.map((s) => `<td class="w" style="font-family:var(--font);font-size:12px;color:var(--text-secondary);white-space:normal">${esc(s.chapter || "")}</td>`).join("")}</tr>`;
    const tbl = S.el.querySelector("#rw-spec");
    tbl.innerHTML = head + `<tbody>${rowsByType}${outcomeRows}${chapters}</tbody>`;
    tbl.querySelectorAll("td.w[data-t]").forEach((td) => {
      td.addEventListener("mousemove", (ev) => {
        const id = td.dataset.t, st = td.dataset.s, d = (sp.terms || {})[id];
        const stg = stages.find((s) => s.name === st) || {};
        const w = id === "W_T" || id === "W_Q" ? (stg.terminals || {})[id] : (stg.active_weights || {})[id];
        const body = d ? `<div class="f">${esc(d.formula || "")}</div>${d.active_when && d.active_when !== "True" ? `<div>active when <span class="mono">${esc(d.active_when)}</span></div>` : ""}<div>${esc(d.why || "")}</div>`
          : id === "W_T" ? `<div>Multiplies the variant's outcome score (1.0 success, ≤0.9 overrun, ≤0.4 hard landing, 0 crash / ditched_instead) on the final step.</div>`
            : `<div>Multiplies the touchdown quality q ∈ [0,1], paid only on a success.</div>`;
        tip(`<div class="h">${esc(id)} · ${esc((App.stageMeta[st] || {}).label || st)} · w = ${w > 0 ? "+" : ""}${F.num(w, 3)}</div><div class="muted">${esc((d && d.type) || "outcome")}${d && d.origin ? ` · introduced in ${esc(d.origin)}` : ""}</div>${body}`, ev);
      });
      td.addEventListener("mouseleave", () => tip(null));
    });

    // outcome scores per variant
    const vNames = { hudson: "Hudson", lga: "LaGuardia", teb: "Teterboro" };
    S.el.querySelector("#rw-outcomes").innerHTML = Object.entries(sp.variants || {}).map(([v, vd]) => `
      <div class="card" style="background:var(--surface-2)">
        <div class="card-head"><div class="card-title"><span class="ttype" style="background:${C.variant(v)}"></span>${esc(vNames[v] || v)}</div></div>
        <table class="t"><tbody>${OUTCOMES.filter(([o]) => (vd.outcomes || {})[o]).map(([o, tok, icon]) => {
          const od = vd.outcomes[o];
          return `<tr><td><span style="color:${C.css(tok)}">${icon}</span> ${esc(o.replace("_", " "))}</td><td><div class="formula">${esc(od.score)}</div><div class="note">${esc(od.condition || "")}</div></td></tr>`;
        }).join("")}</tbody></table>
      </div>`).join("") || `<div class="empty">No variant outcomes in the spec</div>`;

    S.el.querySelector("#rw-inv").innerHTML = (sp.invariants || []).map((s) => `<li>${esc(s)}</li>`).join("") || `<li>None listed</li>`;
  }

  App.register({ id: "reward", label: "Reward", order: 2, mount, update });
})();
