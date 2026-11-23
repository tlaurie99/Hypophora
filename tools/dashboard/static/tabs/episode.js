/* Episode tab: the story, the real flight, the experiment design, the curriculum and the sources.
 * Everything comes from /api/scenario, /api/variants, /api/reward_spec, /api/docs and the brief; nothing is invented.
 * All file text is data: it goes through App.fmt.esc before it reaches the DOM. */
(function () {
  const E = (s) => App.fmt.esc(s);
  const STYLE = `
  #view-episode .hero { position: relative; overflow: hidden; padding: 28px 28px 24px; margin-top: 16px;
    border: 1px solid var(--border); border-radius: var(--radius); background:
    radial-gradient(700px 260px at 0% 0%, rgba(57,135,229,.16), transparent 70%),
    radial-gradient(600px 240px at 100% 100%, rgba(25,158,112,.10), transparent 70%), var(--surface-1); }
  #view-episode .eyebrow { font-family: var(--mono); font-size: 11px; letter-spacing: .08em; text-transform: uppercase; color: var(--text-muted); }
  #view-episode .hero h1 { font-size: clamp(24px, 3.4vw, 38px); letter-spacing: -0.035em; line-height: 1.1; margin: 8px 0 12px; max-width: 900px; }
  #view-episode .hero p { color: var(--text-secondary); max-width: 820px; margin: 0; font-size: 15px; }
  #view-episode .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 22px; }
  #view-episode .stat { background: rgba(0,0,0,.35); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  #view-episode .stat .v { font-size: 22px; font-weight: 600; letter-spacing: -0.02em; }
  #view-episode .stat .v small { font-size: 13px; color: var(--text-muted); font-weight: 500; margin-left: 2px; }
  #view-episode .stat .l { font-size: 12px; color: var(--text-secondary); }
  #view-episode .stat .s { font-size: 11px; color: var(--text-muted); margin-top: 2px; }
  /* timeline */
  #view-episode .tl { position: relative; padding: 8px 4px 4px; }
  #view-episode .tl-axis { position: relative; height: 54px; margin: 0 8px; }
  #view-episode .tl-line { position: absolute; left: 0; right: 0; top: 26px; height: 2px; border-radius: 2px;
    background: linear-gradient(90deg, var(--series-1), var(--series-7) 55%, var(--series-3)); opacity: .8; }
  #view-episode .tl-delay { position: absolute; top: 18px; height: 18px; border-radius: 4px; background: rgba(201,133,0,.16);
    border: 1px dashed rgba(201,133,0,.55); }
  #view-episode .tl-delay span { position: absolute; top: -17px; left: 0; font-size: 10px; font-family: var(--mono); color: #c9a24a; white-space: nowrap; }
  #view-episode .tl-dot { position: absolute; top: 20px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%; cursor: pointer;
    background: var(--surface-1); border: 2px solid var(--series-1); transition: transform .12s; }
  #view-episode .tl-dot:hover, #view-episode .tl-dot.on { transform: scale(1.35); box-shadow: 0 0 0 4px rgba(57,135,229,.18); }
  #view-episode .tl-dot.key { border-color: var(--series-3); background: var(--series-3); }
  #view-episode .tl-ticks { position: relative; height: 16px; margin: 0 8px; font-family: var(--mono); font-size: 10px; color: var(--text-muted); }
  #view-episode .tl-ticks span { position: absolute; transform: translateX(-50%); }
  #view-episode .tl-list { display: grid; gap: 2px; margin-top: 14px; max-height: 330px; overflow: auto; }
  #view-episode .tl-row { display: grid; grid-template-columns: 70px 88px 1fr; gap: 10px; padding: 6px 8px; border-radius: 8px; font-size: 13px; cursor: default; }
  #view-episode .tl-row:hover, #view-episode .tl-row.on { background: var(--surface-2); }
  #view-episode .tl-row .t { font-family: var(--mono); color: var(--text-primary); }
  #view-episode .tl-row .c { font-family: var(--mono); color: var(--text-muted); font-size: 12px; }
  #view-episode .tl-row .e { color: var(--text-secondary); }
  /* matrix */
  #view-episode .matrix { display: grid; grid-template-columns: 150px repeat(2, minmax(0, 1fr)); gap: 8px; }
  #view-episode .matrix .h { font-size: 12px; color: var(--text-secondary); padding: 6px 4px; }
  #view-episode .matrix .h b { color: var(--text-primary); font-weight: 600; display: block; font-size: 13px; }
  #view-episode .cell { border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; background: var(--surface-2); font-size: 12px; color: var(--text-secondary); }
  #view-episode .cell .id { font-family: var(--mono); font-size: 11px; color: var(--text-muted); }
  #view-episode .vname { display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: 13px; color: var(--text-primary); }
  #view-episode .vname i { width: 10px; height: 10px; border-radius: 3px; display: inline-block; flex: none; }
  #view-episode .vdesc { font-size: 12px; color: var(--text-muted); margin-top: 2px; }
  #view-episode .crit { display: grid; grid-template-columns: auto 1fr; gap: 4px 12px; font-size: 13px; }
  #view-episode .crit dt { color: var(--text-muted); } #view-episode .crit dd { margin: 0; font-family: var(--mono); color: var(--text-primary); }
  #view-episode .finding { padding: 10px 0; border-bottom: 1px solid var(--border); }
  #view-episode .finding:last-child { border-bottom: 0; }
  #view-episode .finding .k { font-family: var(--mono); font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: .05em; }
  #view-episode .finding .v { font-size: 13px; color: var(--text-secondary); margin-top: 2px; }
  #view-episode .callout { border-left: 2px solid var(--warning); background: rgba(250,178,25,.06); padding: 8px 12px; border-radius: 0 8px 8px 0;
    font-size: 13px; color: var(--text-secondary); margin-top: 10px; }
  /* stage cards */
  #view-episode .stage { border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface-1); overflow: hidden; transition: border-color .15s, box-shadow .15s; }
  #view-episode .stage:hover { border-color: var(--border-strong); }
  #view-episode .stage[open] { box-shadow: 0 0 0 1px var(--glow-c, rgba(57,135,229,.35)), 0 10px 34px -16px var(--glow-c, rgba(57,135,229,.5)); border-color: transparent; }
  #view-episode .stage summary { list-style: none; cursor: pointer; padding: 14px 16px; display: grid; grid-template-columns: 40px 1fr auto; gap: 12px; align-items: center; }
  #view-episode .stage summary::-webkit-details-marker { display: none; }
  #view-episode .stage .num { width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; font-family: var(--mono); font-weight: 600;
    color: var(--text-primary); background: var(--surface-2); border: 1px solid var(--border-strong); }
  #view-episode .stage .ttl { font-weight: 600; } #view-episode .stage .ch { font-size: 12px; color: var(--text-secondary); }
  #view-episode .stage .chev { color: var(--text-muted); transition: transform .15s; } #view-episode .stage[open] .chev { transform: rotate(90deg); }
  #view-episode .stage .body { padding: 0 16px 16px 68px; font-size: 13px; color: var(--text-secondary); }
  #view-episode .stage .body h4 { margin: 12px 0 6px; font-size: 11px; font-family: var(--mono); text-transform: uppercase; letter-spacing: .06em; color: var(--text-muted); font-weight: 500; }
  #view-episode .rule { display: flex; justify-content: space-between; gap: 10px; padding: 5px 8px; border-radius: 6px; background: var(--surface-2); margin-bottom: 4px; font-family: var(--mono); font-size: 12px; }
  #view-episode .rule .m { color: var(--text-secondary); } #view-episode .rule .x { color: var(--text-primary); white-space: nowrap; }
  #view-episode .chips { display: flex; flex-wrap: wrap; gap: 5px; }
  #view-episode .chip { font-family: var(--mono); font-size: 11px; padding: 1px 7px; border-radius: 6px; border: 1px solid var(--border-strong); color: var(--text-secondary); }
  #view-episode .chip.neg { color: #e6a0a0; border-color: rgba(230,103,103,.35); } #view-episode .chip.pos { color: #8fd3b6; border-color: rgba(25,158,112,.4); }
  /* docs */
  #view-episode .docgroup { margin-bottom: 16px; }
  #view-episode .docgroup .gh { font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: .07em; color: var(--text-muted); margin: 0 0 8px; }
  #view-episode .docs { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 8px; }
  #view-episode .doc { all: unset; box-sizing: border-box; cursor: pointer; display: grid; grid-template-columns: 34px 1fr; gap: 10px; align-items: start;
    padding: 11px 12px; border: 1px solid var(--border); border-radius: 10px; background: var(--surface-1); transition: border-color .12s, background .12s; }
  #view-episode .doc:hover { border-color: var(--border-strong); background: var(--surface-2); }
  #view-episode .doc:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  #view-episode .doc.missing { opacity: .45; cursor: not-allowed; }
  #view-episode .doc .ext { width: 34px; height: 34px; border-radius: 8px; display: grid; place-items: center; font-family: var(--mono); font-size: 10px;
    background: var(--surface-2); border: 1px solid var(--border-strong); color: var(--text-secondary); text-transform: uppercase; }
  #view-episode .doc .ext.pdf { color: #e6a0a0; } #view-episode .doc .ext.md { color: #9fb7e8; } #view-episode .doc .ext.yaml { color: #c9a24a; }
  #view-episode .doc .dt { font-size: 13px; font-weight: 500; color: var(--text-primary); overflow-wrap: anywhere; }
  #view-episode .doc .dd { font-size: 12px; color: var(--text-muted); overflow-wrap: anywhere; }
  @media (max-width: 720px) {
    #view-episode .hero { padding: 20px 16px; }
    #view-episode .matrix { grid-template-columns: 1fr 1fr; }
    #view-episode .matrix .rowhead { grid-column: 1 / -1; padding-top: 6px; }
    #view-episode .matrix .corner { display: none; }
    #view-episode .tl-row { grid-template-columns: 54px 1fr; } #view-episode .tl-row .c { display: none; }
    #view-episode .stage .body { padding-left: 16px; }
    #view-episode .crit { grid-template-columns: 1fr; } #view-episode .crit dd { margin-bottom: 6px; }
  }`;

  const STAGE_GLOW = { control: "--series-1", energy: "--series-7", navigation: "--series-2", touchdown: "--series-3" };
  const RULE_LABEL = {
    loc_free_rate: "no loss-of-control ending", frac_time_aoa_below_prot: "time below alpha-prot",
    frac_time_bank_le_45: "time with |bank| ≤ 45°", max_nz_g: "load factor (g)", frac_glide_time_in_band: "glide time in 190–220 kt band",
    mean_energy_sink_fpm_t60_150: "energy sink t=60–150 s (fpm)", target_area_contact_rate: "first contact in the target area",
  };
  const TEACH = {
    control: "Stay in the envelope with both engines out: wings level, calm rates, no stall, no overload. Anything that reaches the surface under control beats a loss-of-control ending.",
    energy: "Fly the best-glide speed and stay above the glide cone to the nearest target. Speed is altitude: no engine to buy either back.",
    navigation: "Turn toward the variant's target and line up. Success here is just arriving: first contact in the river polygon or on a listed runway.",
    touchdown: "The flare. Hudson: touch down like (or better than) Sully. Runways: land within the sink-rate limit and stop on the pavement; overruns earn partial credit.",
  };

  let built = false;

  function stat(v, unit, label, sub) {
    return `<div class="stat"><div class="v">${v}${unit ? `<small>${E(unit)}</small>` : ""}</div><div class="l">${E(label)}</div>${sub ? `<div class="s">${E(sub)}</div>` : ""}</div>`;
  }
  const num = (v, d = 0) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }));

  function hero(scn, brief) {
    const ic = scn.initial_conditions || {}, sc = scn.success_criteria || {}, sully = sc.sully_actual_touchdown_for_comparison || {};
    const hf = scn.human_factors || {};
    const souls = (brief.match(/all (\d+) aboard/i) || [])[1];
    const para = (brief.split(/\n\s*\n/).find((p) => /Bird strike|bird strike/.test(p)) || "").replace(/\s+/g, " ").trim();
    return `<div class="hero">
      <div class="eyebrow">Episode ${E(scn.name)} · ${E((scn.aircraft || {}).type)} ${E((scn.aircraft || {}).registration)} · ${E((scn.event_time_utc || "").slice(0, 10))}</div>
      <h1>${E(scn.title || "Episode")}</h1>
      <p>${E(para)} Chip, our agent, takes the sidestick at the moment of the strike and has to answer one question three ways: ditch in the Hudson, turn back to LaGuardia, or divert to Teterboro.</p>
      <div class="stats">
        ${stat(num(ic.altitude_ft_msl_reported_by_AAR), " ft", "Altitude at strike", "MSL, NTSB report (FDR-derived ~3,050 used in env)")}
        ${stat(num(ic.airspeed_kcas), " kt", "Airspeed at strike", `heading ${num(ic.heading_deg_true, 0)}° true`)}
        ${stat(num(hf.decision_window_s, 1), " s", "Strike → touchdown", "the whole decision window")}
        ${stat(num(sully.vertical_speed_fpm != null ? -sully.vertical_speed_fpm : null), " fpm", "Sully's sink at touchdown", `${num(sully.airspeed_kcas)} kt · pitch ${num(sully.pitch_deg, 1)}°`)}
        ${stat(num((scn.aircraft || {}).gross_weight_lb), " lb", "Gross weight", "A320, both engines out")}
        ${souls ? stat(souls, "", "People aboard", "all survived") : ""}
      </div>
    </div>`;
  }

  function timeline(scn) {
    const ev = (scn.timeline_s_after_strike || []).filter((e) => e && e.t_s != null);
    if (!ev.length) return `<div class="empty">No timeline in scenario.yaml</div>`;
    const t0 = Math.min(0, ...ev.map((e) => e.t_s)), t1 = Math.max(...ev.map((e) => e.t_s));
    const pos = (t) => ((t - t0) / (t1 - t0 || 1)) * 100;
    const delay = (scn.human_factors || {}).decision_delay_s;
    const keyRe = /bird strike|touchdown|Hudson'|Mayday|CONF 2/i;
    const ticks = [];
    for (let t = 0; t <= t1; t += 30) ticks.push(t);
    return `<div class="tl">
      <div class="tl-axis">
        <div class="tl-line"></div>
        ${delay ? `<div class="tl-delay" style="left:${pos(0)}%;width:${pos(delay) - pos(0)}%"><span>35 s replay window (delay35 cells)</span></div>` : ""}
        ${ev.map((e, i) => `<span class="tl-dot ${keyRe.test(e.event) ? "key" : ""}" data-i="${i}" style="left:${pos(e.t_s)}%" title="t=${E(e.t_s)} s"></span>`).join("")}
      </div>
      <div class="tl-ticks">${ticks.map((t) => `<span style="left:${pos(t)}%">${t}s</span>`).join("")}</div>
      <div class="tl-list">${ev.map((e, i) => `<div class="tl-row" data-i="${i}"><span class="t">${e.t_s >= 0 ? "+" : ""}${num(e.t_s, 1)}s</span><span class="c">${E(e.est)}</span><span class="e">${E(e.event)}</span></div>`).join("")}</div>
    </div>`;
  }

  function experiment(scn, variants) {
    const v = ["hudson", "lga", "teb"];
    const hf = scn.human_factors || {};
    const noise = hf.obs_noise || {};
    const fair = [
      { id: "nodelay", name: "No delay", desc: "Chip has the controls from the strike. Instant reaction, perfect instruments: the physical best case." },
      { id: "delay35", name: "35 s delay", desc: `The real crew's recorded inputs fly the first ${E(hf.decision_delay_s ?? 35)} s, then Chip takes over mid-turn, with a ${E(hf.reaction_delay_s ?? 0.3)} s reaction lag and noisy instruments (±${E(noise.airspeed_kt ?? "?")} kt, ±${E(noise.altitude_ft ?? "?")} ft). The fair comparison with Sully.` },
    ];
    const head = `<div class="h corner"></div>` + fair.map((f) => `<div class="h"><b>${E(f.name)}</b>${f.desc}</div>`).join("");
    const rows = v.map((k) => {
      const vd = variants[k] || {};
      const color = App.colors.variant(k);
      return `<div class="h rowhead"><div class="vname"><i style="background:${color}"></i>${E(App.VARIANT_NAME[k] || k)}</div><div class="vdesc">${E(vd.description || "")}</div></div>` +
        fair.map((f) => `<div class="cell"><div class="id">us1549-${k}-${f.id}</div>${k === "hudson" ? "water · ditch" : "runway · stop on it"}${f.id === "delay35" ? " · after the crew's turn" : ""}</div>`).join("");
    }).join("");
    return `<div class="matrix">${head}${rows}</div>`;
  }

  function criteria(scn) {
    const sc = scn.success_criteria || {}, h = sc.hudson_ditching || {}, r = sc.runway_variants || {}, s = sc.sully_actual_touchdown_for_comparison || {};
    const pr = (a) => (Array.isArray(a) ? a.map((x) => num(x, 1)).join(" – ") : "—");
    return `<div class="grid cols-2">
      <div><div class="vname" style="margin-bottom:8px"><i style="background:${App.colors.variant("hudson")}"></i>Hudson ditching</div>
        <dl class="crit">
          <dt>sink rate</dt><dd>≤ ${num(h.touchdown_vs_fpm_max)} fpm</dd>
          <dt>pitch</dt><dd>${pr(h.touchdown_pitch_deg)}°</dd>
          <dt>wings level</dt><dd>|roll| ≤ ${num(h.wings_level_deg_max)}°</dd>
          <dt>airspeed</dt><dd>≤ ${num(h.touchdown_airspeed_kt_max)} kt</dd>
          <dt>gear</dt><dd>${E(h.gear)}</dd>
          <dt>Sully did</dt><dd>${num(-s.vertical_speed_fpm)} fpm · ${num(s.pitch_deg, 1)}° · ${num(s.airspeed_kcas)} kt</dd>
        </dl></div>
      <div><div class="vname" style="margin-bottom:8px"><i style="background:${App.colors.variant("lga")}"></i><i style="background:${App.colors.variant("teb")}"></i>LaGuardia / Teterboro</div>
        <dl class="crit">
          <dt>sink rate</dt><dd>≤ ${num(r.touchdown_vs_fpm_max)} fpm (preferred ${num(r.touchdown_vs_fpm_preferred)})</dd>
          <dt>finish</dt><dd>${r.stop_on_runway ? "stopped on the runway" : "—"}</dd>
          <dt>outcomes</dt><dd>${E((r.outcome_categories || []).join(" · "))}</dd>
          <dt>ditching instead</dt><dd>scores ${num(r.ditched_instead_score, 1)}</dd>
        </dl></div>
    </div>`;
  }

  function findings(scn) {
    const f = scn.ntsb_findings_on_alternatives || {};
    const label = { runs_summary: "Overall", lga_22_immediate: "LGA 22 · immediate turn", lga_13_immediate: "LGA 13 · immediate turn",
      lga_13_with_35s_delay: "LGA 13 · 35 s delay", teb_19_immediate: "TEB 19 · immediate turn", ditching_flight_path_angles: "Sim ditchings",
      sim_caveats: "Caveats", note: "Note" };
    const keys = Object.keys(f).filter((k) => k !== "sim_caveats");
    return keys.map((k) => `<div class="finding"><div class="k">${E(label[k] || k.replace(/_/g, " "))}</div><div class="v">${E(f[k])}</div></div>`).join("") +
      (f.sim_caveats ? `<div class="callout">${E(f.sim_caveats)}</div>` : "");
  }

  function stages(rs) {
    const act = App.activeStages(App.state);
    return (rs.stages || []).filter((s) => act.includes(s.name)).map((s) => {
      const meta = App.stageMeta[s.name] || {};
      const glow = App.colors.css(STAGE_GLOW[s.name] || "--series-1");
      const w = s.active_weights || {};
      const chips = Object.entries(w).filter(([, v]) => v).map(([k, v]) =>
        `<span class="chip ${v < 0 ? "neg" : "pos"}">${E(k)} ${v > 0 ? "+" : ""}${E(v)}</span>`).join("");
      const rules = (s.advance_rules || []).map((r) => `<div class="rule"><span class="m">${E(RULE_LABEL[r.metric] || r.metric)}${r.stat ? ` (${E(r.stat)})` : ""}</span><span class="x">${E(r.op)} ${E(r.value)}</span></div>`).join("");
      const term = s.terminals || {};
      return `<details class="stage" style="--glow-c:${App.colors.alpha(glow, 0.45)}">
        <summary><span class="num" style="border-color:${App.colors.alpha(glow, 0.55)}">${meta.n || s.order}</span>
          <span><div class="ttl">${E(meta.label || s.name)} <span class="pill" style="margin-left:6px">${s.shared ? "shared · Hudson, no delay" : "per cell"}</span></div>
          <div class="ch">${E(s.chapter || meta.chapter || "")}</div></span><span class="chev">›</span></summary>
        <div class="body">
          <p style="margin:0">${E(TEACH[s.name] || "")}</p>
          <h4>Advances when (last 100 training flights)</h4>
          ${rules || `<div class="rule"><span class="m">final stage: ${E(s.stop_when || "")}</span></div>`}
          ${s.confirm_eval ? `<div class="muted" style="font-size:12px;margin-top:4px">Eval check: ${E(s.confirm_eval)}</div>` : ""}
          <h4>Reward terms and weights</h4><div class="chips">${chips}</div>
          <div class="muted" style="font-size:12px;margin-top:6px">Terminal weights: W_T ${E(term.W_T)} · W_Q ${E(term.W_Q)}</div>
          ${s.note ? `<div class="callout">${E(s.note)}</div>` : ""}
        </div></details>`;
    }).join("");
  }

  function docs(list) {
    const groups = {};
    list.forEach((d) => (groups[d.group] = groups[d.group] || []).push(d));
    return Object.entries(groups).map(([g, items]) => `<div class="docgroup"><div class="gh">${E(g)} · ${items.length}</div><div class="docs">${items.map((d) => {
      const ext = (d.path.split(".").pop() || "").toLowerCase();
      return `<button class="doc ${d.exists ? "" : "missing"}" data-path="${E(d.path)}" data-title="${E(d.title)}" ${d.exists ? "" : "disabled"}>
        <span class="ext ${E(ext)}">${E(ext)}</span><span><div class="dt">${E(d.title)}</div><div class="dd">${E(d.desc || d.path)}${d.exists ? "" : " · not created yet"}</div></span></button>`;
    }).join("")}</div></div>`).join("");
  }

  async function build(el) {
    el.innerHTML = `<div class="empty" style="margin-top:16px">Loading episode…</div>`;
    const [scn, variants, rs, docList, brief] = await Promise.all([
      App.api("/api/scenario"), App.api("/api/variants"), App.api("/api/reward_spec"), App.api("/api/docs"),
      fetch("/files/scenario/us1549/brief.md").then((r) => (r.ok ? r.text() : "")).catch(() => ""),
    ]);
    el.innerHTML = `
      ${hero(scn, brief)}
      <div class="section-head"><div><h2>The real flight</h2><p>Strike to touchdown from the CVR, FDR and NTSB report. Hover an event; the shaded span is what the delay35 cells replay before Chip takes over.</p></div></div>
      <div class="card">${timeline(scn)}</div>
      <div class="section-head"><div><h2>The experiment</h2><p>Same pilot, different decision: three targets × two fairness settings = six training cells. Evaluation always starts from the exact NTSB state.</p></div></div>
      <div class="card">${experiment(scn, variants)}</div>
      <div class="grid cols-2" style="margin-top:12px">
        <div class="card"><div class="card-head"><span class="card-title">What counts as success</span><span class="card-sub">scenario.yaml</span></div>${criteria(scn)}</div>
        <div class="card"><div class="card-head"><span class="card-title">What the NTSB found about the alternatives</span><span class="card-sub">simulator study</span></div>${findings(scn)}</div>
      </div>
      <div class="section-head"><div><h2>The curriculum</h2><p>${App.sharedStages(App.state).length ? "Four stages, each a story chapter. Stages 1–2 are trained once and shared; stages 3–4 fine-tune in every cell." : "Two stages, each a story chapter, trained in every cell from a fresh policy: navigation, then touchdown."} Click a stage for its rules.</p></div></div>
      <div class="grid" style="gap:8px">${stages(rs)}</div>
      <div class="section-head"><div><h2>Sources</h2><p>Everything the pipeline gathered. Markdown and YAML open here; PDFs open in a new tab.</p></div></div>
      ${docs(docList)}`;

    // interactions
    const rows = el.querySelectorAll(".tl-row"), dots = el.querySelectorAll(".tl-dot");
    const hl = (i, on) => { el.querySelectorAll(`[data-i="${i}"]`).forEach((n) => n.classList.toggle("on", on)); };
    dots.forEach((d) => {
      d.addEventListener("mouseenter", () => { hl(d.dataset.i, true); const r = el.querySelector(`.tl-row[data-i="${d.dataset.i}"]`); r && r.scrollIntoView({ block: "nearest" }); });
      d.addEventListener("mouseleave", () => hl(d.dataset.i, false));
    });
    rows.forEach((r) => { r.addEventListener("mouseenter", () => hl(r.dataset.i, true)); r.addEventListener("mouseleave", () => hl(r.dataset.i, false)); });
    el.querySelectorAll(".doc:not(.missing)").forEach((b) => b.addEventListener("click", () => App.openDoc(b.dataset.path, b.dataset.title)));
  }

  App.register({
    id: "episode", label: "Episode", order: 4,
    mount(el) {
      if (!document.getElementById("style-episode")) {
        const st = document.createElement("style"); st.id = "style-episode"; st.textContent = STYLE; document.head.appendChild(st);
      }
      build(el).then(() => { built = true; }).catch((e) => { el.innerHTML = `<div class="empty" style="margin-top:16px">Could not load the episode: ${E(e.message)}</div>`; });
    },
    update() { /* static content; nothing changes while training runs */ },
  });
})();
