/* Flights tab — deterministic eval flights (exact NTSB start) at each stage end / run end, against Sully's FDR.
 * Data: /api/traj_index, /api/traj, /api/fdr, /api/scenario, /api/metrics (per-seed outcomes), /api/state.
 * Identity: Chip = variant hue, solid; Sully = neutral gray, dashed; crew replay (delay35) = white dotted.
 */
(function () {
  const STAGES = ["control", "energy", "navigation", "touchdown", "waypoints", "final"];
  // numbered by the active curriculum (two-phase: 1 · Navigation, 2 · Touchdown); App.stageMeta is renumbered per poll
  const STAGE_LABEL = new Proxy({}, { get: (_, st) => st === "final" ? "Final" : `${(App.stageMeta[st] || {}).n || "–"} · ${(App.stageMeta[st] || {}).label || st}` });
  const stagesNow = () => [...App.activeStages(App.state), "final"];
  const SEEDS_DEFAULT = [1000, 1001, 1002, 1003, 1004];
  const QNH_OFFSET_FT = 306;               // env spec: FDR pressure alt + ~306 ft (30.25 inHg) = MSL
  const SULLY_TD = { sink: 750, pitch: 9.5, kcas: 125, bank: 0.4, t: 208 };
  // [A] the env's hand-placed Hudson corridor (rl_utils/envs/us1549_env.py DEFAULT_RIVER_CENTERLINE), ±150 m
  const RIVER_CL = [[40.87, -73.94, 500], [40.8517, -73.9573, 600], [40.814, -73.98, 700], [40.7855, -73.997, 700],
    [40.7713, -74.0094, 700], [40.74, -74.02, 700], [40.705, -74.026, 900]];
  const FT = 0.3048;

  const S = {
    el: null, index: [], fdr: null, scen: null, sel: null, compare: false,
    traj: new Map(), metrics: new Map(), hoverT: null, ro: null, built: false,
  };
  const { fmt, colors } = App;
  const css = colors.css;

  // ------------------------------------------------------------------ geo
  let LAT0 = 40.84638, LON0 = -73.87595, KX = Math.cos(LAT0 * Math.PI / 180) * 111320, KY = 110540;
  const proj = (lat, lon) => [(lon - LON0) * KX, (lat - LAT0) * KY];
  function corridor(cl) {
    const pts = cl.map(([la, lo, hw]) => [...proj(la, lo), hw]); const L = [], R = [];
    pts.forEach(([x, y, hw], i) => {
      const a = pts[Math.max(i - 1, 0)], b = pts[Math.min(i + 1, pts.length - 1)];
      const dx = b[0] - a[0], dy = b[1] - a[1], n = Math.hypot(dx, dy) || 1, nx = -dy / n, ny = dx / n;
      L.push([x + nx * hw, y + ny * hw]); R.push([x - nx * hw, y - ny * hw]);
    });
    return L.concat(R.reverse());
  }
  function runways(scen) {
    const out = [];
    const ap = (scen && scen.airports) || {};
    for (const [code, a] of Object.entries(ap)) {
      for (const [name, r] of Object.entries(a.runways || {})) {
        const lat = r.threshold_lat_deg ?? r.runway_end_lat_deg, lon = r.threshold_lon_deg ?? r.runway_end_lon_deg;
        if (lat == null || lon == null || r.heading_true_deg == null) continue;
        const [x, y] = proj(lat, lon), h = r.heading_true_deg * Math.PI / 180, len = (r.length_ft || 7000) * FT, w = (r.width_ft || 150) * FT / 2;
        const ux = Math.sin(h), uy = Math.cos(h), vx = uy, vy = -ux;
        out.push({ code, name, poly: [[x + vx * w, y + vy * w], [x + ux * len + vx * w, y + uy * len + vy * w],
          [x + ux * len - vx * w, y + uy * len - vy * w], [x - vx * w, y - vy * w]], cx: x + ux * len / 2, cy: y + uy * len / 2 });
      }
    }
    return out;
  }

  // ------------------------------------------------------------------ data
  const key = (src, stage, seed) => `${src}|${stage}|${seed}`;
  async function getTraj(src, stage, seed) {
    const k = key(src, stage, seed);
    if (!S.traj.has(k)) S.traj.set(k, App.api(`/api/traj?src=${encodeURIComponent(src)}&stage=${stage}&seed=${seed}`).then(prep).catch(() => null));
    return S.traj.get(k);
  }
  function prep(t) {
    if (!t || !t.columns) return null;
    const c = t.columns, n = t.n;
    const rows = [];
    for (let i = 0; i < n; i++) {
      const lat = c.lat_deg[i], lon = c.lon_deg[i];
      const [x, y] = lat != null && lon != null ? proj(lat, lon) : [c.x_east_m[i], c.y_north_m[i]];
      rows.push({ t: c.t_s[i], phase: c.phase[i], x, y, alt: c.alt_msl_ft[i], agl: c.alt_agl_ft[i], kcas: c.airspeed_kcas[i],
        vs: c.vertical_speed_fpm[i], pitch: c.pitch_deg[i], roll: c.roll_deg[i], aoa: c.aoa_deg[i], nz: c.nz_g[i],
        aprot: c.alpha_prot_deg[i], flap: c.flap_lever[i], ap: c.action_pitch ? c.action_pitch[i] : null,
        ar: c.action_roll ? c.action_roll[i] : null, af: c.action_flap ? c.action_flap[i] : null });
    }
    return { ...t, rows };
  }
  function prepFdr(f) {
    const rows = [];
    const t = f.t_since_strike_s || [];
    for (let i = 0; i < t.length; i++) {
      const lat = f.lat_deg[i], lon = f.lon_deg[i];
      const [x, y] = lat != null && lon != null ? proj(lat, lon) : [null, null];
      const pa = f.pressure_alt_ft[i];
      rows.push({ t: t[i], x, y, alt: pa == null ? null : pa + QNH_OFFSET_FT, kcas: f.airspeed_ind_kt[i], pitch: f.pitch_deg[i],
        roll: f.roll_deg[i], nz: f.nz_g[i], aoa: f.aoa_l_deg ? f.aoa_l_deg[i] : null, vs: f.vs_fpm_from_pressure_alt[i] });
    }
    return rows;
  }
  async function getMetrics(src) {
    if (!S.metrics.has(src) || S.metrics.get(src).stale) {
      const p = App.api(`/api/metrics?src=${encodeURIComponent(src)}`).then((d) => d.lines || []).catch(() => []);
      S.metrics.set(src, { p, stale: false });
    }
    return S.metrics.get(src).p;
  }
  /** Outcome per seed: stage_history eval_end > eval_summary (final) > last metrics eval of that stage. */
  async function outcomeFor(src, stage, seed) {
    const st = App.state || {};
    const runs = st.runs || [];
    const hist = src === "_shared" ? (st.shared && st.shared.stage_history) : (runs.find((r) => r.run_id === src) || {}).stage_history;
    if (stage === "final") {
      const r = runs.find((x) => x.run_id === src);
      const ps = r && r.eval_summary && r.eval_summary.per_seed;
      const hit = ps && ps.find((e) => e.seed === seed);
      if (hit) return { ...hit, how: "final eval" };
    }
    // stage still running: the shown flight is its best-so-far eval flight; its outcome is in the best file's meta
    const bi = (S.index || []).find((e) => e.src === src && e.stage === stage && e.best);
    if (bi) return { seed, outcome: bi.best.outcome, reason: bi.best.reason, how: `best so far · ${fmt.int(bi.best.stage_steps)} steps into the stage` };
    const h = (hist || []).find((e) => e.stage === stage);
    if (h && h.eval_end) { const hit = h.eval_end.find((e) => e.seed === seed); if (hit) return { ...hit, how: "stage-end eval" }; }
    const lines = await getMetrics(src);
    for (let i = lines.length - 1; i >= 0; i--) {
      const m = lines[i];
      if (m.stage === (stage === "final" ? (App.activeStages(App.state).slice(-1)[0] || "touchdown") : stage) && m.eval && m.eval.per_seed) {
        const hit = m.eval.per_seed.find((e) => e.seed === seed);
        if (hit) return { ...hit, how: "last eval of the stage" };
      }
    }
    return null;
  }
  function runInfo(src) {
    if (src === "_shared") return { variant: "hudson", fairness: "nodelay", label: "Shared · stages 1–2" };
    const r = ((App.state || {}).runs || []).find((x) => x.run_id === src);
    if (r) return { variant: r.variant, fairness: r.fairness, label: App.cellLabel(r) };
    const m = /-(hudson|lga|teb)-(nodelay|delay\d+)-/.exec(src) || [];
    return { variant: m[1] || "hudson", fairness: m[2] || "nodelay", label: src };
  }

  // ------------------------------------------------------------------ derived stats
  function contactIndex(rows) {
    let min = Infinity; rows.forEach((r) => { if (r.agl != null && r.agl < min) min = r.agl; });
    const i = rows.findIndex((r) => r.agl != null && r.agl <= min + 3);
    return i < 0 ? rows.length - 1 : i;
  }
  function behaviour(rows) {
    const ag = rows.filter((r) => r.phase === "agent");
    if (!ag.length) return null;
    let sat = 0, dsum = 0, dn = 0, flapMoves = 0, aoaOver = 0, band = 0, bandN = 0, maxBank = 0, maxNz = -Infinity, minNz = Infinity;
    for (let i = 0; i < ag.length; i++) {
      const r = ag[i];
      if (Math.abs(r.ap ?? 0) > 0.98 || Math.abs(r.ar ?? 0) > 0.98) sat++;
      if (i) { const p = ag[i - 1]; if (r.ap != null && p.ap != null) { dsum += Math.abs(r.ap - p.ap) + Math.abs(r.ar - p.ar); dn++; } if (r.flap !== p.flap) flapMoves++; }
      if (r.aoa != null && r.aprot != null && r.aoa > r.aprot) aoaOver++;
      if (r.flap === 0 && r.agl > 600) { bandN++; if (Math.abs(r.kcas - 205) <= 15) band++; }
      maxBank = Math.max(maxBank, Math.abs(r.roll || 0)); maxNz = Math.max(maxNz, r.nz ?? -Infinity); minNz = Math.min(minNz, r.nz ?? Infinity);
    }
    return { n: ag.length, sat: sat / ag.length, jerk: dn ? dsum / dn : null, flapMoves, aoaOver: aoaOver / ag.length,
      band: bandN ? band / bandN : null, maxBank, maxNz, minNz, dur: ag[ag.length - 1].t - (rows[0].t || 0) };
  }
  function sullyStats(fr) {
    const v = fr.filter((r) => r.t <= 208);
    let maxBank = 0, maxNz = -Infinity, band = 0, bandN = 0;
    v.forEach((r) => { maxBank = Math.max(maxBank, Math.abs(r.roll || 0)); maxNz = Math.max(maxNz, r.nz ?? -Infinity);
      if (r.t < 170 && r.alt > 900) { bandN++; if (Math.abs(r.kcas - 205) <= 15) band++; } });
    return { maxBank, maxNz, band: bandN ? band / bandN : null };
  }

  // ------------------------------------------------------------------ map (canvas, 1:1)
  function drawMap(canvas, opts) {
    const { tracks, fdr, variant, hoverT, thumb } = opts;
    const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
    if (!W || !H) return null;
    canvas.width = W * dpr; canvas.height = H * dpr;
    const c = canvas.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.fillStyle = css("--surface-3"); c.fillRect(0, 0, W, H);
    // bounds: tracks + Sully + Sully's touchdown, padded; 1:1
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    const grow = (x, y) => { if (x == null || y == null) return; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); };
    fdr.forEach((r) => grow(r.x, r.y));
    tracks.forEach((t) => t.rows.forEach((r) => grow(r.x, r.y)));
    if (variant === "lga") grow(...proj(40.777, -73.872));
    if (variant === "teb") grow(...proj(40.85, -74.06));
    const pad = thumb ? 0.08 : 0.1, spanX = (x1 - x0) || 1000, spanY = (y1 - y0) || 1000;
    x0 -= spanX * pad; x1 += spanX * pad; y0 -= spanY * pad; y1 += spanY * pad;
    const k = Math.min(W / (x1 - x0), H / (y1 - y0));
    const ox = (W - (x1 - x0) * k) / 2, oy = (H - (y1 - y0) * k) / 2;
    const P = (x, y) => [ox + (x - x0) * k, H - (oy + (y - y0) * k)];

    // 1 km grid
    if (!thumb) {
      c.strokeStyle = "rgba(255,255,255,.035)"; c.lineWidth = 1;
      const step = (x1 - x0) > 30000 ? 5000 : 1000;
      for (let gx = Math.ceil(x0 / step) * step; gx < x1; gx += step) { const [px] = P(gx, 0); c.beginPath(); c.moveTo(px, 0); c.lineTo(px, H); c.stroke(); }
      for (let gy = Math.ceil(y0 / step) * step; gy < y1; gy += step) { const [, py] = P(0, gy); c.beginPath(); c.moveTo(0, py); c.lineTo(W, py); c.stroke(); }
      // scale bar
      const bar = step, [bx] = P(x0, 0), len = bar * k;
      c.fillStyle = css("--text-muted"); c.strokeStyle = css("--text-muted"); c.font = "11px Geist Mono, monospace";
      c.beginPath(); c.moveTo(14, H - 16); c.lineTo(14 + len, H - 16); c.stroke();
      c.fillText(`${bar / 1000} km`, 14, H - 22); void bx;
      // north arrow
      c.fillText("N ↑", W - 34, 18);
    }
    // river corridor
    const river = corridor(RIVER_CL);
    c.beginPath(); river.forEach(([x, y], i) => { const [px, py] = P(x, y); i ? c.lineTo(px, py) : c.moveTo(px, py); }); c.closePath();
    c.fillStyle = colors.alpha(css("--series-3"), variant === "hudson" ? 0.14 : 0.07); c.fill();
    if (!thumb) { c.strokeStyle = colors.alpha(css("--series-3"), 0.25); c.setLineDash([2, 3]); c.stroke(); c.setLineDash([]); }
    // runways
    runways(S.scen).forEach((rw) => {
      c.beginPath(); rw.poly.forEach(([x, y], i) => { const [px, py] = P(x, y); i ? c.lineTo(px, py) : c.moveTo(px, py); }); c.closePath();
      const tgt = (variant === "lga" && rw.code === "KLGA") || (variant === "teb" && rw.code === "KTEB");
      c.fillStyle = tgt ? "rgba(237,237,237,.55)" : "rgba(237,237,237,.22)"; c.fill();
    });
    if (!thumb) {
      c.fillStyle = css("--text-muted"); c.font = "11px Geist Mono, monospace";
      const lab = (txt, lat, lon, dx = 8, dy = -8) => { const [px, py] = P(...proj(lat, lon)); if (px > 0 && px < W && py > 0 && py < H) c.fillText(txt, px + dx, py + dy); };
      lab("LGA", 40.7769, -73.874); lab("TEB", 40.85, -74.0608); lab("Hudson", 40.80, -73.99, 10, 0);
    }
    // Sully
    c.save(); c.strokeStyle = colors.alpha("#d4d4d4", thumb ? 0.5 : 0.75); c.lineWidth = thumb ? 1.2 : 1.6; c.setLineDash(thumb ? [3, 3] : [6, 5]);
    c.beginPath(); let first = true;
    fdr.forEach((r) => { if (r.x == null) return; const [px, py] = P(r.x, r.y); first ? c.moveTo(px, py) : c.lineTo(px, py); first = false; });
    c.stroke(); c.restore();
    if (!thumb) {
      const last = fdr.filter((r) => r.x != null).slice(-1)[0];
      if (last) { const [px, py] = P(last.x, last.y); c.fillStyle = "#d4d4d4"; c.font = "11px Geist, sans-serif"; c.fillText("Sully · ditched t=208 s", px + 8, py + 14);
        c.beginPath(); c.arc(px, py, 3.5, 0, 7); c.fill(); }
    }
    // v3 waypoint route of the shown flight (best-flight meta `route`: [lat, lon, height ft AGL]); hollow = not captured
    const route = opts.route;
    if (route && route.length) {
      c.save(); c.strokeStyle = colors.alpha(css("--text-primary"), thumb ? 0.35 : 0.55); c.lineWidth = 1; c.setLineDash([4, 4]);
      c.beginPath(); route.forEach(([la, lo], i) => { const [px, py] = P(...proj(la, lo)); i ? c.lineTo(px, py) : c.moveTo(px, py); }); c.stroke();
      c.setLineDash([]);
      const cap = new Set(opts.routeCaptured || []);
      route.forEach(([la, lo, h], i) => {
        const [px, py] = P(...proj(la, lo)); c.beginPath(); c.arc(px, py, thumb ? 1.8 : 3.5, 0, 7);
        if (cap.has(i)) { c.fillStyle = css("--good"); c.fill(); } else { c.strokeStyle = colors.alpha(css("--text-primary"), 0.7); c.stroke(); }
        if (!thumb && i % 3 === 0) { c.fillStyle = css("--text-muted"); c.font = "10px Geist Mono, monospace"; c.fillText(`${Math.round(h)} ft`, px + 6, py - 6); }
      });
      c.restore();
    }
    // Chip tracks
    const hue = colors.variant(variant);
    tracks.forEach((tr, ti) => {
      const rows = tr.rows, a = tracks.length > 1 ? (ti === 0 ? 1 : 0.45) : 1;
      // replay segment
      const rep = rows.filter((r) => r.phase === "replay");
      if (rep.length) {
        c.save(); c.strokeStyle = `rgba(255,255,255,${0.75 * a})`; c.lineWidth = thumb ? 1.2 : 2; c.setLineDash([1.5, 3.5]); c.lineCap = "round";
        c.beginPath(); rep.forEach((r, i) => { const [px, py] = P(r.x, r.y); i ? c.lineTo(px, py) : c.moveTo(px, py); }); c.stroke(); c.restore();
      }
      const ag = rows.filter((r) => r.phase !== "replay");
      c.save(); c.strokeStyle = colors.alpha(hue, a); c.lineWidth = thumb ? 1.6 : 2.4; c.lineJoin = "round";
      if (!thumb && ti === 0) { c.shadowColor = colors.alpha(hue, 0.6); c.shadowBlur = 10; }
      c.beginPath(); ag.forEach((r, i) => { const [px, py] = P(r.x, r.y); i ? c.lineTo(px, py) : c.moveTo(px, py); }); c.stroke(); c.restore();
      // start / end markers
      if (ti === 0) {
        const s = rows[0], e = rows[rows.length - 1];
        const [sx, sy] = P(s.x, s.y); c.fillStyle = css("--text-primary"); c.beginPath(); c.arc(sx, sy, thumb ? 2.5 : 4, 0, 7); c.fill();
        const [ex, ey] = P(e.x, e.y);
        const ok = tr.outcome && tr.outcome.outcome === "success";
        c.strokeStyle = ok ? css("--good") : css("--critical"); c.lineWidth = 2;
        const m = thumb ? 3.5 : 6;
        if (ok) { c.beginPath(); c.arc(ex, ey, m, 0, 7); c.stroke(); }
        else { c.beginPath(); c.moveTo(ex - m, ey - m); c.lineTo(ex + m, ey + m); c.moveTo(ex + m, ey - m); c.lineTo(ex - m, ey + m); c.stroke(); }
        if (!thumb && tr.outcome) { c.fillStyle = css("--text-primary"); c.font = "600 12px Geist, sans-serif";
          const txt = `${tr.outcome.outcome}${tr.outcome.reason ? " · " + tr.outcome.reason.replace(/_/g, " ") : ""}`;
          const tw = c.measureText(txt).width, tx = ex + 10 + tw > W - 8 ? ex - 10 - tw : ex + 10;
          c.fillText(txt, Math.max(8, tx), Math.max(14, ey - 8)); }
      }
    });
    // hover marker
    if (hoverT != null && !thumb) {
      const mark = (rows, color) => { if (!rows.length) return; let best = rows[0]; for (const r of rows) if (r.x != null && Math.abs(r.t - hoverT) < Math.abs(best.t - hoverT)) best = r;
        if (best.x == null) return; const [px, py] = P(best.x, best.y);
        c.fillStyle = color; c.strokeStyle = css("--surface-3"); c.lineWidth = 2; c.beginPath(); c.arc(px, py, 5, 0, 7); c.fill(); c.stroke(); };
      mark(fdr, "#d4d4d4"); if (tracks[0]) mark(tracks[0].rows, hue);
    }
    return { P, inv: (px, py) => [x0 + (px - ox) / k, y0 + (H - py - oy) / k], k };
  }

  // ------------------------------------------------------------------ time charts
  const vband = { // shade the crew-replay window
    id: "replayShade",
    beforeDatasetsDraw(chart, _a, o) {
      const t1 = chart.options.plugins.replayShade && chart.options.plugins.replayShade.t1; if (!t1) return;
      const { top, bottom } = chart.chartArea, x0 = chart.scales.x.getPixelForValue(0), x1 = chart.scales.x.getPixelForValue(t1), c = chart.ctx;
      c.save(); c.fillStyle = "rgba(255,255,255,.035)"; c.fillRect(x0, top, x1 - x0, bottom - top);
      c.fillStyle = css("--text-muted"); c.font = "10px Geist Mono, monospace"; c.fillText("crew replay", x0 + 4, top + 10); c.restore(); void o;
    },
  };
  const hband = { // horizontal band (best-glide speed band)
    id: "hband",
    beforeDatasetsDraw(chart) {
      const b = chart.options.plugins.hband; if (!b || b.y0 == null) return;
      const { left, right } = chart.chartArea, y0 = chart.scales.y.getPixelForValue(b.y0), y1 = chart.scales.y.getPixelForValue(b.y1), c = chart.ctx;
      c.save(); c.fillStyle = colors.alpha(css("--series-1"), 0.10); c.fillRect(left, y1, right - left, y0 - y1);
      c.fillStyle = css("--text-muted"); c.font = "10px Geist Mono, monospace"; c.textAlign = "right"; c.fillText(b.label || "", right - 4, y1 + 11); c.restore();
    },
  };
  const hoverLine = {
    id: "hoverLine",
    afterDatasetsDraw(chart) {
      if (S.hoverT == null || (chart.tooltip && chart.tooltip.getActiveElements().length)) return;
      const x = chart.scales.x.getPixelForValue(S.hoverT), { top, bottom, left, right } = chart.chartArea; if (x < left || x > right) return;
      const c = chart.ctx; c.save(); c.strokeStyle = "rgba(255,255,255,.18)"; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(x, top); c.lineTo(x, bottom); c.stroke(); c.restore();
    },
  };

  const PANELS = [
    { id: "alt", title: "Altitude", unit: "ft MSL", chip: (r) => r.alt, sully: (r) => r.alt, sub: "Sully: FDR pressure alt + 306 ft (QNH)" },
    { id: "kcas", title: "Airspeed", unit: "kt", chip: (r) => r.kcas, sully: (r) => r.kcas, band: [190, 220, "best glide 190–220 kt (sim)"], sub: "Chip CAS vs Sully indicated" },
    { id: "roll", title: "Bank", unit: "deg", chip: (r) => r.roll, sully: (r) => r.roll, sub: "+ right wing down" },
    { id: "pitch", title: "Pitch", unit: "deg", chip: (r) => r.pitch, sully: (r) => r.pitch },
    { id: "aoa", title: "Angle of attack", unit: "deg", chip: (r) => r.aoa, sully: (r) => r.aoa, prot: true, sub: "Sully: raw FDR vane (reads above the NTSB-corrected 7–9° glide AoA) · env α-prot 13° clean (real A320: 8°)" },
    { id: "nz", title: "Load factor", unit: "g", chip: (r) => r.nz, sully: (r) => r.nz, thr: [{ y: 2.5, label: "+2.5 g limit" }] },
    { id: "sink", title: "Sink rate", unit: "fpm", chip: (r) => (r.vs == null ? null : -r.vs), sully: (r) => (r.vs == null ? null : -r.vs) },
  ];
  const CTRL = [
    { id: "ap", title: "Stick pitch", f: (r) => r.ap, range: [-1, 1] },
    { id: "ar", title: "Stick roll", f: (r) => r.ar, range: [-1, 1] },
    { id: "flap", title: "Flap lever", f: (r) => r.flap, range: [0, 4], detent: true },
  ];

  function lineDs(label, pts, color, extra = {}) {
    return { label, data: pts, borderColor: color, backgroundColor: color, parsing: false, spanGaps: true, pointRadius: 0, ...extra };
  }
  function series(rows, f, skipReplay = false) {
    const out = [];
    for (const r of rows) { if (skipReplay && r.phase === "replay") continue; const y = f(r); if (r.t != null) out.push({ x: r.t, y: y == null ? null : y }); }
    return out;
  }

  function chartOpts(xmax, p = {}) {
    return {
      responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: "nearest", axis: "x", intersect: false },
      onHover: (e, _els, chart) => { const t = chart.scales.x.getValueForPixel(e.x); setHover(t >= 0 && t <= xmax ? t : null); },
      scales: {
        x: { type: "linear", min: 0, max: xmax, ticks: { maxTicksLimit: 8, callback: (v) => `${v}s` } },
        y: { ...(p.y || {}), ticks: { maxTicksLimit: 5, ...(p.yticks || {}) },
          ...(p.ticksAt ? { afterBuildTicks: (ax) => { ax.ticks = p.ticksAt.map((v) => ({ value: v })); } } : {}) },
      },
      plugins: { replayShade: { t1: p.replay || 0 }, hband: p.hband || {}, thresholds: { lines: p.thr || [] },
        tooltip: { callbacks: { title: (items) => (items.length ? `t = ${items[0].parsed.x.toFixed(1)} s` : "") } } },
    };
  }

  let hoverRaf = 0;
  function setHover(t) {
    if (S.hoverT === t) return; S.hoverT = t;
    cancelAnimationFrame(hoverRaf);
    hoverRaf = requestAnimationFrame(() => {
      renderMap(); Object.values(S.charts || {}).forEach((ch) => ch && ch.draw());
    });
  }

  // ------------------------------------------------------------------ rendering
  function mount(el) {
    S.el = el;
    el.innerHTML = `
<style>
#view-flights .fl-top { display:grid; grid-template-columns: minmax(0,1.6fr) minmax(300px,1fr); gap:12px; }
#view-flights .map-wrap { position:relative; height: 560px; border-radius: var(--radius-sm); overflow:hidden; }
#view-flights .map-wrap canvas { width:100%; height:100%; display:block; cursor: crosshair; }
#view-flights .side { display:flex; flex-direction:column; gap:12px; min-width:0; }
#view-flights .kv { display:grid; grid-template-columns: 1fr auto auto auto; gap: 6px 14px; font-size: 13px; align-items: baseline; }
#view-flights .kv .h { font-size: 11px; color: var(--text-muted); }
#view-flights .kv .n { font-family: var(--mono); text-align: right; }
#view-flights .chk { font-size: 12px; white-space: nowrap; }
#view-flights .chk.ok { color: var(--good); } #view-flights .chk.bad { color: var(--critical); } #view-flights .chk.na { color: var(--text-muted); }
#view-flights .outcome { display:flex; align-items:center; gap:10px; margin-bottom: 8px; }
#view-flights .outcome .big { font-size: 20px; font-weight: 600; letter-spacing: -0.02em; text-transform: capitalize; }
#view-flights .strip { display:grid; grid-auto-flow: column; grid-auto-columns: minmax(150px, 1fr); gap: 10px; overflow-x:auto; padding-bottom: 4px; }
#view-flights .frame { background: var(--surface-2); border:1px solid var(--border); border-radius: 10px; padding: 8px; cursor:pointer; min-width:0; }
#view-flights .frame:hover { border-color: var(--border-strong); }
#view-flights .frame.sel { border-color: rgba(57,135,229,.6); box-shadow: var(--glow); }
#view-flights .frame.missing { opacity: .45; cursor: default; }
#view-flights .frame canvas { width:100%; height:110px; display:block; border-radius: 6px; }
#view-flights .frame .fl { display:flex; justify-content:space-between; font-size: 11px; margin-top: 6px; color: var(--text-secondary); gap: 6px; }
#view-flights .mult { display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 12px; }
#view-flights .ctrl { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 12px; }
#view-flights .chart-box { height: 190px; }
#view-flights .ctrl .chart-box { height: 140px; }
#view-flights .stats { display:grid; grid-template-columns: 1fr auto auto; gap: 6px 14px; font-size: 13px; }
#view-flights .stats .n { font-family: var(--mono); text-align: right; }
#view-flights .note { font-size: 12px; color: var(--text-muted); margin-top: 8px; }
#view-flights .seg { max-width: 100%; overflow-x: auto; flex-wrap: nowrap; }
#view-flights .seg button { flex: none; }
#view-flights select { max-width: 100%; }
#view-flights .card-head { flex-wrap: wrap; }
#view-flights .kv, #view-flights .stats { min-width: 0; }
@media (max-width: 1000px) { #view-flights .fl-top { grid-template-columns: 1fr; } #view-flights .map-wrap { height: 420px; } }
@media (max-width: 720px) { #view-flights .mult, #view-flights .ctrl { grid-template-columns: 1fr; } #view-flights .map-wrap { height: 340px; } }
</style>
<div class="section-head"><div><h2>Eval flights</h2>
  <p>Deterministic policy, exact NTSB start state, 5 eval seeds. Recorded at the end of every curriculum stage and at the end of each run. Chip is drawn in the cell's color, solid. Sully's real flight from the FDR is gray and dashed. In 35 s-delay cells, the first 35 s are the real crew's inputs replayed (white dotted).</p></div></div>
<div class="controls" id="fl-controls"></div>
<div id="fl-empty"></div>
<div class="fl-top">
  <div class="card"><div class="card-head"><div><div class="card-title">Ground track</div><div class="card-sub" id="fl-map-sub">1:1 local metres · hover to scrub</div></div><div id="fl-map-legend"></div></div>
    <div class="map-wrap"><canvas id="fl-map" aria-label="Ground track map"></canvas></div></div>
  <div class="side">
    <div class="card" id="fl-td"></div>
    <div class="card" id="fl-beh"></div>
  </div>
</div>
<div class="section-head"><div><h3>Across the curriculum</h3><p id="fl-strip-sub">Same cell and seed at the end of each stage: what each stage taught.</p></div></div>
<div class="strip" id="fl-strip"></div>
<div class="section-head"><div><h3>Flight state vs time</h3><p>Shared time axis from the bird strike (t = 0). Hover any chart to locate the aircraft on the map.</p></div><div id="fl-ts-legend"></div></div>
<div class="mult" id="fl-mult"></div>
<div class="section-head"><div><h3>Chip's inputs</h3><p>Sidestick and flap lever as commanded (5 Hz decisions, each held for 2 sim steps). Orange marks stick saturation (|a| &gt; 0.98): bang-bang control is a classic sign that the policy is exploiting the sim.</p></div></div>
<div class="ctrl" id="fl-ctrl"></div>`;
    S.charts = {};
    const mult = el.querySelector("#fl-mult");
    PANELS.forEach((p) => mult.appendChild(App.el(`<div class="card"><div class="card-head"><div><div class="card-title">${p.title} <span class="muted" style="font-weight:400">${p.unit}</span></div>${p.sub ? `<div class="card-sub">${p.sub}</div>` : ""}</div></div><div class="chart-box"><canvas id="fl-c-${p.id}"></canvas></div></div>`)));
    const ctrl = el.querySelector("#fl-ctrl");
    CTRL.forEach((p) => ctrl.appendChild(App.el(`<div class="card"><div class="card-head"><div><div class="card-title">${p.title}</div><div class="card-sub" id="fl-cs-${p.id}"></div></div></div><div class="chart-box"><canvas id="fl-k-${p.id}"></canvas></div></div>`)));
    [...el.querySelectorAll("#fl-mult canvas, #fl-ctrl canvas")].forEach((cv) => cv.addEventListener("mouseleave", () => setHover(null)));

    const map = el.querySelector("#fl-map");
    map.addEventListener("mousemove", (e) => {
      if (!S.mapGeo || !S.cur) return;
      const r = map.getBoundingClientRect(), [mx, my] = S.mapGeo.inv(e.clientX - r.left, e.clientY - r.top);
      let best = null, bd = Infinity;
      for (const row of S.cur.tracks[0] ? S.cur.tracks[0].rows : []) { const d = (row.x - mx) ** 2 + (row.y - my) ** 2; if (d < bd) { bd = d; best = row; } }
      for (const row of S.fdrRows) { if (row.x == null) continue; const d = (row.x - mx) ** 2 + (row.y - my) ** 2; if (d < bd) { bd = d; best = row; } }
      const px = Math.sqrt(bd) * S.mapGeo.k;
      setHover(best && px < 40 ? best.t : null);
    });
    map.addEventListener("mouseleave", () => setHover(null));
    S.ro = new ResizeObserver(() => { renderMap(); renderStrip(true); }); S.ro.observe(map);
    load();
  }

  async function load() {
    try {
      const [idx, fdr, scen] = await Promise.all([App.api("/api/traj_index"), App.api("/api/fdr"), App.api("/api/scenario").catch(() => null)]);
      S.scen = scen;
      const fr = fdr.lat_deg.findIndex((v) => v != null);
      if (fr >= 0) { LAT0 = fdr.lat_deg[fr]; LON0 = fdr.lon_deg[fr]; KX = Math.cos(LAT0 * Math.PI / 180) * 111320; }
      S.fdrRows = prepFdr(fdr);
      S.sully = sullyStats(S.fdrRows);
      setIndex(idx);
      S.built = true;
      await select();
    } catch (e) { S.el.querySelector("#fl-empty").innerHTML = `<div class="empty">Could not load flight data: ${fmt.esc(e.message)}</div>`; }
  }

  function setIndex(idx) {
    S.index = idx || [];
    if (!S.sel && S.index.length) {
      // default: most advanced stage of the most advanced source, preferring cells over the shared stages
      const order = (e) => STAGES.indexOf(e.stage) * 10 + (e.src === "_shared" ? 0 : 1);
      const best = S.index.slice().sort((a, b) => order(b) - order(a))[0];
      S.sel = { src: best.src, stage: best.stage, seed: best.seeds[0] };
    }
    renderControls();
  }
  const avail = (src, stage) => S.index.find((e) => e.src === src && e.stage === stage);

  function renderControls() {
    const box = S.el.querySelector("#fl-controls");
    const runs = (App.state && App.state.runs) || [];
    const srcs = (App.sharedStages(App.state).length ? [{ src: "_shared", label: "Shared · stages 1–2 (Hudson, no delay)" }] : []).concat(runs.map((r) => ({ src: r.run_id, label: App.cellLabel(r) })));
    const sel = S.sel || {};
    const stages = STAGES.filter((s) => avail(sel.src, s));
    const ent = avail(sel.src, sel.stage);
    const seeds = ent ? ent.seeds : SEEDS_DEFAULT;
    box.innerHTML = `
      <select id="fl-src" aria-label="Source">${srcs.map((s) => `<option value="${s.src}" ${s.src === sel.src ? "selected" : ""} ${S.index.some((e) => e.src === s.src) ? "" : "disabled"}>${fmt.esc(s.label)}${S.index.some((e) => e.src === s.src) ? "" : " (no flights yet)"}</option>`).join("")}</select>
      <div class="seg" role="group" aria-label="Stage">${stagesNow().map((s) => `<button data-stage="${s}" aria-pressed="${s === sel.stage}" ${stages.includes(s) ? "" : "disabled style='opacity:.35;cursor:default'"}>${STAGE_LABEL[s]}</button>`).join("")}</div>
      <div class="seg" role="group" aria-label="Seed">${seeds.map((s) => `<button data-seed="${s}" aria-pressed="${!S.compare && s === sel.seed}">${s}</button>`).join("")}
        <button data-compare="1" aria-pressed="${S.compare}" title="Overlay all eval seeds">all seeds</button></div>`;
    box.querySelector("#fl-src").onchange = (e) => {
      const src = e.target.value; const st = STAGES.filter((s) => avail(src, s));
      const stage = st.includes(S.sel.stage) ? S.sel.stage : st[st.length - 1];
      S.sel = { src, stage, seed: S.sel.seed }; renderControls(); select();
    };
    box.querySelectorAll("[data-stage]").forEach((b) => (b.onclick = () => { if (b.disabled) return; S.sel.stage = b.dataset.stage; renderControls(); select(); }));
    box.querySelectorAll("[data-seed]").forEach((b) => (b.onclick = () => { S.compare = false; S.sel.seed = +b.dataset.seed; renderControls(); select(); }));
    box.querySelector("[data-compare]").onclick = () => { S.compare = !S.compare; renderControls(); select(); };
  }

  async function select() {
    const empty = S.el.querySelector("#fl-empty");
    const sel = S.sel;
    const ent = sel && avail(sel.src, sel.stage);
    const info = runInfo(sel ? sel.src : "_shared");
    S.info = info;
    if (!ent) {
      empty.innerHTML = `<div class="card" style="margin-bottom:12px"><div class="empty" style="min-height:90px">No eval flights recorded yet. Each stage's best flight so far appears after its first eval (~50k steps), and its final flights when the stage ends. Until then, Sully's real flight is shown on its own.</div></div>`;
      S.cur = { tracks: [], info };
    } else {
      empty.innerHTML = "";
      const seeds = S.compare ? ent.seeds : [ent.seeds.includes(sel.seed) ? sel.seed : ent.seeds[0]];
      if (!S.compare) sel.seed = seeds[0];
      const tracks = (await Promise.all(seeds.map(async (sd) => {
        const t = await getTraj(sel.src, sel.stage, sd); if (!t) return null;
        return { seed: sd, rows: t.rows, outcome: await outcomeFor(sel.src, sel.stage, sd) };
      }))).filter(Boolean);
      S.cur = { tracks, info };
    }
    renderMap(); renderTimeSeries(); renderTouchdown(); renderBehaviour(); renderStrip();
  }

  function renderMap() {
    const cv = S.el && S.el.querySelector("#fl-map"); if (!cv || !S.fdrRows) return;
    const cur = S.cur || { tracks: [], info: runInfo("_shared") };
    const bi = (S.index || []).find((e) => e.src === S.sel.src && e.stage === S.sel.stage && e.best) || {};
    S.mapGeo = drawMap(cv, { tracks: cur.tracks, fdr: S.fdrRows, variant: cur.info.variant, hoverT: S.hoverT,
      route: bi.best && bi.best.route, routeCaptured: bi.best && bi.best.route_captured });
    const hue = colors.variant(cur.info.variant);
    const items = [{ label: `Chip · ${cur.info.label}`, color: hue }, { label: "Sully (FDR)", color: "#d4d4d4", dash: true }];
    if (cur.info.fairness !== "nodelay") items.push({ label: "crew replay (35 s)", color: "#ffffff", dash: true });
    App.legend(S.el.querySelector("#fl-map-legend"), items);
    const sub = S.el.querySelector("#fl-map-sub");
    const tr = cur.tracks[0];
    sub.textContent = tr ? `${STAGE_LABEL[S.sel.stage]} · seed ${S.compare ? "all" : tr.seed} · ${fmt.num(tr.rows[tr.rows.length - 1].t, 1)} s flown · hover to scrub` : "1:1 local metres · Sully's flight only";
  }

  function renderTimeSeries() {
    const cur = S.cur, hue = colors.variant(cur.info.variant);
    const tEnd = Math.max(215, ...cur.tracks.map((t) => t.rows[t.rows.length - 1].t || 0));
    const xmax = Math.ceil(tEnd / 10) * 10;
    const replay = cur.tracks[0] ? (cur.tracks[0].rows.filter((r) => r.phase === "replay").slice(-1)[0] || {}).t || 0 : 0;
    const sullyRows = S.fdrRows.filter((r) => r.t <= 211);
    const SULLY = "#bdbdbd";
    PANELS.forEach((p) => {
      const ds = [];
      if (p.prot && cur.tracks[0]) ds.push(lineDs("α-prot (env FBW)", series(cur.tracks[0].rows, (r) => r.aprot), colors.alpha(css("--warning"), 0.8), { borderDash: [4, 4], borderWidth: 1.25, tension: 0 }));
      ds.push(lineDs("Sully", series(sullyRows, p.sully), SULLY, { borderDash: [6, 5], borderWidth: 1.5 }));
      cur.tracks.forEach((t, i) => ds.push(lineDs(cur.tracks.length > 1 ? `Chip s${t.seed}` : "Chip", series(t.rows, p.chip), colors.alpha(hue, i === 0 ? 1 : 0.45),
        { borderWidth: i === 0 ? 2 : 1.25, tooltipFormat: (v) => fmt.num(v, Math.abs(v) >= 100 ? 0 : 1) })));
      ds.forEach((d) => d.tooltipFormat = d.tooltipFormat || ((v) => fmt.num(v, Math.abs(v) >= 100 ? 0 : 1)));
      const cv = S.el.querySelector(`#fl-c-${p.id}`);
      const cfg = { type: "line", data: { datasets: ds }, options: chartOpts(xmax, {
        replay, thr: p.thr ? p.thr.map((t) => ({ ...t, color: colors.alpha(css("--warning"), 0.7) })) : [],
        hband: p.band ? { y0: p.band[0], y1: p.band[1], label: p.band[2] } : {} }), plugins: [vband, hband, hoverLine] };
      S.charts[p.id] = App.chart(cv, cfg);
    });
    const leg = [{ label: "Chip", color: hue }, { label: "Sully (FDR)", color: SULLY, dash: true }];
    App.legend(S.el.querySelector("#fl-ts-legend"), leg);

    // controls
    const t0 = cur.tracks[0];
    CTRL.forEach((p) => {
      const cv = S.el.querySelector(`#fl-k-${p.id}`);
      const sub = S.el.querySelector(`#fl-cs-${p.id}`);
      if (!t0) { const ch = window.Chart && window.Chart.getChart(cv); if (ch) ch.destroy(); sub.textContent = "no Chip flight selected"; return; }
      const pts = series(t0.rows, p.f, true);
      const warn = css("--serious");
      const ds = [lineDs(p.title, pts, hue, {
        stepped: true, tension: 0, borderWidth: 1.5,
        segment: p.detent ? {} : { borderColor: (ctx) => (Math.abs(ctx.p1.parsed.y) > 0.98 ? warn : undefined) },
        tooltipFormat: (v) => (p.detent ? `detent ${v}` : fmt.num(v, 2)) })];
      if (!p.detent) {
        const n = pts.filter((q) => q.y != null).length, s = pts.filter((q) => q.y != null && Math.abs(q.y) > 0.98).length;
        sub.textContent = n ? `saturated ${fmt.pct(s / n)} of the time` : "";
      } else {
        let moves = 0; for (let i = 1; i < pts.length; i++) if (pts[i].y !== pts[i - 1].y) moves++;
        sub.textContent = `${moves} detent change${moves === 1 ? "" : "s"} (Sully's crew: 1)`;
      }
      S.charts[`k-${p.id}`] = App.chart(cv, { type: "line", data: { datasets: ds }, options: chartOpts(xmax, {
        replay, y: { min: p.range[0] - (p.detent ? 0.2 : 0.1), max: p.range[1] + (p.detent ? 0.2 : 0.1) },
        ticksAt: p.detent ? [0, 1, 2, 3, 4] : [-1, 0, 1] }),
        plugins: [vband, hoverLine] });
    });
  }

  function limitsFor(variant) {
    const sc = (S.scen && S.scen.success_criteria) || {};
    if (variant === "hudson") { const h = sc.hudson_ditching || {};
      return { sink: h.touchdown_vs_fpm_max ?? 787.5, pitch: h.touchdown_pitch_deg || [9.5, 11], bank: h.wings_level_deg_max ?? 5, kcas: h.touchdown_airspeed_kt_max ?? 131.25, what: "ditching gates" }; }
    const r = sc.runway_variants || {};
    return { sink: r.touchdown_vs_fpm_max ?? 600, pitch: null, bank: r.wings_level_deg_max ?? null, kcas: null, what: "runway gates" };
  }

  function renderTouchdown() {
    const box = S.el.querySelector("#fl-td"), cur = S.cur, t = cur.tracks[0];
    if (!t) { box.innerHTML = `<div class="card-title">Touchdown</div><div class="card-sub" style="margin:4px 0 10px">Sully's contact, for reference</div>
      <div class="kv"><span class="h"></span><span class="h">Sully</span><span></span><span></span>
      <span>Sink rate</span><span class="n">${SULLY_TD.sink} fpm</span><span></span><span></span><span>Pitch</span><span class="n">${SULLY_TD.pitch}°</span><span></span><span></span>
      <span>Airspeed</span><span class="n">${SULLY_TD.kcas} kt</span><span></span><span></span><span>Bank</span><span class="n">${SULLY_TD.bank}°</span><span></span><span></span></div>`; return; }
    const rows = t.rows, ci = contactIndex(rows), r = rows[Math.max(ci - 1, 0)];
    const o = t.outcome || {};
    const lim = limitsFor(cur.info.variant);
    const sink = r.vs == null ? null : -r.vs;
    const chk = (ok) => ok == null ? `<span class="chk na">—</span>` : ok ? `<span class="chk ok">✓ within</span>` : `<span class="chk bad">✕ outside</span>`;
    const rowsHtml = [
      ["Sink rate", `${fmt.int(sink)} fpm`, `${SULLY_TD.sink} fpm`, lim.sink != null && sink != null ? chk(sink <= lim.sink) : chk(null), lim.sink != null ? `≤ ${lim.sink}` : ""],
      ["Pitch", `${fmt.num(r.pitch, 1)}°`, `${SULLY_TD.pitch}°`, lim.pitch ? chk(r.pitch >= lim.pitch[0] - 4 && r.pitch <= lim.pitch[1] + 4) : chk(null), lim.pitch ? `${lim.pitch[0]}–${lim.pitch[1]}° ±4` : ""],
      ["Airspeed", `${fmt.int(r.kcas)} kt`, `${SULLY_TD.kcas} kt`, lim.kcas != null ? chk(r.kcas <= lim.kcas) : chk(null), lim.kcas != null ? `≤ ${lim.kcas}` : ""],
      ["Bank", `${fmt.num(r.roll, 1)}°`, `${SULLY_TD.bank}°`, lim.bank != null ? chk(Math.abs(r.roll) <= lim.bank) : chk(null), lim.bank != null ? `≤ ${lim.bank}°` : ""],
    ];
    const good = o.outcome === "success";
    box.innerHTML = `
      <div class="card-head"><div><div class="card-title">First contact</div><div class="card-sub">t = ${fmt.num(r.t, 1)} s${o.how ? ` · outcome from ${o.how}` : ""}</div></div>
        <span class="pill">seed ${t.seed}</span></div>
      <div class="outcome"><span class="status ${good ? "done" : o.outcome ? "failed" : "pending"}"></span>
        <span class="big">${fmt.esc((o.outcome || "unknown").replace(/_/g, " "))}</span>
        <span class="muted" style="font-size:12px">${fmt.esc((o.reason || "").replace(/_/g, " "))}</span></div>
      <div class="kv"><span class="h"></span><span class="h" style="text-align:right">Chip</span><span class="h" style="text-align:right">Sully</span><span class="h">${lim.what}</span>
      ${rowsHtml.map(([k, a, b, c, l]) => `<span>${k}</span><span class="n">${a}</span><span class="n muted">${b}</span><span>${c} <span class="muted" style="font-size:11px">${l}</span></span>`).join("")}</div>
      <div class="note">Contact is derived from the trajectory: the last sample before the aircraft first comes within 3 ft of its lowest height. Score ${o.mean_score != null ? fmt.num(o.mean_score, 2) : "—"} (results-matrix score, no shaping).</div>`;
  }

  function renderBehaviour() {
    const box = S.el.querySelector("#fl-beh"), t = S.cur.tracks[0];
    const s = S.sully || {};
    if (!t) { box.innerHTML = `<div class="card-title">Behaviour checks</div><div class="empty" style="min-height:120px;margin-top:10px">Appears with the first eval flight.</div>`; return; }
    const b = behaviour(t.rows) || {};
    const row = (k, a, bb, flag) => `<span>${k}${flag ? ` <span class="tag TODO">check</span>` : ""}</span><span class="n">${a}</span><span class="n muted">${bb}</span>`;
    box.innerHTML = `<div class="card-head"><div><div class="card-title">Behaviour checks</div><div class="card-sub">Agent-controlled part of this flight vs Sully</div></div></div>
      <div class="stats"><span class="muted" style="font-size:11px"></span><span class="muted" style="font-size:11px;text-align:right">Chip</span><span class="muted" style="font-size:11px;text-align:right">Sully</span>
      ${row("Time above α-prot", fmt.pct(b.aoaOver, 1), "—", b.aoaOver > 0.05)}
      ${row("Max |bank|", `${fmt.num(b.maxBank, 1)}°`, `${fmt.num(s.maxBank, 1)}°`, b.maxBank > 45)}
      ${row("Max load factor", `${fmt.num(b.maxNz, 2)} g`, `${fmt.num(s.maxNz, 2)} g`, b.maxNz > 2.5)}
      ${row("In best-glide band", fmt.pct(b.band), fmt.pct(s.band), false)}
      ${row("Stick saturated", fmt.pct(b.sat, 1), "—", b.sat > 0.2)}
      ${row("Mean |Δstick| per step", fmt.num(b.jerk, 3), "—", b.jerk > 0.3)}
      ${row("Flap detent changes", fmt.int(b.flapMoves), "1", b.flapMoves > 4)}
      ${row("Agent flight time", `${fmt.num(b.dur, 0)} s`, "208 s", false)}</div>
      <div class="note">"check" marks values that usually mean a degenerate policy: bang-bang stick, flap chatter, or flying outside the envelope. Glide band: flaps 0 above 600 ft, 190–220 kt.</div>`;
  }

  // filmstrip: same cell, same seed, each stage (stages 1-2 fall back to the shared source)
  async function renderStrip(redrawOnly) {
    const box = S.el.querySelector("#fl-strip"); if (!box || !S.sel) return;
    const src = S.sel.src, seed = S.sel.seed;
    const frames = stagesNow().map((st) => {
      let e = avail(src, st), s = src;
      if (!e && (st === "control" || st === "energy")) { e = avail("_shared", st); s = "_shared"; }
      return { st, src: s, e };
    });
    if (!redrawOnly || box.children.length !== frames.length) {
      box.innerHTML = frames.map((f) => `<div class="frame ${f.e ? "" : "missing"} ${f.st === S.sel.stage && f.src === src ? "sel" : ""}" data-st="${f.st}" data-src="${f.src}">
        <canvas></canvas><div class="fl"><span>${STAGE_LABEL[f.st]}</span><span class="o mono">${f.e ? "…" : "not yet"}</span></div></div>`).join("");
      box.querySelectorAll(".frame").forEach((n) => n.onclick = () => {
        if (n.classList.contains("missing")) return;
        S.sel = { src: n.dataset.src, stage: n.dataset.st, seed: S.sel.seed }; S.compare = false; renderControls(); select();
      });
    }
    const info = runInfo(src);
    frames.forEach(async (f, i) => {
      const node = box.children[i]; if (!node) return;
      const cv = node.querySelector("canvas");
      if (!f.e) { drawMap(cv, { tracks: [], fdr: S.fdrRows, variant: info.variant, thumb: true }); return; }
      const sd = f.e.seeds.includes(seed) ? seed : f.e.seeds[0];
      const t = await getTraj(f.src, f.st, sd); if (!t) return;
      const o = await outcomeFor(f.src, f.st, sd);
      drawMap(cv, { tracks: [{ seed: sd, rows: t.rows, outcome: o }], fdr: S.fdrRows, variant: info.variant, thumb: true });
      const lab = node.querySelector(".o");
      lab.textContent = o ? `${o.outcome}` : "—";
      lab.style.color = o && o.outcome === "success" ? css("--good") : css("--text-secondary");
    });
  }

  async function update(state) {
    if (!S.built) return;
    try {
      const idx = await App.api("/api/traj_index");
      const sig = JSON.stringify(idx);
      S.metrics.forEach((v) => (v.stale = true));
      if (sig !== S.idxSig) {
        S.idxSig = sig;
        const firstEmpty = !S.index.length;
        if (firstEmpty) S.sel = null;
        setIndex(idx);
        if (firstEmpty && S.sel) select(); else renderStrip();
      }
    } catch (e) { /* server hiccup; keep last view */ }
    void state;
  }

  App.register({ id: "flights", label: "Flights", order: 3, mount, update });
})();
