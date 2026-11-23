/* Assumptions tab: human decisions, sim-to-real gaps, design assumptions ([A]), open items / TODOs.
 * Source: /api/assumptions (tagged lines from scenario/env/reward/train yamls + Summary_episode_1.md).
 * All text is data from files: escaped with App.fmt.esc before it reaches the DOM (markdown goes through marked
 * on escaped-safe input only where it is our own decisions file). */
(function () {
  const E = (s) => App.fmt.esc(s);
  const STYLE = `
  #view-assumptions .strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 16px; }
  #view-assumptions .strip .kpi .value { font-size: 24px; }
  #view-assumptions .strip .kpi { position: relative; overflow: hidden; }
  #view-assumptions .strip .kpi::after { content: ""; position: absolute; inset: auto 0 0 0; height: 2px; background: var(--c, var(--border-strong)); opacity: .8; }
  #view-assumptions .dec { border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface-1); padding: 14px 16px; position: relative; overflow: hidden; }
  #view-assumptions .dec::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: linear-gradient(var(--series-1), var(--series-7)); }
  #view-assumptions .dec .n { font-family: var(--mono); font-size: 11px; color: var(--text-muted); }
  #view-assumptions .dec h3 { font-size: 15px; margin: 2px 0 2px; }
  #view-assumptions .dec .when { font-size: 11px; font-family: var(--mono); color: var(--text-muted); margin-bottom: 6px; }
  #view-assumptions .dec .md { font-size: 13px; } #view-assumptions .dec .md ul { margin: 6px 0 0; } #view-assumptions .dec .md li { margin: 3px 0; }
  #view-assumptions .dec .md p { margin: 6px 0; }
  #view-assumptions details.more { border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface-1); margin-top: 8px; }
  #view-assumptions details.more summary { cursor: pointer; padding: 12px 16px; font-weight: 600; list-style: none; display: flex; justify-content: space-between; }
  #view-assumptions details.more summary::-webkit-details-marker { display: none; }
  #view-assumptions details.more summary .chev { color: var(--text-muted); transition: transform .15s; }
  #view-assumptions details.more[open] summary .chev { transform: rotate(90deg); }
  #view-assumptions details.more .md { padding: 0 16px 14px; font-size: 13px; }
  #view-assumptions .gap { border: 1px solid var(--border); border-radius: 10px; background: var(--surface-1); padding: 12px 14px; display: grid; gap: 6px; }
  #view-assumptions .gap .head { font-weight: 600; font-size: 13px; }
  #view-assumptions .gap .txt { font-size: 12.5px; color: var(--text-secondary); }
  #view-assumptions .gap .imp { font-size: 12px; color: var(--text-primary); display: flex; gap: 6px; align-items: baseline; }
  #view-assumptions .gap .imp b { font-family: var(--mono); font-size: 10px; letter-spacing: .06em; text-transform: uppercase; font-weight: 500; padding: 1px 6px; border-radius: 5px; white-space: nowrap; }
  #view-assumptions .imp.against b { color: #8fd3b6; background: rgba(25,158,112,.12); }
  #view-assumptions .imp.favours b { color: #f0b37e; background: rgba(236,131,90,.14); }
  #view-assumptions .imp.neutral b { color: var(--text-secondary); background: var(--surface-2); }
  #view-assumptions .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  #view-assumptions .chip { appearance: none; font: inherit; font-size: 12px; cursor: pointer; padding: 4px 10px; border-radius: 999px;
    background: var(--surface-1); color: var(--text-secondary); border: 1px solid var(--border); }
  #view-assumptions .chip[aria-pressed="true"] { color: var(--text-primary); background: var(--surface-2); border-color: var(--border-strong); }
  #view-assumptions .chip .c { font-family: var(--mono); color: var(--text-muted); margin-left: 4px; }
  #view-assumptions input[type="search"] { min-width: 220px; flex: 1; max-width: 360px; }
  #view-assumptions td.key { font-family: var(--mono); font-size: 12px; color: var(--text-primary); white-space: nowrap; }
  #view-assumptions td.val { font-family: var(--mono); font-size: 12px; white-space: nowrap; }
  #view-assumptions td.src { color: var(--text-secondary); font-size: 12.5px; overflow-wrap: anywhere; }
  #view-assumptions td.loc button { all: unset; cursor: pointer; font-family: var(--mono); font-size: 11px; color: var(--text-muted); border-bottom: 1px dashed var(--border-strong); white-space: nowrap; }
  #view-assumptions td.loc button:hover { color: var(--text-primary); }
  #view-assumptions td code.v, #view-assumptions .todo code.v { font-family: var(--mono); font-size: 11.5px; color: var(--text-primary);
    background: var(--surface-2); padding: 1px 6px; border-radius: 5px; margin-right: 4px; overflow-wrap: anywhere; }
  #view-assumptions .scroll { max-height: 520px; overflow: auto; }
  #view-assumptions table.fixed { table-layout: fixed; min-width: 760px; }
  #view-assumptions td.key, #view-assumptions td.val { white-space: normal; overflow-wrap: anywhere; }
  #view-assumptions .count { font-family: var(--mono); font-size: 12px; color: var(--text-muted); }
  #view-assumptions .todo > div { min-width: 0; overflow-wrap: anywhere; }
  #view-assumptions .todo { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 10px; padding: 9px 10px; border-radius: 8px; font-size: 13px; color: var(--text-secondary); }
  #view-assumptions .todo:hover { background: var(--surface-2); }
  #view-assumptions .todo.human { background: rgba(250,178,25,.06); border: 1px solid rgba(250,178,25,.25); }
  #view-assumptions .todo .who { font-family: var(--mono); font-size: 10px; padding: 1px 6px; border-radius: 5px; height: fit-content; white-space: nowrap;
    border: 1px solid var(--border-strong); color: var(--text-muted); }
  #view-assumptions .todo.human .who { color: var(--warning); border-color: rgba(250,178,25,.5); }
  #view-assumptions .todo .where { font-family: var(--mono); font-size: 11px; color: var(--text-muted); }
  #view-assumptions .fhead { display: flex; justify-content: space-between; align-items: baseline; margin: 14px 0 6px; }
  #view-assumptions .fhead .f { font-family: var(--mono); font-size: 12px; color: var(--text-primary); }
  @media (max-width: 720px) { #view-assumptions input[type="search"] { min-width: 0; max-width: none; width: 100%; }
  }`;

  const FILE_SHORT = (f) => f.split("/").pop();
  const tagClass = (t) => (/^\[A/.test(t || "") ? "A" : /^\[V/.test(t || "") ? "V" : /^\[env/.test(t || "") ? "env" : "");
  // highlight [A] / [V] / [env] / TODO markers inside already-escaped text
  const marks = (escaped) => escaped
    .replace(/\[A\]/g, '<span class="tag A">[A]</span>').replace(/\[V\]/g, '<span class="tag V">[V]</span>')
    .replace(/\[env\]/g, '<span class="tag env">[env]</span>').replace(/TODO(\([a-zA-Z ]+\))?/g, (m) => `<span class="tag TODO">${m}</span>`);

  // Implication of each fidelity gap for the AI-vs-Sully comparison, derived from the gap's own text.
  const IMPLICATIONS = [
    [/glides slightly worse|energy sink is still/i, "against", "The sim aircraft loses energy ~12% faster than the FDR: works against Chip."],
    [/bookkeeping/i, "neutral", "No aerodynamic effect: does not change outcomes."],
    [/^No fly-by-wire/i, "neutral", "Envelope protection is an approximation; limits come from assumptions, not Airbus data."],
    [/CmDe|slats/i, "neutral", "Tuned so Sully's touchdown state is reachable at all; flare authority is calibrated, not certified."],
    [/Flap travel/i, "neutral", "Flap timing matches the real flight."],
    [/windmill/i, "neutral", "Windmilling drag is folded into the drag calibration rather than modelled."],
    [/ditching hydrodynamics/i, "neutral", "Water landings are judged only by the state at contact, not by modelled damage."],
    [/polygon/i, "favours", "No buildings, shores or bridge: routes the real crew had to avoid cost Chip nothing."],
    [/no turbulence/i, "favours", "Smooth air: easier than the real day."],
    [/Cold day/i, "neutral", "Matches the day's temperature and pressure."],
    [/EMAS/i, "against", "Braking is idealised, but with no arrestor beds overrun scores are conservative."],
  ];
  // A raw YAML line "key: value   # comment" -> value (mono) + comment; list items and plain comments pass through.
  function pretty(text) {
    let t = String(text || "").replace(/^-\s+/, "").replace(/^[A-Za-z0-9_]+:\s*/, "");
    const i = t.indexOf(" #");
    if (/^#/.test(t)) return marks(E(t.replace(/^#+\s*/, "")));
    if (i > 0) {
      const v = t.slice(0, i).trim(), c = t.slice(i + 2).replace(/^#*\s*/, "");
      return `<code class="v">${E(v)}</code> <span>${marks(E(c))}</span>`;
    }
    return marks(E(t.replace(/^"|"$/g, "")));
  }
  const IMP_LABEL = { against: "against Chip", favours: "favours Chip", neutral: "neutral" };

  const state = { aFile: "all", aQuery: "", pTag: "all", pQuery: "" };
  let data = null;

  // ------------------------------------------------------------------ decisions (Summary_episode_1.md)
  function splitDecisions(md) {
    const sections = md.split(/\n(?=## )/);
    const out = { decisions: [], other: [] };
    sections.forEach((sec) => {
      const title = (sec.match(/^## (.+)/) || [])[1];
      if (!title) return;
      const body = sec.replace(/^## .+\n?/, "");
      if (/^Decisions/i.test(title)) {
        body.split(/\n(?=### )/).forEach((d) => {
          const m = d.match(/^### (.+)/);
          if (!m) return;
          const head = m[1];
          const num = (head.match(/^(\d+)\./) || [])[1];
          const when = (head.match(/\(([^)]*decided[^)]*)\)/i) || [])[1];
          const name = head.replace(/^\d+\.\s*/, "").replace(/\s*\([^)]*decided[^)]*\)/i, "");
          out.decisions.push({ num, name, when, body: d.replace(/^### .+\n?/, "") });
        });
      } else out.other.push({ title, body });
    });
    return out;
  }
  // Markdown is data: a private marked instance renders any raw HTML in it as escaped text (no live HTML).
  let M = null;
  const md = (s) => {
    if (!window.marked) return `<pre class="raw">${E(s)}</pre>`;
    if (!M) M = new window.marked.Marked({ renderer: { html: (t) => E(typeof t === "string" ? t : (t && t.text) || "") } });
    return M.parse(s || "");
  };

  // ------------------------------------------------------------------ renderers
  function strip(a, decisions) {
    const params = a.reward_parameters || [];
    const nA = params.filter((p) => tagClass(p.tag) === "A").length;
    const nV = params.filter((p) => tagClass(p.tag) === "V").length;
    const human = (a.todos || []).filter((t) => /TODO\(human\)/.test(t.text)).length + (a.open_items || []).filter((t) => /TODO\(human\)/.test(t)).length;
    const k = (label, value, sub, c) => `<div class="kpi" style="--c:${c}"><div class="label">${label}</div><div class="value">${value}</div><div class="sub">${sub}</div></div>`;
    return `<div class="strip">
      ${k("Human decisions", decisions.length, "recorded in Summary_episode_1.md", "var(--series-1)")}
      ${k("[A] assumptions", (a.tagged || []).length, `${nA} of them are reward parameters`, "var(--series-4)")}
      ${k("[V] verified params", nV, `of ${params.length} reward parameters`, "var(--series-3)")}
      ${k("Sim-to-real gaps", (a.fidelity_gaps || []).length, "env fidelity notes", "var(--series-7)")}
      ${k("Open TODOs", (a.todos || []).length + (a.open_items || []).length, `${human} need the creator`, "var(--warning)")}
    </div>`;
  }

  function decisionCards(d) {
    if (!d.decisions.length) return `<div class="empty">No decisions recorded yet</div>`;
    return `<div class="grid cols-2">${d.decisions.map((x) => `<div class="dec">
        <div class="n">DECISION ${E(x.num || "")}</div><h3>${E(x.name)}</h3>${x.when ? `<div class="when">${E(x.when)}</div>` : ""}
        <div class="md">${md(x.body)}</div></div>`).join("")}</div>` +
      d.other.map((o) => `<details class="more"><summary>${E(o.title)}<span class="chev">›</span></summary><div class="md">${md(o.body)}</div></details>`).join("");
  }

  function gaps(list) {
    return `<div class="grid cols-2">${list.map((g) => {
      const head = (g.match(/^.*?(?=[:;(]|\.\s|$)/) || [g])[0].trim().slice(0, 90);
      const imp = IMPLICATIONS.find(([re]) => re.test(g));
      return `<div class="gap"><div class="head">${E(head)}</div><div class="txt">${E(g)}</div>
        ${imp ? `<div class="imp ${imp[1]}"><b>${IMP_LABEL[imp[1]]}</b><span>${E(imp[2])}</span></div>` : ""}</div>`;
    }).join("")}</div>`;
  }

  function paramsTable(el) {
    const q = state.pQuery.toLowerCase();
    const rows = (data.reward_parameters || []).filter((p) =>
      (state.pTag === "all" || tagClass(p.tag) === state.pTag) &&
      (!q || `${p.name} ${p.src} ${p.tag}`.toLowerCase().includes(q)));
    el.querySelector("#p-count").textContent = `${rows.length} shown`;
    el.querySelector("#p-body").innerHTML = rows.length ? rows.map((p) => `<tr>
      <td class="key">${E(p.name)}</td>
      <td class="val">${E(Array.isArray(p.value) ? p.value.join(", ") : p.value)} <span class="muted">${E(p.unit && p.unit !== "-" ? p.unit : "")}</span></td>
      <td><span class="tag ${tagClass(p.tag)}">${E(p.tag)}</span></td>
      <td class="src">${marks(E(p.src))}</td></tr>`).join("") : `<tr><td colspan="4" class="muted">No match</td></tr>`;
  }

  function taggedTable(el) {
    const q = state.aQuery.toLowerCase();
    const rows = (data.tagged || []).filter((t) => (state.aFile === "all" || t.file === state.aFile) &&
      (!q || `${t.key} ${t.text}`.toLowerCase().includes(q)) && !/^#\s*Tags:/.test(t.text));
    el.querySelector("#a-count").textContent = `${rows.length} shown`;
    el.querySelector("#a-body").innerHTML = rows.length ? rows.map((t) => `<tr>
      <td class="loc"><button data-path="${E(t.file)}" title="open ${E(t.file)}">${E(FILE_SHORT(t.file))}:${E(t.line)}</button></td>
      <td class="key">${E(t.key || "—")}</td>
      <td class="src">${pretty(t.text)}</td></tr>`).join("") : `<tr><td colspan="3" class="muted">No match</td></tr>`;
    el.querySelectorAll("#a-body td.loc button").forEach((b) => b.addEventListener("click", () => App.openDoc(b.dataset.path)));
  }

  function chips(id, items, current) {
    return `<div class="chips" id="${id}">${items.map(([v, label, n]) =>
      `<button class="chip" data-v="${E(v)}" aria-pressed="${v === current}">${E(label)}${n != null ? `<span class="c">${n}</span>` : ""}</button>`).join("")}</div>`;
  }

  function todos(a) {
    const groups = {};
    (a.todos || []).forEach((t) => (groups[t.file] = groups[t.file] || []).push({ text: t.text, where: `${FILE_SHORT(t.file)}:${t.line}`, key: t.key, file: t.file }));
    (a.open_items || []).forEach((t) => (groups["reward spec · open_items"] = groups["reward spec · open_items"] || []).push({ text: t, where: "open_items" }));
    const files = Object.keys(groups).sort((x, y) => groups[y].length - groups[x].length);
    return files.map((f) => {
      const items = groups[f].filter((t) => !/^#\s*Conventions/.test(t.text));
      if (!items.length) return "";
      items.sort((x, y) => /TODO\(human\)/.test(y.text) - /TODO\(human\)/.test(x.text));
      return `<div class="fhead"><span class="f">${E(f)}</span><span class="count">${items.length}</span></div>` + items.map((t) => {
        const human = /TODO\(human\)/.test(t.text);
        const who = (t.text.match(/TODO\(([^)]+)\)/) || [])[1] || "open";
        return `<div class="todo ${human ? "human" : ""}"><span class="who">${E(human ? "creator" : who)}</span>
          <div><div>${pretty(t.text)}</div><div class="where">${E(t.key ? `${t.key} · ` : "")}${E(t.where)}</div></div></div>`;
      }).join("");
    }).join("");
  }

  async function build(el) {
    el.innerHTML = `<div class="empty" style="margin-top:16px">Loading assumptions…</div>`;
    data = await App.api("/api/assumptions");
    const dec = splitDecisions(data.decisions_md || "");
    const files = [...new Set((data.tagged || []).map((t) => t.file))];
    const params = data.reward_parameters || [];
    const tagCount = (c) => params.filter((p) => tagClass(p.tag) === c).length;
    el.innerHTML = `
      ${strip(data, dec.decisions)}
      <div class="section-head"><div><h2>Human decisions</h2><p>What the creator decided at each gate, and why. Source: <a href="#" data-doc="Summary_episode_1.md">Summary_episode_1.md</a>.</p></div></div>
      ${decisionCards(dec)}
      <div class="section-head"><div><h2>Sim-to-real gaps</h2><p>Where the simulated A320 differs from the real one, and which way each gap leans for the "can AI beat Sully" comparison. Source: <a href="#" data-doc="rl_utils/envs/us1549_env_spec.yaml">env spec</a>.</p></div></div>
      ${gaps(data.fidelity_gaps || [])}
      ${(data.env_assumptions || []).length ? `<div class="card" style="margin-top:12px"><div class="card-head"><span class="card-title">Outcome thresholds the env had to assume</span></div>${data.env_assumptions.map((t) => `<div class="secondary" style="font-size:13px;padding:3px 0">${marks(E(t))}</div>`).join("")}</div>` : ""}
      <div class="section-head"><div><h2>Reward parameters</h2><p>Every constant in the reward spec with its provenance. <span class="tag A">[A]</span> design assumption · <span class="tag V">[V]</span> verified in a primary source · <span class="tag env">[env]</span> taken from the env code.</p></div></div>
      <div class="card">
        <div class="controls">${chips("p-tags", [["all", "All", params.length], ["A", "[A]", tagCount("A")], ["V", "[V]", tagCount("V")], ["env", "[env]", tagCount("env")]], state.pTag)}
          <input type="search" id="p-q" placeholder="Search parameters…" aria-label="Search parameters"><span class="count" id="p-count"></span></div>
        <div class="table-wrap scroll"><table class="t fixed"><colgroup><col style="width:20%"><col style="width:12%"><col style="width:13%"><col></colgroup><thead><tr><th>Parameter</th><th>Value</th><th>Tag</th><th>Rationale / source</th></tr></thead><tbody id="p-body"></tbody></table></div>
      </div>
      <div class="section-head"><div><h2>All [A] assumptions</h2><p>Every line tagged as a design assumption across the scenario, env, reward and trainer files. Click a location to open the file.</p></div></div>
      <div class="card">
        <div class="controls">${chips("a-files", [["all", "All files", (data.tagged || []).length], ...files.map((f) => [f, FILE_SHORT(f), data.tagged.filter((t) => t.file === f).length])], state.aFile)}
          <input type="search" id="a-q" placeholder="Search assumptions…" aria-label="Search assumptions"><span class="count" id="a-count"></span></div>
        <div class="table-wrap scroll"><table class="t fixed"><colgroup><col style="width:17%"><col style="width:24%"><col></colgroup><thead><tr><th>Where</th><th>Key</th><th>Assumption</th></tr></thead><tbody id="a-body"></tbody></table></div>
      </div>
      <div class="section-head"><div><h2>Open items</h2><p>Unknowns left as TODO rather than invented. Highlighted items need a decision from the creator.</p></div></div>
      <div class="card">${todos(data)}</div>`;

    paramsTable(el); taggedTable(el);
    const wire = (id, key, fn) => el.querySelectorAll(`#${id} .chip`).forEach((b) => b.addEventListener("click", () => {
      state[key] = b.dataset.v; el.querySelectorAll(`#${id} .chip`).forEach((x) => x.setAttribute("aria-pressed", String(x === b))); fn(el);
    }));
    wire("p-tags", "pTag", paramsTable); wire("a-files", "aFile", taggedTable);
    el.querySelector("#p-q").addEventListener("input", (e) => { state.pQuery = e.target.value; paramsTable(el); });
    el.querySelector("#a-q").addEventListener("input", (e) => { state.aQuery = e.target.value; taggedTable(el); });
    el.querySelectorAll("[data-doc]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); App.openDoc(a.dataset.doc); }));
  }

  App.register({
    id: "assumptions", label: "Assumptions", order: 5,
    mount(el) {
      if (!document.getElementById("style-assumptions")) {
        const st = document.createElement("style"); st.id = "style-assumptions"; st.textContent = STYLE; document.head.appendChild(st);
      }
      build(el).catch((e) => { el.innerHTML = `<div class="empty" style="margin-top:16px">Could not load assumptions: ${E(e.message)}</div>`; });
    },
    update() { /* files change only at gates; reload the page to refresh */ },
  });
})();
