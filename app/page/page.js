{
const D = JSON.parse(document.getElementById("payload").textContent);
const $ = id => document.getElementById(id);
// everything from the database or the language model is text, never HTML
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const LEVELS = [[50, "Good", "#00c853"], [100, "Moderate", "#ffd600"], [150, "Unhealthy for sensitive groups", "#ff7e00"],
                [200, "Unhealthy", "#e53935"], [300, "Very unhealthy", "#8f3f97"], [500, "Hazardous", "#7e0023"]];
// times arrive as Lahore wall clock time; reading them as UTC keeps them that way in every browser
const at = t => Date.parse(t + "Z");
const show = (t, o) => new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", ...o }).format(t);
const hour = t => new Intl.DateTimeFormat("en-US", { timeZone: "UTC", hour: "numeric" }).format(t);
const full = t => `${show(at(t), { weekday: "short", day: "numeric", month: "short" })}, ${new Intl.DateTimeFormat("en-US", { timeZone: "UTC", hour: "numeric", minute: "2-digit" }).format(at(t))}`;
const facts = list => list.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("");
const table = (head, rows, empty) => rows.length
  ? `<table><thead><tr>${head.map(h => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map(r =>
      `<tr>${r.map(c => `<td${String(c).length > 60 ? ' class="long"' : ""}>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`
  : `<p>${esc(empty)}</p>`;
const three = a => `<div class="three"><p><b>Everyone</b>${esc(a.public)}</p><p><b>Sensitive groups</b>${esc(a.sensitive)}</p><p><b>Outdoor workers</b>${esc(a.workers)}</p></div>`;
const compass = d => ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(d / 45) % 8];

// ---- forecast
if (D.now) {
  const n = D.now, p = D.peak;
  $("hero").classList.add("l" + n.level);
  const word = LEVELS[n.level][1];
  $("headline").textContent = p.level > n.level ? `${word} now, ${LEVELS[p.level][1].toLowerCase()} around ${hour(at(p.time))}`
                                               : `${word} now, no worse in the next 24 hours`;
  $("aqi").textContent = n.aqi;
  $("when").textContent = `Conditions at ${full(n.time)}. Forecast made ${full(D.made)}.`;
  const pin = (v, cls, text) => `<span class="pin ${cls} ${v < 60 ? "start" : v > 440 ? "end" : ""}" style="left:${v / 5}%">${esc(text)}</span>`;
  let from = 0;
  $("scale").innerHTML = pin(n.aqi, "up", `Now ${n.aqi}`) + `<div class="track">${LEVELS.map(([to, name, c]) => {
    const w = to - from; from = to; return `<i title="${name}" style="flex:${w};background:${c}"></i>`; }).join("")}</div>`
    + pin(p.aqi, "down", `Peak ${p.aqi} at ${hour(at(p.time))}`);
  $("facts").innerHTML = facts([["Temperature", `${n.temperature} °C`], ["Humidity", `${n.humidity}%`], ["Highest chance of rain", `${D.rain}%`],
    ["Wind", `${n.wind} m/s ${compass(n.direction)}`], ["UV index", n.uv]]);
  $("alert").innerHTML = D.active.map(a => `<div class="warn"><h2>${esc(a.facts.split(". ")[0])}</h2>${three(a)}</div>`).join("");
  $("charts").innerHTML = D.metrics.map((m, i) => `<div class="chart ${i ? "" : "big"}"><h3>${esc(m.title)} <span>${esc(m.unit)}</span></h3><svg role="img" aria-label="${esc(m.title)}, past and next 24 hours"></svg><div class="tip" hidden></div></div>`).join("");
  $("hours").innerHTML = table(["Time", ...D.metrics.map(m => m.title + (m.unit ? ` (${m.unit})` : ""))],
    D.metrics[0].ahead.map(([t], i) => [full(t), ...D.metrics.map(m => m.ahead[i] ? m.ahead[i][1].toFixed(m.decimals) : "")]), "");
} else {
  $("headline").textContent = "No current forecast";
  $("when").textContent = "The last update may have failed. Please check back later.";
  document.querySelectorAll("#forecast > h2, #forecast > .key, #forecast > details, #scale").forEach(e => e.hidden = true);
}
if (D.report) $("report").innerHTML = `<div><h2>${esc(D.report.headline)}</h2><p class="small">Written ${esc(full(D.report.time))} by the Weather Report Agent (${esc(D.report.by)})</p></div>
  <div>${D.report.body.split(/\n+/).filter(Boolean).map(p => `<p>${esc(p)}</p>`).join("")}</div>`;
else $("report").hidden = true;

function draw(box, m, big) {
  const svg = box.querySelector("svg"), tip = box.querySelector(".tip"), W = svg.clientWidth, H = svg.clientHeight;
  if (!W) return;
  const all = [...m.past, ...m.ahead], xs = all.map(d => at(d[0])), vs = all.map(d => d[1]), wind = m.key === "wind_direction_deg";
  const x0 = Math.min(...D.metrics.flatMap(k => k.past.map(d => at(d[0])))), x1 = Math.max(...xs);
  let lo = m.key === "temperature_c" ? Math.min(...vs) : 0, hi = wind ? 360 : m.unit === "%" ? 100 : Math.max(...vs, m.key === "precipitation_mm" ? 1 : 0);
  let step = wind ? 90 : [.25, .5, 1, 2, 5, 10, 20, 25, 50, 100, 200].find(s => (hi - lo) / s <= (big ? 6 : 4)) || 100;
  lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step || step;
  const L = 38, R = 8, T = 10, B = 26, X = t => L + (t - x0) / (x1 - x0) * (W - L - R), Y = v => H - B - (v - lo) / (hi - lo) * (H - T - B);
  let out = "";
  for (let v = lo; v <= hi + 1e-9; v += step) out += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 7}" y="${Y(v) + 4}" text-anchor="end">${wind ? compass(v) : +v.toFixed(2)}</text>`;
  const every = (big && W > 700 ? 6 : W > 280 ? 12 : 24) * 36e5;
  for (let t = Math.ceil(x0 / every) * every; t <= x1; t += every) {
    const mid = t % 864e5 === 0;
    out += `<text x="${Math.min(Math.max(X(t), L + 14), W - R - 18)}" y="${H - 7}" text-anchor="middle">${mid ? show(t, { weekday: "short", day: "numeric" }) : hour(t)}</text>`;
  }
  for (const [rows, c] of [[m.past, "p"], [m.ahead, "a"]])
    out += wind ? rows.map(d => `<circle class="${c}" r="3.500" cx="${X(at(d[0]))}" cy="${Y(d[1])}"/>`).join("")
                : rows.length ? `<path class="${c}" d="M${rows.map(d => `${X(at(d[0])).toFixed(1)} ${Y(d[1]).toFixed(1)}`).join("L")}"/>` : "";
  svg.innerHTML = out + `<line class="cross" y1="${T}" y2="${H - B}" visibility="hidden"/>`;
  const cross = svg.querySelector(".cross");
  svg.onpointermove = e => {
    const x = e.clientX - svg.getBoundingClientRect().left;
    let i = 0; xs.forEach((t, j) => { if (Math.abs(X(t) - x) < Math.abs(X(xs[i]) - x)) i = j; });
    const px = X(xs[i]), v = all[i][1];
    cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
    tip.textContent = `${i < m.past.length ? "" : "Forecast, "}${show(xs[i], { weekday: "short" })} ${hour(xs[i])}: ${wind ? compass(v) + ` (${Math.round(v)}°)` : v.toFixed(m.decimals) + (m.unit ? " " + m.unit : "")}`;
    tip.hidden = false; tip.style.left = Math.min(Math.max(px - tip.offsetWidth / 2, 0), W - tip.offsetWidth) + "px";
  };
  svg.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
}
const boxes = [...document.querySelectorAll(".chart")];
const redraw = () => boxes.forEach((b, i) => draw(b, D.metrics[i], i === 0));
const sizes = new ResizeObserver(redraw); sizes.observe($("charts"));

// ---- agents
$("counts").innerHTML = facts([["Forecasts, last 3 days", D.counts.forecasts], ["Alerts", D.counts.alerts], ["Language model calls", D.counts.calls], ["Failed calls", D.counts.failures]]);
$("alerts").innerHTML = D.alerts.map(a => `<details><summary>${esc(full(a.time))}: ${esc(a.facts)}</summary>${three(a)}</details>`).join("") || "<p>No alerts so far.</p>";
$("failures").innerHTML = table(["Time", "Agent", "Model", "Attempt", "Status", "Handled by", "Error"], D.failures.map(f => [full(f.time), f.agent, f.model, f.attempt, f.status, f.handled_by, f.error]), "No call has failed so far.");
$("calls").innerHTML = table(["Time", "Agent", "Model", "Attempt", "Status", "Time taken"], D.calls.map(c => [full(c.time), c.agent, c.model, c.attempt, c.status, `${(c.latency_ms / 1000).toFixed(1)} s`]), "No calls so far.");

// ---- drift
const V = D.drift, driftRows = rows => rows.map(d => [full(d.time), d.metric, d.type, d.score, d.threshold, d.action, d.detail]);
const driftHead = ["Time", "Metric", "Type", "Score", "Limit", "Action", "Detail"];
$("driftTitle").textContent = !V.last ? "No drift checks yet" : V.events.length ? `Drift found ${V.events.length} times` : "No drift found so far";
$("driftNote").textContent = V.last ? `${V.logged} checks logged, the last on ${full(V.last)}. Bars show each score as a share of its limit. Past the line counts as drift.` : "";
const driftBars = rows => {
  const top = Math.max(110, ...rows.map(r => r.share));
  return rows.map(r => `<div class="row" title="${esc(r.detail)}"><span>${esc(r.metric)}</span><div class="bar"><i style="width:${r.share / top * 100}%"></i><b class="limit" style="left:${100 / top * 100}%"></b></div><span>${Math.round(r.share)}%</span></div>`).join("") || "<p>Not enough finished forecasts yet.</p>";
};
$("driftData").innerHTML = driftBars(V.latest.filter(r => r.type === "data"));
$("driftModel").innerHTML = driftBars(V.latest.filter(r => r.type === "model"));
$("few").textContent = V.few ? "There are too few finished forecasts to judge yet, so these scores cannot raise an alarm." : "";
$("events").innerHTML = table(driftHead, driftRows(V.events), "None so far. When drift is found, the action taken is listed here.");
$("checks").innerHTML = table(driftHead, driftRows(V.checks), "None yet.");

// ---- why, data
function chips(box, names, pick) {
  $(box).innerHTML = names.map(n => `<button>${esc(n)}</button>`).join("");
  const all = [...$(box).children], go = i => { all.forEach((b, j) => b.setAttribute("aria-current", i === j)); pick(i); };
  all.forEach((b, i) => b.onclick = () => go(i));
  if (all.length) go(0);
}
chips("whyChips", D.why.map(w => w.title), i => {
  const w = D.why[i], top = w.inputs[0][1];
  $("whyBars").innerHTML = w.inputs.map(([n, s]) => `<div class="row"><span>${esc(n)}</span><div class="bar"><i style="width:${s / top * 100}%"></i></div><span>${s.toFixed(1)}%</span></div>`).join("");
  $("whyNote").textContent = `Model: ${w.model}. ${w.model === "SARIMAX" ? "SHAP does not support it, so these shares come from its coefficients." : "Measured with SHAP."} Updated ${full(w.time)}.`;
});
if (!D.why.length) $("whyNote").textContent = "No explanations saved yet.";
chips("edaChips", D.eda.map(e => e.name), i => {
  $("eda").innerHTML = D.eda[i].charts.map(c => `<figure><figcaption>${esc(c.text)}</figcaption><img alt="${esc(c.text)}" src="${c.image}"></figure>`).join("");
});

// ---- sections
const tabs = [...document.querySelectorAll("nav button")];
const open = name => {
  tabs.forEach(b => { b.setAttribute("aria-current", b.dataset.tab === name); $(b.dataset.tab).hidden = b.dataset.tab !== name; });
  $("hero").classList.toggle("mini", name !== "forecast");
  scrollTo(0, 0);
  if (name === "forecast") redraw();
};
tabs.forEach(b => b.onclick = () => open(b.dataset.tab));
open("forecast");
}
