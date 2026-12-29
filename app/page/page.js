{
const D = JSON.parse(document.getElementById("payload").textContent);
const $ = id => document.getElementById(id);
// everything from the database or the language model is text, never HTML
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const LEVELS = [[50, "Good", "#34c759"], [100, "Moderate", "#ffcc00"], [150, "Unhealthy for sensitive groups", "#ff9500"],
                [200, "Unhealthy", "#ff3b30"], [300, "Very unhealthy", "#a04fc4"], [500, "Hazardous", "#8a1538"]];
// times arrive as Lahore wall clock time; reading them as UTC keeps them that way in every browser
const at = t => Date.parse(t + "Z");
const show = (t, o) => new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", ...o }).format(t);
const hour = t => new Intl.DateTimeFormat("en-US", { timeZone: "UTC", hour: "numeric" }).format(t);
const full = t => `${show(at(t), { weekday: "short", day: "numeric", month: "short" })}, ${new Intl.DateTimeFormat("en-US", { timeZone: "UTC", hour: "numeric", minute: "2-digit" }).format(at(t))}`;
const facts = list => list.map(([k, v, note]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd><dd class="note">${esc(note)}</dd></div>`).join("");
const table = (head, rows, empty) => rows.length
  ? `<table><thead><tr>${head.map(h => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map(r =>
      `<tr>${r.map(c => `<td${String(c).length > 60 ? ' class="long"' : ""}>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`
  : `<p>${esc(empty)}</p>`;
const three = a => `<div class="three"><p><b>Everyone</b>${esc(a.public)}</p><p><b>Sensitive groups</b>${esc(a.sensitive)}</p><p><b>Outdoor workers</b>${esc(a.workers)}</p></div>`;
const compass = d => ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(d / 45) % 8];

// what each reading means, shown under the chart titles
const NOTES = {
  aqi: "US EPA index from 0 (clean) to 500 (hazardous). The background shows the health levels.",
  temperature_c: "Air temperature 2 m above the ground",
  rain_probability: "Chance of more than 0.1 mm of rain in that hour. Forecast only.",
  precipitation_mm: "Rain that falls in one hour",
  humidity_pct: "Relative humidity. Fog is likely near 100%.",
  uv_index: "Strength of the sun. Use protection from 3 up.",
  wind_speed_ms: "Average speed 10 m above the ground",
  wind_direction_deg: "Where the wind blows from",
};

// ---- forecast
$("levels").innerHTML = LEVELS.map(([to, name, c], i) => `<span><i style="background:${c}"></i>${name}<small>${i ? LEVELS[i - 1][0] + 1 : 0} to ${to}</small></span>`).join("");
const levelOf = v => LEVELS.findIndex(l => Math.round(v) <= l[0]);
const day = t => show(t, { weekday: "long" });
if (D.now) {
  const n = D.now, p = D.peak, air = D.metrics[0].ahead, h = +n.time.slice(11, 13);
  $("hero").style.setProperty("--level", LEVELS[n.level][2]);
  $("hero").classList.toggle("night", h < 6 || h >= 18);
  $("aqi").textContent = n.aqi;
  $("headline").textContent = LEVELS[n.level][1];
  let best = 0;  // start of the three hours in a row with the lowest AQI
  const sum = i => air.slice(i, i + 3).reduce((s, d) => s + d[1], 0);
  for (let i = 1; i + 3 <= air.length; i++) if (sum(i) < sum(best)) best = i;
  const from = at(air[best][0]);
  $("outlook").textContent = (p.level > n.level ? `Expected to reach ${p.aqi} (${LEVELS[p.level][1].toLowerCase()}) around ${hour(at(p.time))}. `
    : `Highest in the next 24 hours: ${p.aqi} around ${hour(at(p.time))}. `)
    + (air.length > 2 ? `Lowest on ${day(from)} from ${hour(from)} to ${hour(from + 108e5)}, around ${Math.round(sum(best) / 3)}.` : "");
  $("when").textContent = `AQI at ${full(n.time)}. Forecast updated ${full(D.made)}.`;
  $("facts").innerHTML = facts([["Temperature", `${n.temperature} °C`, "Air temperature, latest hour"], ["Humidity", `${n.humidity}%`, "Relative humidity, latest hour"],
    ["Chance of rain", `${D.rain}%`, "Highest in the next 24 hours"], ["Wind", `${n.wind} m/s ${compass(n.direction)}`, "Speed and where it blows from"],
    ["UV index", n.uv, "Strength of the sun, 0 to 11+"]]);
  const of = k => Object.fromEntries(D.metrics.find(m => m.key === k).ahead), temp = of("temperature_c"), rain = of("rain_probability");
  const top = Math.max(200, ...air.map(d => d[1]));
  $("strip").innerHTML = air.map(([t, v], i) => `<div title="${LEVELS[levelOf(v)][1]}"><div class="col"><b>${Math.round(v)}</b><i style="height:${v / top * 100}%;background:${LEVELS[levelOf(v)][2]}"></i></div>
    <span>${hour(at(t))}</span><span>${Math.round(temp[t])}°</span><span class="${rain[t] >= 20 ? "wet" : ""}">${Math.round(rain[t])}%</span></div>`).join("")
    + `<p>Time<br>Temperature<br>Chance of rain</p>`;
  $("alert").innerHTML = D.active.map(a => `<div class="warn card"><i class="tag ${esc(a.level).toLowerCase()}">${esc(a.level)}</i><h2>${esc(a.facts.split(". ")[0].replace(/^\w+: /, ""))}</h2>${three(a)}</div>`).join("");
  $("charts").innerHTML = D.metrics.map((m, i) => `<div class="chart card ${i ? "" : "big"}"><h3>${esc(m.title)} <span>${esc(m.unit)}</span></h3><p class="note">${NOTES[m.key]}</p><svg role="img" aria-label="${esc(m.title)}, past and next 24 hours"></svg><div class="tip" hidden></div></div>`).join("");
  $("hours").innerHTML = table(["Time", ...D.metrics.map(m => m.title + (m.unit ? ` (${m.unit})` : ""))],
    D.metrics[0].ahead.map(([t], i) => [full(t), ...D.metrics.map(m => m.ahead[i] ? m.ahead[i][1].toFixed(m.decimals) : "")]), "");
} else {
  $("headline").textContent = "No current forecast";
  $("outlook").textContent = "The last update may have failed. Try again later.";
  document.querySelectorAll("#forecast > h2, #forecast > .note, #forecast > .key, #forecast > details, #forecast > .scroll").forEach(e => e.hidden = true);
}
if (D.report) $("report").innerHTML = `<div><h2>${esc(D.report.headline)}</h2><p class="small">${esc(full(D.report.time))}, Weather Report Agent (${esc(D.report.by)})</p></div>
  <div>${D.report.body.split(/\n+/).filter(Boolean).map(p => `<p>${esc(p)}</p>`).join("")}</div>`;
else $("report").hidden = true;

function draw(box, m, big) {
  const svg = box.querySelector("svg"), tip = box.querySelector(".tip"), W = svg.clientWidth, H = svg.clientHeight;
  if (!W) return;
  const all = [...m.past, ...m.earlier, ...m.ahead], xs = [...new Set(all.map(d => at(d[0])))].sort((a, b) => a - b), vs = all.map(d => d[1]);
  const wind = m.key === "wind_direction_deg", aqi = m.key === "aqi", x0 = m.x0 ?? xs[0], x1 = xs[xs.length - 1];
  let lo = m.key === "temperature_c" ? Math.min(...vs) : 0, hi = wind ? 360 : m.unit === "%" ? 100 : Math.max(...vs, m.key === "precipitation_mm" ? 1 : 0);
  const step = wind ? 90 : [.25, .5, 1, 2, 5, 10, 20, 25, 50, 100, 200].find(s => (hi - lo) / s <= (big ? 6 : 4)) || 100;
  lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step || step;
  if (aqi) hi = LEVELS.find(l => l[0] >= Math.max(...vs, 150))?.[0] ?? 500;
  const L = 38, R = 8, T = big ? 22 : 10, B = 26, X = t => L + (t - x0) / (x1 - x0) * (W - L - R), Y = v => H - B - (v - lo) / (hi - lo) * (H - T - B);
  const ticks = aqi ? [0, ...LEVELS.map(l => l[0])].filter(v => v <= hi) : Array.from({ length: Math.round((hi - lo) / step) + 1 }, (_, i) => lo + i * step);
  let out = "";
  if (aqi) LEVELS.forEach(([to, name, c], i) => { if (to <= hi) out += `<rect x="${L}" width="${W - L - R}" y="${Y(to)}" height="${Y(i ? LEVELS[i - 1][0] : 0) - Y(to)}" fill="${c}" opacity=".13"/>`; });
  for (const v of ticks) out += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 7}" y="${Y(v) + 4}" text-anchor="end">${wind ? compass(v) : +v.toFixed(2)}</text>`;
  const days = (x1 - x0) / 864e5, every = (days > 4 ? 24 : big && W > 700 ? 6 : big ? 12 : 24) * 36e5;
  for (let t = Math.ceil(x0 / every) * every; t <= x1; t += every) {
    if (X(t) > W - R - 22 || X(t) < L + 14) continue;
    out += `<text x="${X(t)}" y="${H - 7}" text-anchor="middle">${t % 864e5 === 0 ? show(t, { weekday: "short", day: "numeric" }) : hour(t)}</text>`;
  }
  const line = rows => rows.map((d, i) => `${i && at(d[0]) - at(rows[i - 1][0]) <= 108e5 ? "L" : "M"}${X(at(d[0])).toFixed(1)} ${Y(d[1]).toFixed(1)}`).join("");
  for (const [rows, c] of [[m.past, "p"], [m.earlier, "e"], [m.ahead, "a"]])
    out += wind ? rows.map(d => `<circle class="${c}" r="${big ? 3 : 2.5}" cx="${X(at(d[0]))}" cy="${Y(d[1])}"/>`).join("") : `<path class="${c}" d="${line(rows)}"/>`;
  if (m.ahead.length && D.now) {
    const x = X(at(D.now.time));
    out += `<line class="now-line" x1="${x}" x2="${x}" y1="${T}" y2="${H - B}"/>` + (big ? `<text class="now-text" x="${x}" y="15" text-anchor="middle">Now</text>` : "");
  }
  svg.innerHTML = out + `<line class="cross" y1="${T}" y2="${H - B}" visibility="hidden"/>`;
  const cross = svg.querySelector(".cross"), look = [m.past, m.earlier, m.ahead].map(rows => new Map(rows.map(d => [at(d[0]), d[1]])));
  const say = v => wind ? `${compass(v)} (${Math.round(v)}°)` : v.toFixed(m.decimals) + (m.unit ? " " + m.unit : "");
  svg.onpointermove = e => {
    const x = e.clientX - svg.getBoundingClientRect().left;
    const t = xs.reduce((a, b) => Math.abs(X(b) - x) < Math.abs(X(a) - x) ? b : a), px = X(t);
    cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
    tip.textContent = `${show(t, { weekday: "short" })} ${hour(t)}: ` + ["measured", "had forecast", "forecast"].map((w, i) => look[i].has(t) ? `${w} ${say(look[i].get(t))}` : "").filter(Boolean).join(", ");
    tip.hidden = false; tip.style.left = svg.getBoundingClientRect().left - box.getBoundingClientRect().left + Math.min(Math.max(px - tip.offsetWidth / 2, 0), W - tip.offsetWidth) + "px";
  };
  svg.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
}
if (D.now) { const x0 = Math.min(...D.metrics.flatMap(m => m.past.map(d => at(d[0])))); D.metrics.forEach(m => m.x0 = x0); }
const boxes = [...document.querySelectorAll("#charts .chart")];
let shown = 0;  // metric open in the accuracy section
const redraw = () => { boxes.forEach((b, i) => draw(b, D.metrics[i], i === 0)); if (D.accuracy.length) draw($("accChart"), D.accuracy[shown], true); };
const sizes = new ResizeObserver(redraw); sizes.observe($("charts")); sizes.observe($("accChart"));

function chips(box, names, pick) {
  $(box).innerHTML = names.map(n => `<button>${esc(n)}</button>`).join("");
  const all = [...$(box).children], go = i => { all.forEach((b, j) => b.setAttribute("aria-current", i === j)); pick(i); };
  all.forEach((b, i) => b.onclick = () => go(i));
  if (all.length) go(0);
}

// ---- accuracy
if (D.accuracy.length) chips("accChips", D.accuracy.map(m => m.title), i => {
  const m = D.accuracy[shown = i], unit = m.key === "aqi" ? " points" : m.key === "wind_direction_deg" ? "°" : m.unit ? " " + m.unit : "", places = m.key === "aqi" || m.decimals === 2 ? m.decimals : 1;
  const top = Math.max(m.ours, m.naive) || 1, name = m.key === "aqi" || m.key === "uv_index" ? m.title.replace("Air quality index", "AQI") : m.title;
  $("accTitle").textContent = `Average ${name === "AQI" || name === "UV index" ? name : name.toLowerCase()} error: ${m.ours.toFixed(places)}${unit}`;
  $("accBars").innerHTML = [["Our forecast", m.ours, "ours", "Average error of our model"], ["Naive baseline", m.naive, "naive", "Repeats the value from 24 hours before"]].map(([n, v, c, what]) => `<div class="row"><span>${n}<small>${what}</small></span><div class="bar"><i class="${c}" style="width:${v / top * 100}%"></i></div><span>${v.toFixed(places)}</span></div>`).join("");
  const gain = Math.round(100 * (1 - m.ours / (m.naive || 1)));
  $("accNote").textContent = `${gain > 0 ? `${gain}% lower than` : gain < 0 ? `${-gain}% higher than` : "Same as"} the baseline. Calculated on ${m.hours} live hours from the last 7 days, across all model versions used in that time.`;
  draw($("accChart"), m, true);
});
else { $("accTitle").textContent = "No finished forecasts yet"; document.querySelectorAll("#accuracy > :not(h2)").forEach(e => e.hidden = true); }

// ---- agents
$("agentList").innerHTML = D.agents.map(a => `<div class="card"><h3>${esc(a.name)}</h3><p>${esc(a.does)}</p><p><b>${esc(a.note)}</b></p><p class="small">${a.last ? esc(a.what) + " " + esc(full(a.last)) : "Not active yet"}</p></div>`).join("");
$("counts").innerHTML = facts([["Forecasts", D.counts.forecasts, "Values saved in the last 7 days, one per metric and hour"], ["Alerts", D.counts.alerts, "All alerts written so far"],
  ["LLM calls", D.counts.calls, "Requests to the language model that writes the texts"], ["Failed calls", D.counts.failures, "Calls without a usable reply"]]);
$("alerts").innerHTML = D.alerts.map(a => `<details><summary><i class="tag ${esc(a.level).toLowerCase()}">${esc(a.level)}</i><span>${esc(a.facts.replace(/^\w+: /, ""))} <span class="small">${esc(full(a.time))}</span></span></summary>${three(a)}</details>`).join("") || "<p>No alerts so far.</p>";
$("failures").innerHTML = table(["Time", "Agent", "Model", "Attempt", "Status", "Handled by", "Error"], D.failures.map(f => [full(f.time), f.agent, f.model, f.attempt, f.status, f.handled_by, f.error]), "No failed calls.");
$("calls").innerHTML = table(["Time", "Agent", "Model", "Attempt", "Status", "Time taken"], D.calls.map(c => [full(c.time), c.agent, c.model, c.attempt, c.status, `${(c.latency_ms / 1000).toFixed(1)} s`]), "No calls so far.");

// ---- drift
const V = D.drift, driftRows = rows => rows.map(d => [full(d.time), d.metric, d.type, d.score, d.threshold, d.action, d.detail]);
const driftHead = ["Time", "Metric", "Type", "Score", "Limit", "Action", "Detail"];
$("driftTitle").textContent = !V.last ? "No drift checks yet" : V.events.length ? `Drift detected in ${V.events.length} of ${V.logged} checks` : "No drift detected yet";
$("driftNote").textContent = V.last ? `Last checked ${full(V.last)}. Ongoing drift is logged at every check. Bars show the score as a percentage of its limit, and anything past the line is drift.` : "";
const driftBars = rows => {
  const top = Math.max(110, ...rows.map(r => r.share));
  return rows.map(r => `<div class="row" title="${esc(r.detail)}"><span>${esc(r.metric)}</span><div class="bar"><i class="${r.share > 100 ? "over" : ""}" style="width:${r.share / top * 100}%"></i><b class="limit" style="left:${100 / top * 100}%"></b></div><span>${Math.round(r.share)}%</span></div>`).join("") || "<p>Not available yet. It needs 48 hours of results from the current model.</p>";
};
$("driftData").innerHTML = driftBars(V.latest.filter(r => r.type === "data"));
$("driftModel").innerHTML = driftBars(V.latest.filter(r => r.type === "model"));
$("few").textContent = V.few ? "Based on less than 48 hours of results, so these scores do not trigger training." : "";
$("events").innerHTML = table(driftHead, driftRows(V.events), "No drift events yet.");
$("checks").innerHTML = table(driftHead, driftRows(V.checks), "None yet.");

// ---- why, data
chips("whyChips", D.why.map(w => w.title), i => {
  const w = D.why[i], top = w.inputs[0][1];
  $("whyBars").innerHTML = w.inputs.map(([n, s]) => `<div class="row"><span>${esc(n)}</span><div class="bar"><i style="width:${s / top * 100}%"></i></div><span>${s.toFixed(1)}%</span></div>`).join("");
  $("whyNote").textContent = `Model: ${w.model}. ${w.model === "SARIMAX" ? "Calculated from its coefficients, because SHAP does not support SARIMAX." : "Calculated with SHAP."} Updated ${full(w.time)}.`;
});
if (!D.why.length) $("whyNote").textContent = "No explanations saved yet.";
chips("edaChips", D.eda.map(e => e.name), i => {
  $("eda").innerHTML = D.eda[i].charts.map(c => `<figure class="card"><figcaption>${esc(c.text)}</figcaption><p class="note">${esc(c.label)}</p><img alt="${esc(c.text)}" src="${c.image}"></figure>`).join("");
});

// ---- sections
const tabs = [...document.querySelectorAll("nav button")], pill = $("pill");
const movePill = slide => {
  const b = tabs.find(t => t.getAttribute("aria-current") === "true");
  if (!slide) pill.style.transition = "none";
  pill.style.width = b.offsetWidth + "px";
  pill.style.transform = `translateX(${b.offsetLeft}px)`;
  if (!slide) { pill.offsetWidth; pill.style.transition = ""; }
};
const open = name => {
  tabs.forEach(b => { b.setAttribute("aria-current", b.dataset.tab === name); $(b.dataset.tab).hidden = b.dataset.tab !== name; });
  $("hero").classList.toggle("mini", name !== "forecast");
  scrollTo(0, 0);
  redraw();
  movePill(true);
};
tabs.forEach(b => b.onclick = () => open(b.dataset.tab));
open("forecast");
movePill(false);
// the buttons change size when the font loads or the window is resized
const navSizes = new ResizeObserver(() => movePill(false));
tabs.forEach(b => navSizes.observe(b));
navSizes.observe(document.querySelector("nav"));
}
