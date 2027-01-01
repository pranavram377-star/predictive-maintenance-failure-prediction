const $ = id => document.getElementById(id);
let selected, request = 0;

async function get(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Could not load ${url} (${r.status}). Check that training has run.`);
  return r.json();
}
const atParam = () => $("at").value ? "at=" + encodeURIComponent($("at").value.replace("T", " ") + ":00") : "";

function chart(title, values, limit) {
  const all = limit === undefined ? values : [0, 1];
  const min = Math.min(...all), span = Math.max(...all) - min || 1;
  const y = v => 100 - ((v - min) / span) * 95;
  const pts = values.map((v, i) => `${(i / Math.max(values.length - 1, 1)) * 1000},${y(v)}`).join(" ");
  const mark = limit === undefined ? "" : `<line x1="0" x2="1000" y1="${y(limit)}" y2="${y(limit)}"/>`;
  return `<figure><figcaption>${title}: latest ${values.at(-1).toFixed(2)}, range ${Math.min(...values).toFixed(2)} to ${Math.max(...values).toFixed(2)}</figcaption>
    <svg viewBox="0 0 1000 105" preserveAspectRatio="none" role="img" aria-label="${title} trend"><polyline points="${pts}"/>${mark}</svg></figure>`;
}

let threshold = 0.5;
async function show(id) {
  selected = id;
  const mine = ++request;
  const d = await get(`/api/machines/${id}?hours=${$("hours").value}&${atParam()}`);
  if (mine !== request) return;
  const h = d.history;
  $("title").textContent = `Machine ${id}`;
  $("indicator").textContent = `Health ${d.health}/100. Failure probability (next 24 h) ${(d.probability * 100).toFixed(1)}%. ${d.action}.`;
  $("charts").innerHTML = chart("Failure probability (dashed line is alert threshold)", h.map(r => r.probability), threshold) +
    [["temperature", "Temperature (°C)"], ["vibration", "Vibration (mm/s)"], ["pressure", "Pressure (kPa)"], ["rpm", "Speed (rpm)"]]
      .map(([k, label]) => chart(label, h.map(r => r[k]))).join("");
  const odd = h.filter(r => r.anomaly).slice(-8).reverse();
  $("anomalies").innerHTML = odd.length ? odd.map(r => `<li>${r.timestamp}: ${r.temperature.toFixed(1)} °C, ${r.vibration.toFixed(2)} mm/s</li>`).join("") : "<li>None in this window.</li>";
  document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-current", b.dataset.id == id));
}

async function load() {
  try {
    $("error").textContent = "";
    const [fleet, m] = await Promise.all([get(`/api/machines?${atParam()}`), get("/api/metrics")]);
    threshold = m.threshold;
    $("fleet").innerHTML = fleet.map(x => `<button class="${x.status}" data-id="${x.machine_id}"><span>Machine ${x.machine_id}</span><span>${x.status} ${(x.probability * 100).toFixed(0)}%</span></button>`).join("");
    $("metrics").innerHTML = ["accuracy", "precision", "recall", "f1", "roc_auc"].map(k => `<div><dt>${k.replace("_", "-")}</dt><dd>${m[k].toFixed(3)}</dd></div>`).join("");
    await show(selected ?? fleet[0].machine_id);
  } catch (e) { $("error").textContent = e.message; }
}
$("fleet").onclick = e => { const b = e.target.closest("button"); if (b) show(+b.dataset.id).catch(x => $("error").textContent = x.message); };
$("hours").onchange = () => show(selected).catch(x => $("error").textContent = x.message);
$("at").onchange = load;
load();
