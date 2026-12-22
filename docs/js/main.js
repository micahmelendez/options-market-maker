import { Chart, element, fillTable } from "./charts.js";
import { Hedger, STEPS, randomNormal } from "./model.js";

const $ = (id) => document.getElementById(id);
const load = async (name) => {
  const response = await fetch(`data/${name}.json`);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return response.json();
};
const shares = (h) => String(Math.round(100 * h));
const range = (from, to, step) => Array.from({ length: Math.round((to - from) / step) + 1 }, (_, i) => from + i * step);

async function hedging() {
  const model = new Hedger(await load("network"));
  const inputs = { spot: $("spot"), days: $("days"), held: $("held") };
  const spots = range(90, 110, 0.5);
  let month;
  let day;
  let timer;
  let view;

  const curve = new Chart($("curve-chart"), {
    label: "Line chart of shares held against the stock price, for the network and for Black-Scholes delta",
    x: { domain: [90, 110], ticks: [90, 95, 100, 105, 110], format: (v) => `$${v}`, title: "Stock price" },
    y: { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: shares },
    head: (i) => `Stock at $${spots[i].toFixed(2)}`,
    tableEvery: 4,
  });
  const path = new Chart($("month-chart"), {
    label: "Step chart of shares held on each day of a simulated month, for the network and for Black-Scholes delta",
    x: { domain: [0, STEPS], ticks: [0, 5, 10, 15, 20], format: String, title: "Trading day" },
    y: { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: shares },
    step: true,
    end: STEPS,
    head: (i) => `Day ${i}, stock at $${month.spots[i].toFixed(2)}`,
  });

  const lines = (network, textbook) => [
    { name: "Network", color: "var(--network)", values: network },
    { name: "Black-Scholes delta", color: "var(--textbook)", values: textbook },
  ];

  const refresh = () => {
    const spot = Number(inputs.spot.value);
    const days = Number(inputs.days.value);
    const held = Number(inputs.held.value) / 100;
    const layers = model.forward(model.inputs(spot, days, held));
    const hedge = layers.at(-1)[0];
    const time = `${days} ${days === 1 ? "day" : "days"}`;
    $("spot-value").textContent = `$${spot.toFixed(2)}`;
    $("days-value").textContent = days;
    $("held-value").textContent = shares(held);
    $("network-shares").replaceChildren(shares(hedge), element("small", {}, " shares"));
    $("textbook-shares").replaceChildren(shares(model.delta(spot, days)), element("small", {}, " shares"));
    $("curve-note").textContent = `With ${time} left and ${shares(held)} shares already held. Unlike Black-Scholes, its answer depends on what it holds.`;
    curve.update({
      xs: spots,
      series: lines(spots.map((s) => model.hedge(s, days, held)), spots.map((s) => model.delta(s, days))),
      marker: spots.reduce((best, s, i) => (Math.abs(s - spot) < Math.abs(spots[best] - spot) ? i : best), 0),
    });
    view?.update(layers, [`$${spot.toFixed(2)}`, time, shares(held), `${shares(hedge)} shares`]);
  };

  const drawMonth = () => path.update({ xs: range(0, STEPS - 1, 1), series: lines(month.network, month.textbook), marker: day });

  const newMonth = () => {
    month = model.month(Array.from({ length: STEPS }, randomNormal));
    const [a, b] = [month.network, month.textbook].map((h) => model.turnover(month.spots, h));
    $("month-note").textContent =
      `The network traded ${shares(a.shares)} shares and paid $${(100 * a.cost).toFixed(0)} in costs. ` +
      `Delta hedging traded ${shares(b.shares)} and paid $${(100 * b.cost).toFixed(0)}.`;
    day = undefined;
    drawMonth();
  };

  const stop = () => {
    clearInterval(timer);
    timer = undefined;
    $("play").textContent = "Play a month";
  };

  const show = () => {
    inputs.spot.value = month.spots[day];
    inputs.days.value = STEPS - day;
    inputs.held.value = 100 * (month.network[day - 1] ?? 0);
    refresh();
    drawMonth();
  };

  $("play").addEventListener("click", () => {
    if (timer) return stop();
    day = day === undefined || day >= STEPS - 1 ? 0 : day;
    show();
    $("play").textContent = "Pause";
    timer = setInterval(() => {
      if (day >= STEPS - 1) return stop();
      day += 1;
      show();
    }, 650);
  });
  $("shuffle").addEventListener("click", () => {
    const playing = Boolean(timer);
    stop();
    newMonth();
    if (playing) $("play").click();
  });
  for (const input of Object.values(inputs)) {
    input.addEventListener("input", () => {
      stop();
      refresh();
    });
  }

  newMonth();
  refresh();
  await scene($("network-stage"), async () => {
    const { NetworkView } = await import("./network3d.js");
    view = new NetworkView($("network-stage"), model);
    refresh();
  });
}

// The page still works without WebGL or the 3D library; the view says so.
async function scene(stage, start) {
  try {
    await start();
  } catch (error) {
    console.error(error);
    const note = stage.querySelector(".stage-note");
    note.textContent = "The 3D view needs WebGL and could not start in this browser. The numbers and charts still work.";
    note.hidden = false;
  }
}

async function risk() {
  const results = await load("deep_hedging");
  const markets = [
    ["gbm", "Constant volatility"],
    ["heston", "Random volatility (Heston)"],
    ["gbm, realised vol 25%", "Volatility 25%, hedged at 20%"],
  ];
  const seeds = (r) => Object.keys(r).filter((k) => k.startsWith("network")).map((k) => r[k].risk);
  const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
  const rows = [
    ["Network", (r) => mean(seeds(r)), (r) => `${Math.min(...seeds(r)).toFixed(3)} to ${Math.max(...seeds(r)).toFixed(3)}`],
    ["No-trade band, tuned", (r) => r["tuned band"].risk],
    ["No-trade band", (r) => r["Whalley-Wilmott band"].risk],
    ["Black-Scholes delta, daily", (r) => r["BS delta"].risk],
  ];
  const table = $("risk-table");
  fillTable(table, ["Risk per share", ...markets.map(([, name]) => name)], rows.map(([name, f]) => [name, ...markets.map(([key]) => f(results[key]).toFixed(3))]));
  table.querySelectorAll("tbody tr").forEach((tr, i) => {
    const note = rows[i][2];
    if (!note) return;
    tr.className = "lead";
    tr.querySelectorAll("td").forEach((td, j) => td.append(element("small", {}, note(results[markets[j][0]]))));
  });

  const cut = (key, rival) => 100 * (1 - mean(seeds(results[key])) / results[key][rival].risk);
  const textbook = markets.map(([key]) => cut(key, "BS delta"));
  const band = markets.slice(1).map(([key]) => cut(key, "tuned band"));
  const span = (x) => `${Math.min(...x).toFixed(0)}–${Math.max(...x).toFixed(0)}%`;
  $("verdict").textContent =
    `Yes: it runs ${span(textbook)} less risk than daily Black-Scholes delta hedging. The harder opponent is a no-trade band tuned to the same problem. ` +
    `With constant volatility the two are level. The network does ${span(band)} better when volatility is random or higher than expected.`;
}

async function quoting() {
  const data = await load("market_making");
  const [skew, plain] = [data["inventory skew"], data["no skew"]];
  const stats = [
    ["Average daily P&L", skew.mean.toFixed(2), `, ${plain.mean.toFixed(2)} without`],
    ["Standard deviation", skew.sd.toFixed(2), `, ${plain.sd.toFixed(2)} without`],
    ["Largest position, contracts", skew.max_inventory.toFixed(1), `, ${plain.max_inventory.toFixed(1)} without`],
  ];
  $("quoting-stats").replaceChildren(
    ...stats.map(([name, value, note]) => {
      const item = element("div");
      const dd = element("dd", {}, value);
      dd.append(element("small", {}, note));
      item.append(element("dt", {}, name), dd);
      return item;
    }),
  );
  const { bins } = data;
  const chart = new Chart($("quoting-chart"), {
    label: "Histogram of daily P&L with and without inventory skew; the skewed quotes give a much narrower distribution",
    x: { domain: [bins[0], bins.at(-1)], ticks: [-2, 0, 2, 4, 6, 8], format: (v) => String(v).replace("-", "−"), title: "Daily P&L" },
    y: { domain: [0, 0.2], ticks: [0, 0.05, 0.1, 0.15, 0.2], format: (v) => `${(100 * v).toFixed(v * 100 % 1 ? 1 : 0)}%` },
    step: true,
    fill: true,
    end: bins.at(-1),
    head: (i) => `P&L from ${bins[i].toFixed(1)} to ${bins[i + 1].toFixed(1)}`.replaceAll("-", "−"),
  });
  chart.update({
    xs: bins.slice(0, -1),
    series: [
      { name: "Inventory skew", color: "var(--network)", values: skew.share },
      { name: "No skew", color: "var(--textbook)", values: plain.share },
    ],
  });
}

async function volatility() {
  const data = await load("surface");
  const market = data.kind === "market";
  $("surface-text").textContent = market
    ? `Fitted to ${data.label.replace(",", " option quotes from")}. Mid quotes of out-of-the-money options are turned into implied vols and fitted with one SVI curve per expiry, drawn as lines; the surface joins them. Low strikes cost more in volatility terms because that is where crash protection trades.`
    : "The volatility smile produced by the Heston model that the hedging network was trained and tested on. Volatility itself moves at random and tends to rise when the stock falls, which makes low strikes more expensive. Lines mark single expiries.";
  $("surface-caption").textContent = `${data.label}. Strikes are in % of the forward. Drag to turn, point at the surface to read it.`;
  const wanted = [0.85, 0.9, 0.95, 1, 1.05, 1.1];
  fillTable(
    $("surface-table"),
    ["Days", ...wanted.map((m) => `${Math.round(100 * m)}% strike`)],
    data.days.map((d, e) => [
      String(Math.round(d)),
      ...wanted.map((m) => {
        const at = data.log_moneyness.reduce((best, k, i, ks) => (Math.abs(k - Math.log(m)) < Math.abs(ks[best] - Math.log(m)) ? i : best), 0);
        const v = data.vols[e][at];
        return v === null ? "–" : `${(100 * v).toFixed(1)}%`;
      }),
    ]),
  );
  await scene($("surface-stage"), async () => {
    const { SurfaceView } = await import("./surface3d.js");
    new SurfaceView($("surface-stage"), data);
  });
}

for (const part of [hedging, risk, quoting, volatility]) part().catch(console.error);
