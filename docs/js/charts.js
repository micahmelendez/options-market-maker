// Small SVG line and histogram charts with a shared tooltip.

const NS = "http://www.w3.org/2000/svg";
const box = document.getElementById("tooltip");

export function element(tag, attributes = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function shape(parent, tag, attributes, text) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

// rows: [{ color, value, label }]
export function showTooltip(x, y, head, rows) {
  box.replaceChildren(element("div", { class: "head" }, head));
  for (const { color, value, label } of rows) {
    const row = element("div", { class: "row" });
    if (color) row.append(element("i", { class: "line", style: `background:${color}` }));
    row.append(element("b", {}, value), element("span", {}, label));
    box.append(row);
  }
  box.hidden = false;
  const { width, height } = box.getBoundingClientRect();
  const left = x + 16 + width > innerWidth ? x - 16 - width : x + 16;
  const top = Math.min(Math.max(y - height / 2, 8), innerHeight - height - 8);
  box.style.transform = `translate(${Math.max(left, 8)}px, ${top}px)`;
}

export function hideTooltip() {
  box.hidden = true;
}

export function fillTable(table, head, rows) {
  const row = (cells, tag) => {
    const tr = element("tr");
    cells.forEach((c, i) => tr.append(element(i ? tag : "th", {}, c)));
    return tr;
  };
  const thead = element("thead");
  const tbody = element("tbody");
  thead.append(row(head, "th"));
  tbody.append(...rows.map((r) => row(r, "td")));
  table.replaceChildren(thead, tbody);
}

/**
 * options: x, y      { domain, ticks, format, title }
 *          step      hold each value until the next x
 *          fill      wash the area under each series
 *          head      tooltip heading for an x index
 *          extra     further tooltip rows for an x index
 * data:    xs, series [{ name, color, values }], marker (index into xs, optional)
 */
export class Chart {
  constructor(container, options) {
    this.options = options;
    this.container = container;
    container.classList.add("chart");
    this.legend = element("div", { class: "legend" });
    this.svg = document.createElementNS(NS, "svg");
    this.svg.setAttribute("role", "img");
    this.svg.setAttribute("tabindex", "0");
    this.svg.setAttribute("aria-label", options.label);
    const details = element("details");
    this.table = element("table");
    const scroll = element("div", { class: "scroll" });
    scroll.append(this.table);
    details.append(element("summary", {}, "Show as a table"), scroll);
    details.addEventListener("toggle", () => this.drawTable());
    this.details = details;
    container.append(this.legend, this.svg, details);

    this.svg.addEventListener("pointermove", (e) => this.hoverAt(e.clientX, e.clientY));
    this.svg.addEventListener("pointerleave", () => this.leave());
    this.svg.addEventListener("blur", () => this.leave());
    this.svg.addEventListener("keydown", (e) => this.onKey(e));
    new ResizeObserver(() => this.draw()).observe(container);
  }

  update(data) {
    this.data = data;
    this.draw();
    this.drawTable();
  }

  draw() {
    const width = this.container.clientWidth;
    if (!this.data || !width) return;
    const { xs, series, marker } = this.data;
    const { x, y, step, fill } = this.options;
    const height = 260;
    const m = { top: 10, right: 12, bottom: 44, left: 48 };
    this.sx = (v) => m.left + ((v - x.domain[0]) / (x.domain[1] - x.domain[0])) * (width - m.left - m.right);
    this.sy = (v) => height - m.bottom - ((v - y.domain[0]) / (y.domain[1] - y.domain[0])) * (height - m.top - m.bottom);
    const [bottom, top] = y.domain.map(this.sy);

    this.legend.replaceChildren(
      ...series.map((s) => {
        const item = element("span");
        item.append(element("i", { class: "line", style: `background:${s.color}` }), s.name);
        return item;
      }),
    );

    const svg = this.svg;
    svg.replaceChildren();
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("height", height);
    for (const t of y.ticks) {
      const base = t === y.domain[0];
      shape(svg, "line", { x1: m.left, x2: width - m.right, y1: this.sy(t), y2: this.sy(t), style: `stroke:var(${base ? "--axis" : "--grid"})` });
      shape(svg, "text", { x: m.left - 8, y: this.sy(t) + 4, "text-anchor": "end" }, y.format(t));
    }
    for (const t of x.ticks) shape(svg, "text", { x: this.sx(t), y: bottom + 18, "text-anchor": "middle" }, x.format(t));
    shape(svg, "text", { x: (m.left + width - m.right) / 2, y: height - 6, "text-anchor": "middle" }, x.title);

    this.cross = shape(svg, "line", { y1: top, y2: bottom, style: "stroke:var(--axis)", visibility: "hidden" });
    for (const s of series) {
      // a filled series starts and ends on the baseline, at its first and last non-zero step
      const first = fill ? s.values.findIndex((v) => v > 0) : 0;
      const last = fill ? s.values.findLastIndex((v) => v > 0) : s.values.length - 1;
      let d = "";
      for (let i = first; i <= last; i++) {
        const px = this.sx(xs[i]).toFixed(1);
        const py = this.sy(s.values[i]).toFixed(1);
        d += i > first ? (step ? `H${px}V${py}` : `L${px} ${py}`) : fill ? `M${px} ${bottom}V${py}` : `M${px} ${py}`;
      }
      if (step) d += `H${this.sx(xs[last + 1] ?? this.options.end).toFixed(1)}`;
      if (fill) {
        d += `V${bottom}`;
        shape(svg, "path", { d: `${d}Z`, style: `fill:${s.color};fill-opacity:0.1` });
      }
      shape(svg, "path", { d, style: `fill:none;stroke:${s.color};stroke-width:2;stroke-linejoin:round;stroke-linecap:round` });
    }
    this.dots = series.map((s) => shape(svg, "circle", { r: 5, visibility: "hidden", style: `fill:${s.color};stroke:var(--surface);stroke-width:2` }));
    if (marker !== undefined) this.point(marker);
  }

  point(i) {
    const { xs, series } = this.data;
    const px = this.sx(xs[i]);
    this.cross.setAttribute("x1", px);
    this.cross.setAttribute("x2", px);
    this.cross.setAttribute("visibility", "visible");
    this.dots.forEach((dot, k) => {
      dot.setAttribute("cx", px);
      dot.setAttribute("cy", this.sy(series[k].values[i]));
      dot.setAttribute("visibility", "visible");
    });
  }

  leave() {
    hideTooltip();
    this.index = undefined;
    this.draw();
  }

  hoverAt(clientX, clientY) {
    const { xs } = this.data;
    const at = clientX - this.svg.getBoundingClientRect().left;
    let best = 0;
    if (this.options.step) {
      while (best < xs.length - 1 && this.sx(xs[best + 1]) <= at) best++;
    } else {
      xs.forEach((x, i) => {
        if (Math.abs(this.sx(x) - at) < Math.abs(this.sx(xs[best]) - at)) best = i;
      });
    }
    this.inspect(best, clientX, clientY);
  }

  inspect(i, clientX, clientY) {
    this.index = i;
    this.point(i);
    const rect = this.svg.getBoundingClientRect();
    const rows = this.data.series.map((s) => ({ color: s.color, value: this.options.y.format(s.values[i]), label: s.name }));
    rows.push(...(this.options.extra?.(i) ?? []));
    showTooltip(clientX ?? rect.left + this.sx(this.data.xs[i]), clientY ?? rect.top + rect.height / 2, this.options.head(i), rows);
  }

  onKey(e) {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!move) return;
    e.preventDefault();
    const from = this.index ?? this.data.marker ?? 0;
    this.inspect(Math.min(Math.max(from + move, 0), this.data.xs.length - 1));
  }

  drawTable() {
    if (!this.details.open || !this.data) return;
    const { xs, series } = this.data;
    const every = this.options.tableEvery ?? 1;
    const rows = [];
    xs.forEach((_, i) => {
      if (i % every === 0) rows.push([this.options.head(i), ...series.map((s) => this.options.y.format(s.values[i]))]);
    });
    fillTable(this.table, [this.options.x.title, ...series.map((s) => s.name)], rows);
  }
}
