// Implied vol surface: strike against forward, days to expiry, implied vol.
//
// Each expiry covers its own range of strikes. Between two expiries the surface runs
// between points at the same relative position in those ranges, and total variance
// is linear in time.

import * as THREE from "three";
import { hideTooltip, showTooltip } from "./charts.js";
import { Stage, cssColor } from "./scene.js";

const WIDTH = 11;
const DEPTH = 7.5;
const HEIGHT = 4.2;
const BETWEEN = 6; // rows drawn between two expiries
const ACROSS = 60; // cells along each row
const BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];

const percent = (v, digits = 0) => `${(100 * v).toFixed(digits)}%`;

export class SurfaceView {
  constructor(container, data) {
    this.data = data;
    const known = data.vols.flat().filter((v) => v !== null);
    const step = Math.max(...known) - Math.min(...known) > 0.25 ? 0.1 : 0.05;
    this.low = Math.floor(Math.min(...known) / step) * step;
    this.high = Math.ceil(Math.max(...known) / step) * step;
    this.step = step;
    this.range = [Math.min(...known), Math.max(...known)];
    this.stage = new Stage(container, {
      points: [-1, 1].flatMap((x) => [-1, 1].flatMap((z) => [0, HEIGHT].map((y) => [(x * WIDTH) / 2, y, (z * DEPTH) / 2]))),
      pad: (width) => (width < 560 ? { left: 40, right: 56, top: 40, bottom: 76 } : { left: 70, right: 84, top: 44, bottom: 84 }),
      target: [0, 1.5, 0],
      azimuth: () => 0.6,
      polar: 1.12,
      sway: 0.15,
      label: `Three-dimensional implied volatility surface, ${data.label}`,
    });
    this.build();
    this.recolor();
    this.stage.onTheme = () => this.recolor();
    this.stage.onPoint = (ray, event) => this.inspect(ray, event);
    this.stage.onLeave = () => this.release();
  }

  x(k) {
    const ks = this.data.log_moneyness;
    return ((k - ks[0]) / (ks.at(-1) - ks[0]) - 0.5) * WIDTH;
  }
  z(days) {
    const [a, b] = [this.data.days[0], this.data.days.at(-1)].map(Math.sqrt);
    return (0.5 - (Math.sqrt(days) - a) / (b - a)) * DEPTH;
  }
  y(vol) {
    return ((vol - this.low) / (this.high - this.low)) * HEIGHT;
  }

  rows() {
    const { days, vols, log_moneyness: ks } = this.data;
    const quoted = days.map((d, e) => {
      const known = ks.map((_, i) => i).filter((i) => vols[e][i] !== null);
      const [from, to] = [known[0], known.at(-1)];
      return Array.from({ length: ACROSS + 1 }, (_, n) => {
        const at = from + ((to - from) * n) / ACROSS;
        const i = Math.min(Math.floor(at), to - 1);
        const mix = (row) => row[i] + (row[i + 1] - row[i]) * (at - i);
        return { k: mix(ks), days: d, vol: mix(vols[e]) };
      });
    });
    return quoted.flatMap((row, e) => {
      const next = quoted[e + 1];
      if (!next) return [row];
      const [t0, t1] = [days[e], days[e + 1]];
      const between = Array.from({ length: BETWEEN }, (_, s) => {
        const f = (s + 1) / (BETWEEN + 1);
        const t = (Math.sqrt(t0) * (1 - f) + Math.sqrt(t1) * f) ** 2;
        const w = (t - t0) / (t1 - t0);
        return row.map((p, n) => ({
          k: p.k + (next[n].k - p.k) * f,
          days: t,
          vol: Math.sqrt((p.vol ** 2 * t0 * (1 - w) + next[n].vol ** 2 * t1 * w) / t),
        }));
      });
      return [row, ...between];
    });
  }

  build() {
    const { scene } = this.stage;
    const rows = this.rows();
    this.points = rows.flat();
    const index = [];
    for (let r = 1; r < rows.length; r++)
      for (let n = 1; n <= ACROSS; n++) {
        const d = r * (ACROSS + 1) + n;
        const [a, b, c] = [d - ACROSS - 2, d - ACROSS - 1, d - 1];
        index.push(a, b, c, b, d, c);
      }
    const geometry = new THREE.BufferGeometry();
    const xyz = this.points.flatMap((p) => [this.x(p.k), this.y(p.vol), this.z(p.days)]);
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(xyz, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(new Float32Array(xyz.length), 3));
    geometry.setIndex(index);
    geometry.computeVertexNormals();
    this.mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.75, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
    scene.add(this.mesh);

    this.slices = new THREE.Group();
    rows.forEach((row, r) => {
      if (r % (BETWEEN + 1)) return;
      const line = row.map((p) => new THREE.Vector3(this.x(p.k), this.y(p.vol) + 0.012, this.z(p.days)));
      this.slices.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(line), new THREE.LineBasicMaterial({ transparent: true, opacity: 0.4 })));
    });
    scene.add(this.slices);

    this.marker = new THREE.Mesh(new THREE.SphereGeometry(0.11, 20, 14), new THREE.MeshBasicMaterial());
    this.marker.visible = false;
    scene.add(this.marker);
    this.axes(scene);
  }

  axes(scene) {
    const ks = this.data.log_moneyness;
    const lines = [];
    const front = DEPTH / 2;
    const side = WIDTH / 2;
    const strikes = [0.7, 0.8, 0.9, 1, 1.1, 1.2].filter((m) => Math.log(m) >= ks[0] && Math.log(m) <= ks.at(-1));
    for (const m of strikes) {
      const k = Math.log(m);
      lines.push([this.x(k), 0, -front], [this.x(k), 0, front], [this.x(k), 0, -front], [this.x(k), HEIGHT, -front]);
      this.stage.tag([this.x(k), 0, front + 0.35], [0.5, 0], "tick").textContent = m === strikes[0] ? `Strike ${percent(m)}` : percent(m);
    }
    const days = this.data.days;
    for (const d of [7, 30, 90, 180, 365, 730]) {
      if (d < days[0] || d > days.at(-1)) continue;
      lines.push([-side, 0, this.z(d)], [side, 0, this.z(d)]);
      this.stage.tag([side + 0.3, 0, this.z(d)], [0, 0.5], "tick").textContent = `${d} days`;
    }
    for (let v = this.low; v <= this.high + 1e-9; v += this.step) {
      lines.push([-side, this.y(v), -front], [side, this.y(v), -front], [-side, this.y(v), -front], [-side, this.y(v), front]);
      if (v > this.low) this.stage.tag([-side - 0.2, this.y(v), front], [1, 0.5], "tick").textContent = percent(v);
    }
    this.stage.tag([-side - 0.2, HEIGHT + 0.4, front], [0.5, 1], "tick").textContent = "Implied vol";
    const geometry = new THREE.BufferGeometry().setFromPoints(lines.map((p) => new THREE.Vector3(...p)));
    this.grid = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial());
    scene.add(this.grid);
  }

  recolor() {
    const ramp = BLUES.map((c) => new THREE.Color(c));
    if (matchMedia("(prefers-color-scheme: dark)").matches) ramp.reverse(); // low vols recede
    const colors = this.mesh.geometry.getAttribute("color");
    const color = new THREE.Color();
    this.points.forEach((p, i) => {
      const f = Math.min(Math.max((p.vol - this.range[0]) / (this.range[1] - this.range[0]), 0), 1) * (ramp.length - 1);
      const step = Math.min(Math.floor(f), ramp.length - 2);
      color.lerpColors(ramp[step], ramp[step + 1], f - step);
      colors.setXYZ(i, color.r, color.g, color.b);
    });
    colors.needsUpdate = true;
    this.grid.material.color.copy(cssColor("--grid"));
    this.slices.children.forEach((line) => line.material.color.copy(cssColor("--ink")));
    this.marker.material.color.copy(cssColor("--ink"));
    this.stage.render();
  }

  inspect(ray, event) {
    const [hit] = ray.intersectObject(this.mesh);
    if (!hit) return this.release();
    const position = this.mesh.geometry.getAttribute("position");
    const corner = [hit.face.a, hit.face.b, hit.face.c].reduce((best, n) => {
      const gap = (m) => hit.point.distanceTo(new THREE.Vector3().fromBufferAttribute(position, m));
      return gap(n) < gap(best) ? n : best;
    });
    const p = this.points[corner];
    this.marker.position.fromBufferAttribute(position, corner);
    this.marker.visible = true;
    showTooltip(event.clientX, event.clientY, `Strike at ${percent(Math.exp(p.k), 1)} of forward, ${Math.round(p.days)} days`, [
      { value: percent(p.vol, 1), label: "implied vol" },
    ]);
  }

  release() {
    this.marker.visible = false;
    hideTooltip();
  }
}
