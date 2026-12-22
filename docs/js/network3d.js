// The hedging network in 3D. Every connection is drawn with the signal it carries
// right now: activation of the neuron it leaves times its weight.

import * as THREE from "three";
import { hideTooltip, showTooltip } from "./charts.js";
import { Stage, calm, cssColor } from "./scene.js";

const GAP = 4.6;
const PITCH = 1.12;
const COLUMNS = 4;
const LAG = 90; // ms between layers when an input changes
const PULSES = 48;
const INPUTS = ["Stock price", "Time left", "Shares held"];

const signed = (v) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(2);

export class NetworkView {
  constructor(container, model) {
    this.model = model;
    const [side, top] = [1.5 * GAP, 2.5 * PITCH + 0.3];
    this.stage = new Stage(container, {
      points: [
        [-side, 2.6, 0], [-side, -2.6, 0], [side, 0, 0],
        ...[-GAP / 2, GAP / 2].flatMap((x) => [-1.7, 1.7].flatMap((z) => [[x, top, z], [x, -top, z]])),
      ],
      pad: (width) => (width < 560 ? { left: 78, right: 82, top: 24, bottom: 92 } : { left: 104, right: 122, top: 28, bottom: 76 }),
      azimuth: (width) => (width < 560 ? -0.95 : -0.5),
      polar: 1.3,
      label: "Three-dimensional view of the hedging network: 3 inputs, two layers of 24 neurons, 1 output",
    });
    this.place();
    this.build();
    this.recolor();
    this.stage.onTheme = () => this.recolor();
    this.stage.onPoint = (ray, event) => this.inspect(ray, event);
    this.stage.onLeave = () => this.release();
    this.stage.frames.push((dt, now) => this.frame(dt, now));
  }

  // Neurons sit in a grid per layer, sorted so those that raise the hedge are on top.
  place() {
    const { sizes, weights } = this.model;
    const push = [null, null, weights[2].map((row) => row[0])];
    push[1] = weights[1].map((row) => row.reduce((sum, w, j) => sum + w * push[2][j], 0));
    this.nodes = [];
    this.first = [];
    sizes.forEach((n, l) => {
      this.first.push(this.nodes.length);
      const slots = [...Array(n).keys()];
      if (push[l]) slots.sort((a, b) => push[l][b] - push[l][a]);
      const rows = Math.ceil(n / COLUMNS);
      const x = (l - (sizes.length - 1) / 2) * GAP;
      slots.forEach((index, slot) => {
        const position = push[l]
          ? new THREE.Vector3(x, ((rows - 1) / 2 - Math.floor(slot / COLUMNS)) * PITCH, ((slot % COLUMNS) - (COLUMNS - 1) / 2) * PITCH)
          : new THREE.Vector3(x, ((n - 1) / 2 - slot) * 2.3, 0);
        this.nodes[this.first[l] + index] = { layer: l, index, position };
      });
    });

    this.edges = [];
    weights.forEach((w, l) =>
      w.forEach((row, i) =>
        row.forEach((weight, j) => {
          const from = this.first[l] + i;
          const to = this.first[l + 1] + j;
          const line = this.nodes[to].position.clone().sub(this.nodes[from].position);
          this.edges.push({
            layer: l, i, weight, from, to,
            length: line.length(),
            middle: this.nodes[from].position.clone().addScaledVector(line, 0.5),
            turn: new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), line.normalize()),
          });
        }),
      ),
    );

    // Largest signal per layer over a range of markets, to fix the scale of the lines.
    this.scale = weights.map(() => 0);
    for (const spot of [93, 97, 100, 103, 107])
      for (const days of [2, 11, 21])
        for (const held of [0, 0.5, 1]) {
          const layers = this.model.forward(this.model.inputs(spot, days, held));
          for (const e of this.edges) this.scale[e.layer] = Math.max(this.scale[e.layer], Math.abs(layers[e.layer][e.i] * e.weight));
        }
  }

  build() {
    const { scene } = this.stage;
    const tube = new THREE.CylinderGeometry(1, 1, 1, 6, 1, true);
    this.tubes = new THREE.InstancedMesh(tube, new THREE.MeshBasicMaterial(), this.edges.length);
    this.balls = new THREE.InstancedMesh(
      new THREE.SphereGeometry(1, 24, 16),
      new THREE.MeshStandardMaterial({ roughness: 0.55 }),
      this.nodes.length,
    );
    this.sparks = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 10, 8), new THREE.MeshBasicMaterial(), PULSES);
    for (const mesh of [this.tubes, this.balls, this.sparks]) {
      mesh.frustumCulled = false;
      scene.add(mesh);
    }
    this.pulses = Array.from({ length: PULSES }, () => ({ edge: null, at: Math.random(), speed: 0.5 + 0.4 * Math.random() }));

    const spot = (id, dx, dy = 0) => this.nodes[id].position.clone().add(new THREE.Vector3(dx, dy, 0)).toArray();
    this.inputTags = INPUTS.map((name, i) => this.caption(name, this.stage.tag(spot(i, -0.5), [1, 0.5], "right")));
    this.outputTag = this.caption("Network holds", this.stage.tag(spot(this.first[3], 0.6), [0, 0.5]));
    [1, 2].forEach((l) => {
      const x = (l - 1.5) * GAP;
      this.stage.tag([x, -2.5 * PITCH - 0.5, 1.7], [0.5, 0], "tick").textContent = `${this.model.sizes[l]} neurons`;
    });
  }

  caption(name, node) {
    const value = document.createElement("b");
    node.append(name, value);
    return value;
  }

  recolor() {
    this.colors = {
      positive: cssColor("--positive"),
      negative: cssColor("--negative"),
      neutral: cssColor("--neutral"),
      quiet: cssColor("--quiet"),
      ink: cssColor("--ink"),
    };
  }

  // values: text for the three inputs and the output
  update(layers, values) {
    this.inputTags.forEach((tag, i) => (tag.textContent = values[i]));
    this.outputTag.textContent = values[3];
    const now = performance.now();
    this.history ??= [{ at: -Infinity, layers }];
    this.history.push({ at: now, layers });
    this.shown ??= layers.map((x) => [...x]);
  }

  frame(dt) {
    if (!this.shown) return;
    const now = performance.now();
    const ease = calm.matches ? 1 : 1 - Math.exp(-dt * 14);
    this.shown.forEach((values, l) => {
      const lag = calm.matches ? 0 : l * LAG;
      const past = this.history.findLast((h) => h.at <= now - lag) ?? this.history[0];
      values.forEach((v, i) => (values[i] = v + (past.layers[l][i] - v) * ease));
    });
    while (this.history.length > 1 && this.history[1].at <= now - 4 * LAG) this.history.shift();
    this.draw();
    this.drawPulses(dt);
  }

  signal(edge) {
    return (this.shown[edge.layer][edge.i] * edge.weight) / this.scale[edge.layer];
  }

  draw() {
    const { positive, negative, neutral, quiet } = this.colors;
    const matrix = new THREE.Matrix4();
    const size = new THREE.Vector3();
    const color = new THREE.Color();
    this.edges.forEach((e, n) => {
      const s = this.signal(e);
      let strength = Math.min(Math.abs(s), 1);
      if (this.focus !== undefined) strength *= e.from === this.focus || e.to === this.focus ? 1 : 0.03;
      const radius = 0.004 + 0.075 * strength;
      matrix.compose(e.middle, e.turn, size.set(radius, e.length, radius));
      this.tubes.setMatrixAt(n, matrix);
      this.tubes.setColorAt(n, color.copy(quiet).lerp(s >= 0 ? positive : negative, Math.min(1.6 * Math.sqrt(strength), 1)));
    });
    const still = new THREE.Quaternion();
    this.nodes.forEach((node, n) => {
      const v = Math.max(-1, Math.min(1, this.shown[node.layer][node.index]));
      const base = node.layer === 0 || node.layer === 3 ? 0.3 : 0.17;
      const grow = n === this.focus ? 1.35 : 1;
      size.setScalar(grow * (base + 0.12 * Math.abs(v)));
      this.balls.setMatrixAt(n, matrix.compose(node.position, still, size));
      this.balls.setColorAt(n, color.copy(neutral).lerp(v >= 0 ? positive : negative, Math.abs(v)));
    });
    for (const mesh of [this.tubes, this.balls]) {
      mesh.instanceMatrix.needsUpdate = true;
      mesh.instanceColor.needsUpdate = true;
    }
  }

  // Dots that travel along the busiest connections, from the inputs to the output.
  drawPulses(dt) {
    this.sparks.visible = !calm.matches;
    if (calm.matches) return;
    const matrix = new THREE.Matrix4();
    const still = new THREE.Quaternion();
    const size = new THREE.Vector3().setScalar(0.06);
    const position = new THREE.Vector3();
    const color = new THREE.Color();
    this.pulses.forEach((p, n) => {
      p.at += dt * p.speed;
      if (!p.edge || p.at >= 1) {
        p.edge = this.nextEdge(p.edge);
        p.at %= 1;
      }
      const hidden = this.focus !== undefined && p.edge.from !== this.focus && p.edge.to !== this.focus;
      position.lerpVectors(this.nodes[p.edge.from].position, this.nodes[p.edge.to].position, p.at);
      this.sparks.setMatrixAt(n, matrix.compose(position, still, hidden ? new THREE.Vector3() : size));
      this.sparks.setColorAt(n, color.copy(this.signal(p.edge) >= 0 ? this.colors.positive : this.colors.negative).lerp(this.colors.ink, 0.55));
    });
    this.sparks.instanceMatrix.needsUpdate = true;
    this.sparks.instanceColor.needsUpdate = true;
  }

  nextEdge(previous) {
    const start = previous && previous.layer < 2 ? previous.to : Math.floor(Math.random() * 3);
    const options = this.edges.filter((e) => e.from === start);
    const weights = options.map((e) => Math.abs(this.signal(e)) + 1e-6);
    let pick = Math.random() * weights.reduce((a, b) => a + b, 0);
    return options.find((_, i) => (pick -= weights[i]) <= 0) ?? options.at(-1);
  }

  inspect(ray, event) {
    if (!this.shown) return;
    this.balls.computeBoundingSphere();
    const [hit] = ray.intersectObject(this.balls);
    if (!hit) return this.release();
    this.focus = hit.instanceId;
    const { layer, index } = this.nodes[hit.instanceId];
    const v = this.shown[layer][index];
    if (layer === 0) showTooltip(event.clientX, event.clientY, INPUTS[index], [{ value: signed(v), label: "scaled input" }]);
    else if (layer === 3) showTooltip(event.clientX, event.clientY, "Output", [{ value: v.toFixed(2), label: "hedge ratio" }]);
    else showTooltip(event.clientX, event.clientY, `Hidden layer ${layer}, neuron ${index + 1}`, [{ value: signed(v), label: "activation" }]);
  }

  release() {
    if (this.focus === undefined) return;
    this.focus = undefined;
    hideTooltip();
  }
}
