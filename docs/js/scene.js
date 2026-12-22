// A 3D view in a container: camera, drag to turn, HTML labels, and a render loop
// that only runs while the view is on screen.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export const calm = matchMedia("(prefers-reduced-motion: reduce)");

export function cssColor(name) {
  return new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim());
}

const FOV = 30;

export class Stage {
  // points: corners of what must stay in view; pad(width): pixels kept free around them;
  // azimuth(width): starting angle
  constructor(container, { points, pad, target = [0, 0, 0], azimuth, polar, sway = 0.12, label }) {
    this.container = container;
    this.points = points.map((p) => new THREE.Vector3(...p));
    this.pad = pad;
    this.target = new THREE.Vector3(...target);
    this.azimuth = azimuth;
    this.angles = new THREE.Spherical(1, polar, 0);
    this.sway = sway;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 200);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a8a, 2.4));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(-4, 9, 8);
    this.scene.add(sun);

    const canvas = this.renderer.domElement;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", label);
    container.prepend(canvas);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableZoom = false;
    this.controls.enablePan = false;
    this.controls.enableDamping = true;
    this.controls.minPolarAngle = 0.35;
    this.controls.maxPolarAngle = 1.65;
    this.controls.target.copy(this.target);
    this.controls.addEventListener("start", () => (this.touched = true));
    canvas.style.touchAction = "pan-y"; // leave vertical swipes to the page

    this.tags = [];
    this.frames = [];
    this.raycaster = new THREE.Raycaster();
    canvas.addEventListener("pointermove", (e) => this.point(e));
    canvas.addEventListener("click", (e) => this.point(e));
    canvas.addEventListener("pointerleave", () => this.onLeave?.());

    this.loop = this.loop.bind(this);
    new ResizeObserver(() => this.fit()).observe(container);
    new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      this.run();
    }).observe(container);
    document.addEventListener("visibilitychange", () => this.run());
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.onTheme?.());
    this.fit();
  }

  fit() {
    const { clientWidth: width, clientHeight: height } = this.container;
    if (!width || !height) return;
    this.renderer.setSize(width, height);
    const { camera, angles } = this;
    angles.theta = this.azimuth(width);
    const before = camera.position.clone().sub(this.target);
    camera.clearViewOffset();
    camera.aspect = width / height;
    camera.updateProjectionMatrix();

    // the closest distance at which every point fits, over the whole idle sway
    const { left, right, top, bottom } = this.pad(width);
    let [near, far] = [1, 180];
    for (let i = 0; i < 20; i++) {
      angles.radius = (near + far) / 2;
      const { min, max } = this.extent();
      const fits = max.x - min.x <= (2 * (width - left - right)) / width && max.y - min.y <= (2 * (height - top - bottom)) / height;
      if (fits) far = angles.radius;
      else near = angles.radius;
    }
    angles.radius = far;
    const { min, max } = this.extent();
    const x = ((min.x + max.x) / 2) * width - (left - right);
    const y = bottom - top - ((min.y + max.y) / 2) * height;
    camera.setViewOffset(width, height, x / 2, y / 2, width, height);

    const direction = this.touched ? before.setLength(far) : new THREE.Vector3().setFromSpherical(angles);
    camera.position.copy(this.target).add(direction);
    this.render();
  }

  // Bounding box of the points on screen, in [-1, 1] coordinates.
  extent() {
    const box = new THREE.Box2();
    for (const turn of [-this.sway, 0, this.sway]) {
      const { radius, phi, theta } = this.angles;
      this.camera.position.setFromSphericalCoords(radius, phi, theta + turn).add(this.target);
      this.camera.lookAt(this.target);
      this.camera.updateMatrixWorld();
      for (const point of this.points) {
        const p = point.clone().applyMatrix4(this.camera.matrixWorldInverse);
        if (p.z > -1) return { min: new THREE.Vector2(-99, -99), max: new THREE.Vector2(99, 99) };
        p.applyMatrix4(this.camera.projectionMatrix);
        box.expandByPoint(new THREE.Vector2(p.x, p.y));
      }
    }
    return box;
  }

  // An HTML label pinned to a point. `anchor` is the part of the label at the point.
  tag(position, anchor = [0.5, 0.5], className = "") {
    const node = document.createElement("div");
    node.className = `tag ${className}`;
    this.container.append(node);
    this.tags.push({ node, position: new THREE.Vector3(...position), anchor });
    return node;
  }

  point(event) {
    if (event.type === "pointermove" && event.buttons) return this.onLeave?.();
    const rect = this.renderer.domElement.getBoundingClientRect();
    const at = new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      1 - ((event.clientY - rect.top) / rect.height) * 2,
    );
    this.raycaster.setFromCamera(at, this.camera);
    this.onPoint?.(this.raycaster, event);
  }

  run() {
    if (this.visible && !document.hidden && !this.request) {
      this.last = performance.now();
      this.request = requestAnimationFrame(this.loop);
    }
  }

  loop(now) {
    this.request = 0;
    const dt = Math.min(Math.max((now - this.last) / 1000, 0), 0.1);
    if (!this.touched && !calm.matches) {
      this.clock = (this.clock ?? 0) + dt;
      const view = this.angles.clone();
      view.theta += this.sway * Math.sin(this.clock * 0.35);
      this.camera.position.setFromSpherical(view).add(this.target);
    }
    this.controls.update();
    this.frames.forEach((f) => f(dt, now));
    this.render();
    if (this.visible && !document.hidden) {
      this.last = now;
      this.request = requestAnimationFrame(this.loop);
    }
  }

  render() {
    this.camera.lookAt(this.target);
    this.renderer.render(this.scene, this.camera);
    const { clientWidth: width, clientHeight: height } = this.container;
    const p = new THREE.Vector3();
    for (const { node, position, anchor } of this.tags) {
      p.copy(position).project(this.camera);
      const x = ((p.x + 1) / 2) * width - anchor[0] * node.offsetWidth;
      const y = ((1 - p.y) / 2) * height - anchor[1] * node.offsetHeight;
      const inside = Math.min(Math.max(x, 8), width - node.offsetWidth - 8);
      node.style.transform = `translate(${inside.toFixed(1)}px, ${y.toFixed(1)}px)`;
    }
  }
}
