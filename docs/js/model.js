// The trained hedging network and the Black-Scholes delta, evaluated in the browser.

export const STEPS = 21;

export class Hedger {
  constructor(data) {
    Object.assign(this, data);
    this.sizes = [this.weights[0].length, ...this.weights.map((w) => w[0].length)];
  }

  inputs(spot, days, held) {
    return [Math.log(spot / this.strike) / this.scale, Math.sqrt(days / STEPS), held];
  }

  // Activations of every layer; the last entry is the hedge ratio in [0, 1].
  forward(x) {
    const layers = [x];
    this.weights.forEach((w, l) => {
      const last = l === this.weights.length - 1;
      x = this.biases[l].map((b, j) => {
        let sum = b;
        for (let i = 0; i < x.length; i++) sum += x[i] * w[i][j];
        return last ? 1 / (1 + Math.exp(-sum)) : Math.tanh(sum);
      });
      layers.push(x);
    });
    return layers;
  }

  hedge(spot, days, held) {
    return this.forward(this.inputs(spot, days, held)).at(-1)[0];
  }

  delta(spot, days) {
    const sd = this.vol * Math.sqrt((this.t * days) / STEPS);
    return normalCdf(Math.log(spot / this.strike) / sd + sd / 2);
  }

  // One month of daily hedging. `normals` are the stock's standardised moves.
  month(normals) {
    const dt = this.t / STEPS;
    const spots = [this.strike];
    for (const z of normals) {
      spots.push(spots.at(-1) * Math.exp(this.vol * Math.sqrt(dt) * z - (this.vol ** 2 * dt) / 2));
    }
    const network = [];
    const textbook = [];
    for (let j = 0; j < STEPS; j++) {
      network.push(this.hedge(spots[j], STEPS - j, network.at(-1) ?? 0));
      textbook.push(this.delta(spots[j], STEPS - j));
    }
    return { spots, network, textbook };
  }

  // Shares traded and the cost of trading them, including the final unwind.
  turnover(spots, positions) {
    let shares = 0;
    let cost = 0;
    [...positions, 0].forEach((h, j) => {
      const trade = Math.abs(h - (positions[j - 1] ?? 0));
      shares += trade;
      cost += trade * spots[j] * this.cost;
    });
    return { shares, cost };
  }
}

// Abramowitz and Stegun 7.1.26, absolute error below 1e-7.
export function normalCdf(x) {
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const tail = 0.5 * poly * Math.exp(-z * z);
  return x > 0 ? 1 - tail : tail;
}

export function randomNormal() {
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}
