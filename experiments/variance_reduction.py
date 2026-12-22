"""Standard errors of the Monte Carlo pricers with and without variance reduction."""

import numpy as np

from omm import black_scholes as bs
from omm import mc_pricing as mc

S, K, T, R, VOL, N = 100.0, 100.0, 1.0, 0.03, 0.2, 200_000


def main() -> None:
    rng = np.random.default_rng(11)
    print(f"European call, Black-Scholes {float(bs.price(S, K, T, R, VOL)):.4f}")
    base = None
    for method in ("plain", "antithetic", "control"):
        est = mc.european(S, K, T, R, VOL, N, rng, method=method)
        base = base or est.stderr
        print(
            f"  {method:<11}{est.value:.4f} +/- {est.stderr:.4f}   "
            f"variance / {(base / est.stderr) ** 2:.1f}"
        )

    plain = mc.arithmetic_asian_call(S, K, T, R, VOL, 12, N, rng, control=False)
    control = mc.arithmetic_asian_call(S, K, T, R, VOL, 12, N, rng)
    print("Arithmetic Asian call, 12 fixings")
    print(f"  plain      {plain.value:.4f} +/- {plain.stderr:.5f}")
    print(
        f"  geometric  {control.value:.4f} +/- {control.stderr:.5f}   "
        f"variance / {(plain.stderr / control.stderr) ** 2:.0f}"
    )


if __name__ == "__main__":
    main()
