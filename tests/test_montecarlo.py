import math

import numpy as np
import pytest

from omm.montecarlo import (
    Summary,
    hit_probability,
    random_walks,
    ruin_probability,
    simulate_game,
    summarize,
)


def test_simulate_game_shape_and_values(rng):
    plays = simulate_game([10, -4], [0.5, 0.5], 1_000, rng)
    assert isinstance(plays, np.ndarray)
    assert plays.shape == (1_000,)
    assert set(np.unique(plays)) <= {10, -4}


def test_coin_game_moments(rng):
    # +10 / -4 coin: EV 3, SD 7
    plays = simulate_game([10, -4], [0.5, 0.5], 1_000_000, rng)
    assert plays.mean() == pytest.approx(3.0, abs=0.05)
    assert plays.std() == pytest.approx(7.0, abs=0.05)


def test_fair_die_mean(rng):
    plays = simulate_game([1, 2, 3, 4, 5, 6], [1 / 6] * 6, 1_000_000, rng)
    assert plays.mean() == pytest.approx(3.5, abs=0.01)


def test_unequal_probabilities(rng):
    plays = simulate_game([1, 0], [0.9, 0.1], 200_000, rng)
    assert plays.mean() == pytest.approx(0.9, abs=0.005)


@pytest.mark.parametrize(
    "outcomes, probabilities",
    [
        ([10, -4], [0.5, 0.6]),
        ([10, -4], [0.5]),
        ([10, -4], [1.5, -0.5]),
    ],
)
def test_simulate_game_invalid_inputs(rng, outcomes, probabilities):
    with pytest.raises(ValueError):
        simulate_game(outcomes, probabilities, 10, rng)


def test_summarize_known_values():
    s = summarize([1, 2, 3, 4])
    assert isinstance(s, Summary)
    assert s.n == 4
    assert s.mean == pytest.approx(2.5)
    assert s.std == pytest.approx(math.sqrt(5 / 3))
    assert s.stderr == pytest.approx(math.sqrt(5 / 3) / 2)


def test_stderr_scaling(rng):
    small = summarize(simulate_game([10, -4], [0.5, 0.5], 10_000, rng))
    large = summarize(simulate_game([10, -4], [0.5, 0.5], 40_000, rng))
    assert large.stderr / small.stderr == pytest.approx(0.5, rel=0.05)


def test_random_walks_shape_and_start(rng):
    paths = random_walks([100, -100], [0.5, 0.5], n_paths=50, n_steps=20, rng=rng)
    assert paths.shape == (50, 21)
    assert np.all(paths[:, 0] == 0)
    steps = np.diff(paths, axis=1)
    assert set(np.unique(steps)) <= {100, -100}


def test_random_walk_sqrt_n(rng):
    n_steps = 400
    paths = random_walks([100, -100], [0.5, 0.5], n_paths=20_000, n_steps=n_steps, rng=rng)
    final = paths[:, -1]
    assert final.std() == pytest.approx(100 * math.sqrt(n_steps), rel=0.03)
    assert abs(final.mean()) < 60


def test_random_walk_drift(rng):
    # +1 edge per step, SD 10
    paths = random_walks([11, -9], [0.5, 0.5], n_paths=2_000, n_steps=2_500, rng=rng)
    final = paths[:, -1]
    assert final.mean() == pytest.approx(2_500, rel=0.02)
    assert (final < 0).mean() < 0.01


def test_ruin_and_hit_handmade_paths():
    paths = np.array(
        [
            [0, -1, -2, -1],
            [0, 1, 2, 3],
            [0, -1, 0, 1],
        ]
    )
    assert ruin_probability(paths, bankroll=2) == pytest.approx(1 / 3)
    assert ruin_probability(paths, bankroll=1) == pytest.approx(2 / 3)
    assert ruin_probability(paths, bankroll=3) == pytest.approx(0.0)
    assert hit_probability(paths, target=1) == pytest.approx(2 / 3)
    assert hit_probability(paths, target=3) == pytest.approx(1 / 3)
    assert hit_probability(paths, target=4) == pytest.approx(0.0)


def test_one_step_ruin(rng):
    paths = random_walks([1, -1], [0.5, 0.5], n_paths=100_000, n_steps=1, rng=rng)
    assert ruin_probability(paths, bankroll=1) == pytest.approx(0.5, abs=0.01)


def test_gamblers_ruin(rng):
    # fair walk: P(hit +b before -a) = a / (a + b); a=1, b=3 -> 0.25
    paths = random_walks([1, -1], [0.5, 0.5], n_paths=10_000, n_steps=500, rng=rng)
    hit_up = np.argmax(paths >= 3, axis=1)
    hit_down = np.argmax(paths <= -1, axis=1)
    reached_up = (paths >= 3).any(axis=1)
    reached_down = (paths <= -1).any(axis=1)
    up_first = reached_up & (~reached_down | (hit_up < hit_down))
    assert up_first.mean() == pytest.approx(0.25, abs=0.015)
