import math

import pytest

from worldmind.information import (
    cross_entropy,
    entropy,
    kl_divergence,
    mutual_information,
    surprisal,
)


def test_surprisal_of_half_probability_is_one_bit():
    assert surprisal(0.5) == pytest.approx(1.0)


def test_surprisal_of_impossible_event_is_infinite():
    assert math.isinf(surprisal(0.0))


def test_entropy_of_fair_binary_distribution_is_one_bit():
    assert entropy([0.5, 0.5]) == pytest.approx(1.0)


def test_entropy_of_certain_event_is_zero():
    assert entropy([1.0, 0.0]) == pytest.approx(0.0)


def test_entropy_of_uniform_distribution():
    assert entropy([0.25] * 4) == pytest.approx(2.0)


def test_entropy_rejects_invalid_distribution():
    with pytest.raises(ValueError):
        entropy([0.2, 0.2])


def test_entropy_rejects_negative_probability():
    with pytest.raises(ValueError):
        entropy([1.2, -0.2])


def test_entropy_rejects_invalid_log_base():
    with pytest.raises(ValueError):
        entropy([0.5, 0.5], base=1.0)


def test_cross_entropy_equals_entropy_for_same_distribution():
    assert cross_entropy([0.5, 0.5], [0.5, 0.5]) == pytest.approx(1.0)


def test_kl_divergence_is_zero_for_identical_distributions():
    assert kl_divergence([0.2, 0.8], [0.2, 0.8]) == pytest.approx(0.0)


def test_kl_divergence_is_nonnegative():
    assert kl_divergence([0.5, 0.5], [0.9, 0.1]) >= 0.0


def test_zero_prediction_for_positive_target_has_infinite_kl():
    assert math.isinf(kl_divergence([1.0, 0.0], [0.0, 1.0]))


def test_mutual_information_of_identical_fair_bits_is_one_bit():
    assert mutual_information([[0.5, 0.0], [0.0, 0.5]]) == pytest.approx(1.0)


def test_mutual_information_of_independent_fair_bits_is_zero():
    assert mutual_information([[0.25, 0.25], [0.25, 0.25]]) == pytest.approx(0.0)


def test_mutual_information_rejects_ragged_matrix():
    with pytest.raises(ValueError):
        mutual_information([[0.2, 0.3], [0.5]])


def test_surprisal_rejects_probability_outside_unit_interval():
    with pytest.raises(ValueError):
        surprisal(1.2)
