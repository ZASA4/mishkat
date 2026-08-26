"""FSRS, checked against the published reference behaviour.

Where the specification gives an exact value — initial stability per grade, the
forgetting curve at t = S — the test asserts that exact value. Where it specifies a
*property* rather than a number — stability grows on success, difficulty reverts toward
the anchor, a lapse never increases stability — the test asserts the property. Both
matter: an implementation that matches the constants but breaks a property will
silently produce a bad schedule.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from mishkat.schemas import CardState, Rating, ScheduledCard
from mishkat.study.fsrs import (
    DECAY,
    DEFAULT_WEIGHTS,
    FACTOR,
    FSRS,
    MAX_INTERVAL_DAYS,
    due_cards,
    new_card,
    retrievability,
)

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def scheduler() -> FSRS:
    return FSRS()


# ------------------------------------------------------------------- constants


def test_the_published_weight_vector_is_intact() -> None:
    assert len(DEFAULT_WEIGHTS) == 17
    assert DEFAULT_WEIGHTS[:4] == (0.4872, 1.4003, 3.7145, 13.8206)
    assert DEFAULT_WEIGHTS[4] == 5.1618


def test_factor_is_derived_from_the_decay() -> None:
    """FACTOR must be exactly what makes R(S) = 0.9; a wrong value silently skews every interval."""
    assert pytest.approx(0.9 ** (1 / DECAY) - 1) == FACTOR


def test_a_scheduler_rejects_a_malformed_weight_vector() -> None:
    with pytest.raises(ValueError, match="17 weights"):
        FSRS(weights=(0.1, 0.2))


def test_a_scheduler_rejects_an_impossible_retention_target() -> None:
    with pytest.raises(ValueError, match="request_retention"):
        FSRS(request_retention=0.5)
    with pytest.raises(ValueError, match="request_retention"):
        FSRS(request_retention=1.0)


# ------------------------------------------------------- the forgetting curve


def test_retrievability_is_exactly_nine_tenths_at_t_equals_stability() -> None:
    """The defining property of stability. If this breaks, stability means nothing."""
    for stability in (1.0, 7.0, 50.0, 365.0):
        assert retrievability(stability, stability) == pytest.approx(0.9, abs=1e-9)


def test_retrievability_is_one_at_zero_elapsed_time() -> None:
    assert retrievability(10.0, 0.0) == pytest.approx(1.0)


def test_retrievability_decays_monotonically() -> None:
    """FSRS-4.5's curve is deliberately slow: R is still 0.55 at ten times stability."""
    values = [retrievability(10.0, days) for days in range(0, 110, 10)]
    assert values == sorted(values, reverse=True)
    assert values[0] == pytest.approx(1.0)
    assert retrievability(10.0, 100.0) < 0.6


def test_retrievability_of_a_zero_stability_card_is_zero() -> None:
    assert retrievability(0.0, 1.0) == 0.0


def test_retrievability_never_goes_negative() -> None:
    assert retrievability(1.0, 10_000.0) > 0.0


# -------------------------------------------------------------- first review


@pytest.mark.parametrize(
    ("rating", "expected"),
    [
        (Rating.AGAIN, 0.4872),
        (Rating.HARD, 1.4003),
        (Rating.GOOD, 3.7145),
        (Rating.EASY, 13.8206),
    ],
)
def test_initial_stability_is_the_published_weight(
    scheduler: FSRS, rating: Rating, expected: float
) -> None:
    assert scheduler.initial_stability(rating) == pytest.approx(expected)


def test_initial_difficulty_follows_the_published_formula(scheduler: FSRS) -> None:
    """D0(g) = w4 - w5·(g-3), clamped to 1..10."""
    for rating in Rating:
        expected = min(max(5.1618 - 1.2298 * (int(rating) - 3), 1.0), 10.0)
        assert scheduler.initial_difficulty(rating) == pytest.approx(expected)


def test_a_harder_first_grade_means_a_harder_card(scheduler: FSRS) -> None:
    assert scheduler.initial_difficulty(Rating.AGAIN) > scheduler.initial_difficulty(Rating.EASY)


def test_difficulty_is_always_within_one_to_ten(scheduler: FSRS) -> None:
    for start in (1.0, 5.0, 10.0):
        for rating in Rating:
            assert 1.0 <= scheduler.next_difficulty(start, rating) <= 10.0


# ------------------------------------------------------------ later reviews


def test_a_successful_review_always_increases_stability(scheduler: FSRS) -> None:
    for rating in (Rating.HARD, Rating.GOOD, Rating.EASY):
        assert scheduler.next_stability_on_success(5.0, 10.0, 0.9, rating) > 10.0


def test_easy_grows_stability_more_than_good_which_beats_hard(scheduler: FSRS) -> None:
    hard = scheduler.next_stability_on_success(5.0, 10.0, 0.9, Rating.HARD)
    good = scheduler.next_stability_on_success(5.0, 10.0, 0.9, Rating.GOOD)
    easy = scheduler.next_stability_on_success(5.0, 10.0, 0.9, Rating.EASY)
    assert hard < good < easy


def test_recalling_something_nearly_forgotten_teaches_more(scheduler: FSRS) -> None:
    """The spacing effect: growth is largest when retrievability was lowest."""
    fresh = scheduler.next_stability_on_success(5.0, 10.0, 0.95, Rating.GOOD)
    faded = scheduler.next_stability_on_success(5.0, 10.0, 0.55, Rating.GOOD)
    assert faded > fresh


def test_an_easier_card_gains_more_stability(scheduler: FSRS) -> None:
    easy_card = scheduler.next_stability_on_success(2.0, 10.0, 0.9, Rating.GOOD)
    hard_card = scheduler.next_stability_on_success(9.0, 10.0, 0.9, Rating.GOOD)
    assert easy_card > hard_card


def test_a_lapse_never_increases_stability(scheduler: FSRS) -> None:
    for stability in (1.0, 10.0, 100.0, 500.0):
        assert scheduler.next_stability_on_lapse(5.0, stability, 0.9) <= stability


def test_difficulty_reverts_toward_the_anchor(scheduler: FSRS) -> None:
    """Without mean reversion, difficulty ratchets and every old card pins at 10."""
    difficulty = 10.0
    for _ in range(30):
        difficulty = scheduler.next_difficulty(difficulty, Rating.GOOD)
    assert difficulty < 9.0


# ------------------------------------------------------------------ intervals


def test_the_interval_is_the_inverse_of_the_forgetting_curve(scheduler: FSRS) -> None:
    """At the returned interval, retrievability should be back at the target."""
    stability = 40.0
    days = scheduler.interval_days(stability)
    assert retrievability(stability, days) == pytest.approx(0.9, abs=0.02)


def test_a_lower_retention_target_buys_longer_intervals() -> None:
    stability = 40.0
    strict = FSRS(request_retention=0.95).interval_days(stability)
    relaxed = FSRS(request_retention=0.80).interval_days(stability)
    assert relaxed > strict


def test_intervals_are_clamped_at_both_ends(scheduler: FSRS) -> None:
    assert scheduler.interval_days(0.01) >= 1.0
    assert scheduler.interval_days(10**9) <= MAX_INTERVAL_DAYS


def test_a_shorter_maximum_interval_is_honoured() -> None:
    assert FSRS(maximum_interval_days=30).interval_days(10_000) == 30


# ------------------------------------------------------------- state machine


def test_a_new_card_graded_good_graduates_to_review(scheduler: FSRS) -> None:
    card, log = scheduler.review(new_card("c", now=EPOCH), Rating.GOOD, now=EPOCH)
    assert card.state is CardState.REVIEW
    assert card.reps == 1
    assert card.scheduled_days >= 1
    assert log.state_before is CardState.NEW
    assert log.state_after is CardState.REVIEW


def test_a_new_card_graded_again_stays_in_learning_for_minutes(scheduler: FSRS) -> None:
    """Skipping the learning phase is what makes a home-grown scheduler feel wrong."""
    card, _ = scheduler.review(new_card("c", now=EPOCH), Rating.AGAIN, now=EPOCH)
    assert card.state is CardState.LEARNING
    assert card.due - EPOCH < timedelta(minutes=5)


def test_a_new_card_graded_hard_waits_ten_minutes(scheduler: FSRS) -> None:
    card, _ = scheduler.review(new_card("c", now=EPOCH), Rating.HARD, now=EPOCH)
    assert card.state is CardState.LEARNING
    assert timedelta(minutes=5) < card.due - EPOCH <= timedelta(minutes=15)


def test_a_review_card_graded_again_relearns_and_counts_a_lapse(scheduler: FSRS) -> None:
    card, _ = scheduler.review(new_card("c", now=EPOCH), Rating.GOOD, now=EPOCH)
    lapsed, log = scheduler.review(card, Rating.AGAIN, now=card.due)
    assert lapsed.state is CardState.RELEARNING
    assert lapsed.lapses == 1
    assert lapsed.stability < card.stability
    assert log.rating is Rating.AGAIN


def test_a_relearning_card_graded_good_returns_to_review(scheduler: FSRS) -> None:
    card, _ = scheduler.review(new_card("c", now=EPOCH), Rating.GOOD, now=EPOCH)
    lapsed, _ = scheduler.review(card, Rating.AGAIN, now=card.due)
    recovered, _ = scheduler.review(lapsed, Rating.GOOD, now=lapsed.due)
    assert recovered.state is CardState.REVIEW
    assert recovered.scheduled_days >= 1


def test_a_learning_lapse_does_not_count_as_a_lapse(scheduler: FSRS) -> None:
    """Failing a card you have never learned is not forgetting it."""
    card, _ = scheduler.review(new_card("c", now=EPOCH), Rating.AGAIN, now=EPOCH)
    assert card.lapses == 0


# --------------------------------------------------------- realistic sequence


def test_a_successful_sequence_produces_growing_intervals(scheduler: FSRS) -> None:
    card = new_card("c", now=EPOCH)
    moment = EPOCH
    intervals: list[float] = []
    for _ in range(5):
        card, _ = scheduler.review(card, Rating.GOOD, now=moment)
        intervals.append(card.scheduled_days)
        moment = card.due
    assert intervals == sorted(intervals)
    assert intervals[-1] > intervals[0] * 10


def test_reviewing_late_is_used_as_evidence(scheduler: FSRS) -> None:
    """The substantive improvement over SM-2: elapsed time is an input, not ignored."""
    card, _ = scheduler.review(new_card("c", now=EPOCH), Rating.GOOD, now=EPOCH)

    on_time, _ = scheduler.review(card, Rating.GOOD, now=card.due)
    very_late, _ = scheduler.review(card, Rating.GOOD, now=card.due + timedelta(days=60))
    assert very_late.stability != on_time.stability


def test_every_review_is_logged_with_before_and_after(scheduler: FSRS) -> None:
    card, _ = scheduler.review(new_card("c", now=EPOCH), Rating.GOOD, now=EPOCH)
    updated, log = scheduler.review(card, Rating.HARD, now=card.due)
    assert log.card_id == "c"
    assert log.stability_before == card.stability
    assert log.stability_after == updated.stability
    assert log.elapsed_days == pytest.approx(card.scheduled_days, abs=0.01)


# -------------------------------------------------------------------- preview


def test_preview_shows_all_four_buttons_in_order(scheduler: FSRS) -> None:
    card, _ = scheduler.review(new_card("c", now=EPOCH), Rating.GOOD, now=EPOCH)
    preview = scheduler.preview(card, now=card.due)
    assert set(preview) == {"again", "hard", "good", "easy"}
    assert preview["again"] < preview["hard"] < preview["good"] < preview["easy"]


# ------------------------------------------------------------------- due queue


def test_due_cards_returns_the_most_overdue_first() -> None:
    cards = [
        ScheduledCard(card_id="soon", due=EPOCH + timedelta(hours=1)),
        ScheduledCard(card_id="overdue", due=EPOCH - timedelta(days=5)),
        ScheduledCard(card_id="due", due=EPOCH - timedelta(hours=1)),
    ]
    ready = due_cards(cards, now=EPOCH)
    assert [card.card_id for card in ready] == ["overdue", "due"]


def test_due_cards_respects_a_limit() -> None:
    cards = [
        ScheduledCard(card_id=f"c{index}", due=EPOCH - timedelta(days=index))
        for index in range(1, 11)
    ]
    assert len(due_cards(cards, now=EPOCH, limit=3)) == 3


def test_due_cards_of_an_empty_queue() -> None:
    assert due_cards([], now=EPOCH) == []


def test_a_new_card_is_due_immediately() -> None:
    card = new_card("c", now=EPOCH)
    assert card.state is CardState.NEW
    assert due_cards([card], now=EPOCH) == [card]
