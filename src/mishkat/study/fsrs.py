"""FSRS-4.5 — the spaced-repetition scheduler.

Generating flashcards is the easy half; deciding when to show each card again is what
decides whether anything is retained. FSRS models a card with two variables:

* **stability** — how many days until the probability of recall falls to 90%;
* **difficulty** — 0 to 10, how hard *this* item is for *this* learner.

Both are updated from the grade *and* the elapsed interval, which is the substantive
improvement over SM-2: reviewing a card three days late is evidence about your memory,
and SM-2 throws that evidence away.

The 17 weights below are the published FSRS-4.5 defaults, fitted on a large public
review dataset. They are not fitted to this user — see ADR 0004 for why that is a stated
limitation rather than a hidden one.

Implemented here rather than taken from a package so it can be unit-tested against the
reference vectors in the specification, which is what `tests/test_fsrs.py` does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from mishkat.schemas import CardState, Rating, ReviewLog, ScheduledCard

#: The published FSRS-4.5 default weights.
DEFAULT_WEIGHTS: tuple[float, ...] = (
    0.4872,
    1.4003,
    3.7145,
    13.8206,  # w0-w3: initial stability per grade
    5.1618,
    1.2298,
    0.8975,
    0.031,  # w4-w7: initial difficulty, difficulty update
    1.6474,
    0.1367,
    1.0461,  # w8-w10: stability growth
    2.1072,
    0.0793,
    0.3246,
    1.587,  # w11-w14: lapse / forgetting
    0.2272,
    2.8755,  # w15-w16: hard penalty, easy bonus
)

#: The decay constant of the FSRS forgetting curve.
DECAY = -0.5
#: Derived so that retrievability is exactly 0.9 at t = stability.
FACTOR = 0.9 ** (1 / DECAY) - 1

#: Learning-phase steps, in minutes, before a card graduates to daily review.
LEARNING_STEPS_MINUTES: tuple[float, ...] = (1.0, 10.0)
RELEARNING_STEPS_MINUTES: tuple[float, ...] = (10.0,)

#: Intervals are clamped to this range. A one-day floor keeps a lapsed card in
#: tomorrow's queue; the ceiling stops a very stable card from disappearing for decades.
MIN_INTERVAL_DAYS = 1.0
MAX_INTERVAL_DAYS = 36_500.0


def _now() -> datetime:
    return datetime.now(UTC)


def retrievability(stability: float, elapsed_days: float) -> float:
    """Probability of recalling a card with this stability after ``elapsed_days``.

    The FSRS forgetting curve: ``R(t) = (1 + FACTOR · t/S) ^ DECAY``. At ``t = S`` it
    returns exactly 0.9, which is what makes stability interpretable as "days until 90%".
    """
    if stability <= 0:
        return 0.0
    return float((1 + FACTOR * max(elapsed_days, 0.0) / stability) ** DECAY)


@dataclass(slots=True)
class FSRS:
    """The scheduler. Stateless across cards; all state lives on the card."""

    weights: tuple[float, ...] = DEFAULT_WEIGHTS
    #: Retention the scheduler aims for at the due date. Lower means longer intervals
    #: and less studying, at the cost of remembering less. This is the learner's dial.
    request_retention: float = 0.9
    maximum_interval_days: float = MAX_INTERVAL_DAYS

    def __post_init__(self) -> None:
        if len(self.weights) != 17:
            raise ValueError(f"FSRS needs 17 weights, got {len(self.weights)}")
        if not 0.7 <= self.request_retention <= 0.99:
            raise ValueError(
                f"request_retention must be between 0.70 and 0.99, got {self.request_retention}"
            )

    # ------------------------------------------------------------------ first review

    def initial_stability(self, rating: Rating) -> float:
        """Stability after the very first review — w0..w3, indexed by grade."""
        return max(self.weights[int(rating) - 1], 0.1)

    def initial_difficulty(self, rating: Rating) -> float:
        """Difficulty after the very first review: ``w4 - w5·(g-3)``, clamped to 1..10."""
        return self._clamp_difficulty(self.weights[4] - self.weights[5] * (int(rating) - 3))

    # ----------------------------------------------------------------- later reviews

    @staticmethod
    def _clamp_difficulty(value: float) -> float:
        return min(max(value, 1.0), 10.0)

    def next_difficulty(self, difficulty: float, rating: Rating) -> float:
        """Update difficulty, with mean reversion toward the 'easy' anchor.

        Without the reversion term, difficulty ratchets in one direction over a long
        review history and every card eventually pins at 10.
        """
        delta = difficulty - self.weights[6] * (int(rating) - 3)
        anchor = self.initial_difficulty(Rating.EASY)
        reverted = self.weights[7] * anchor + (1 - self.weights[7]) * delta
        return self._clamp_difficulty(reverted)

    def next_stability_on_success(
        self, difficulty: float, stability: float, retrievability_now: float, rating: Rating
    ) -> float:
        """Stability after a successful recall.

        Growth is largest when retrievability was *low* — recalling something you had
        nearly forgotten teaches your memory more than drilling something fresh. That is
        the spacing effect, and it is why this term uses ``e^(w10·(1-R)) - 1``.
        """
        hard_penalty = self.weights[15] if rating is Rating.HARD else 1.0
        easy_bonus = self.weights[16] if rating is Rating.EASY else 1.0
        growth = (
            math.exp(self.weights[8])
            * (11 - difficulty)
            * (stability ** -self.weights[9])
            * (math.exp(self.weights[10] * (1 - retrievability_now)) - 1)
            * hard_penalty
            * easy_bonus
        )
        return float(max(stability * (1 + growth), MIN_INTERVAL_DAYS * 0.1))

    def next_stability_on_lapse(
        self, difficulty: float, stability: float, retrievability_now: float
    ) -> float:
        """Stability after a lapse. Never allowed to exceed the pre-lapse stability."""
        lapsed = (
            self.weights[11]
            * (difficulty ** -self.weights[12])
            * ((stability + 1) ** self.weights[13] - 1)
            * math.exp(self.weights[14] * (1 - retrievability_now))
        )
        return float(max(min(lapsed, stability), 0.1))

    def interval_days(self, stability: float) -> float:
        """Days until retrievability falls to ``request_retention``.

        Inverting the forgetting curve: ``t = S/FACTOR · (retention^(1/DECAY) - 1)``.
        """
        raw = (stability / FACTOR) * (self.request_retention ** (1 / DECAY) - 1)
        return float(min(max(round(raw), MIN_INTERVAL_DAYS), self.maximum_interval_days))

    # ------------------------------------------------------------------------ review

    def review(
        self, card: ScheduledCard, rating: Rating, *, now: datetime | None = None
    ) -> tuple[ScheduledCard, ReviewLog]:
        """Apply one review and return the updated card plus its audit record."""
        moment = now or _now()
        elapsed_days = (
            max((moment - card.last_review).total_seconds() / 86400.0, 0.0)
            if card.last_review is not None
            else 0.0
        )

        if card.state is CardState.NEW:
            stability = self.initial_stability(rating)
            difficulty = self.initial_difficulty(rating)
            recall = 1.0
        else:
            recall = retrievability(card.stability, elapsed_days)
            difficulty = self.next_difficulty(card.difficulty, rating)
            stability = (
                self.next_stability_on_lapse(difficulty, card.stability, recall)
                if rating is Rating.AGAIN
                else self.next_stability_on_success(difficulty, card.stability, recall, rating)
            )

        state, scheduled_days, due = self._schedule(card.state, rating, stability, moment)

        updated = ScheduledCard(
            card_id=card.card_id,
            state=state,
            stability=round(stability, 4),
            difficulty=round(difficulty, 4),
            due=due,
            last_review=moment,
            reps=card.reps + 1,
            lapses=card.lapses
            + (1 if rating is Rating.AGAIN and card.state is CardState.REVIEW else 0),
            scheduled_days=scheduled_days,
        )
        log = ReviewLog(
            card_id=card.card_id,
            rating=rating,
            reviewed_at=moment,
            elapsed_days=round(elapsed_days, 4),
            scheduled_days=scheduled_days,
            stability_before=card.stability,
            stability_after=updated.stability,
            difficulty_after=updated.difficulty,
            state_before=card.state,
            state_after=updated.state,
        )
        return updated, log

    def _schedule(
        self, state: CardState, rating: Rating, stability: float, moment: datetime
    ) -> tuple[CardState, float, datetime]:
        """Decide the next state and due date, honouring the learning steps.

        A brand-new card graded 'Good' comes back in ten minutes, not in three days.
        Skipping the learning phase is the single most common way a home-grown scheduler
        feels wrong to use.
        """
        if state in (CardState.NEW, CardState.LEARNING):
            if rating is Rating.AGAIN:
                return (
                    CardState.LEARNING,
                    0.0,
                    moment + timedelta(minutes=LEARNING_STEPS_MINUTES[0]),
                )
            if rating is Rating.HARD:
                return (
                    CardState.LEARNING,
                    0.0,
                    moment + timedelta(minutes=LEARNING_STEPS_MINUTES[-1]),
                )
            days = self.interval_days(stability)
            return CardState.REVIEW, days, moment + timedelta(days=days)

        if state is CardState.RELEARNING:
            if rating is Rating.AGAIN:
                return (
                    CardState.RELEARNING,
                    0.0,
                    moment + timedelta(minutes=RELEARNING_STEPS_MINUTES[0]),
                )
            days = self.interval_days(stability)
            return CardState.REVIEW, days, moment + timedelta(days=days)

        # state is REVIEW
        if rating is Rating.AGAIN:
            return (
                CardState.RELEARNING,
                0.0,
                moment + timedelta(minutes=RELEARNING_STEPS_MINUTES[0]),
            )
        days = self.interval_days(stability)
        return CardState.REVIEW, days, moment + timedelta(days=days)

    # ------------------------------------------------------------------- projection

    def preview(self, card: ScheduledCard, *, now: datetime | None = None) -> dict[str, float]:
        """The interval each grade would produce, in days — what the UI shows on the buttons."""
        moment = now or _now()
        preview: dict[str, float] = {}
        for rating in Rating:
            updated, _ = self.review(card, rating, now=moment)
            preview[rating.name.lower()] = round(
                (updated.due - moment).total_seconds() / 86400.0, 4
            )
        return preview


def new_card(card_id: str, *, now: datetime | None = None) -> ScheduledCard:
    """A card that has never been reviewed, due immediately."""
    return ScheduledCard(card_id=card_id, state=CardState.NEW, due=now or _now())


def due_cards(
    cards: list[ScheduledCard], *, now: datetime | None = None, limit: int | None = None
) -> list[ScheduledCard]:
    """Cards ready for review, most overdue first.

    Ordering by due date rather than by insertion means the card you are closest to
    forgetting is the one you see first, which is the entire point of the schedule.
    """
    moment = now or _now()
    ready = [card for card in cards if card.due <= moment]
    ready.sort(key=lambda card: card.due)
    return ready[:limit] if limit is not None else ready
