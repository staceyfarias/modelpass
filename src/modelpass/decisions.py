"""Typed decisions: questions with bounded answers, and no prose (2026-12-15).

A *decision model* (the vendors also say "System One model") takes a block of
state and a set of named, typed questions and returns one typed answer per
question, each with probabilities. It generates no text. That is a different
call from :meth:`Bridge.chat <modelpass.bridge.Bridge.chat>`, so it has its own
door, :meth:`Bridge.decide <modelpass.bridge.Bridge.decide>`, and this module is
its vocabulary.

Three question types, chosen because every vendor read on 2026-12-15 has all
three under some name:

================  ==========  ===============  ===============================
here              TypeSafe    OpenAI           what comes back
================  ==========  ===============  ===============================
:class:`YesNo`    ``noul``    ``predicate``    the probability of *yes*
:class:`Choice`   ``choice``  ``choice``       one option, per-option
                                               probabilities, a confidence
:class:`Score`    ``score``   ``score``        an expected level, per-level
                                               probabilities, a confidence
================  ==========  ===============  ===============================

TypeSafe's is ``POST /v1/systemone`` (the ``typesafe-api`` runtime); OpenAI's is
``POST /v1/decisions`` (``openai-api``). One vocabulary, two wire shapes.

**modelpass applies no threshold.** A :class:`YesNoAnswer` is a probability and
stays one; where "yes" starts is the caller's decision, in the way a retry is
(``modelpass.retry``). The independent evaluations read for this module found a
threshold picked on one sample missing its target on the next about half the
time, which is a number a library has no business hiding behind a boolean.

**A question may be refused.** Where a vendor can decline one question while
answering the rest, that question's answer is a :class:`RefusedAnswer`. It is
never converted to a probability or dropped.

**Nothing here emulates a decision model with a chat model.** A chat model asked
through ``schema=`` returns an answer and no distribution, and a confidence it
is asked to state is not one it computed. :meth:`Bridge.decide` on a runtime
with no decision endpoint is refused before anything is sent.

A vendor-specific question type (TypeSafe's ``box``, which locates something in
an image) has no place in this vocabulary until a second vendor has it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from .types import TokenUsage

if TYPE_CHECKING:
    from .preflight import Receipt
    from .types import AgentEvent, TerminalStatus

__all__ = [
    "MAX_CHOICE_OPTIONS",
    "MAX_SCORE_LEVELS",
    "Answer",
    "Choice",
    "ChoiceAnswer",
    "Decision",
    "DecisionRequest",
    "Question",
    "RefusedAnswer",
    "Score",
    "ScoreAnswer",
    "YesNo",
    "YesNoAnswer",
    "coerce_questions",
    "validate_state",
]

#: The most options one :class:`Choice` may offer. TypeSafe's ``ChoiceQuestion``
#: types ``criteria`` with ``maxProperties: 255`` (api.typesafe.ai/openapi.json
#: 0.2.0, read 2026-12-15), and OpenAI's Decisions guide states 2 to 255.
MAX_CHOICE_OPTIONS = 255

#: The most levels one :class:`Score` may have. TypeSafe's ``ScoreQuestion``
#: types ``criteria`` with ``maxItems: 10``; OpenAI's guide states 2 to 10.
MAX_SCORE_LEVELS = 10


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value


def _optional_text(value: Any, what: str) -> str | None:
    if value is None:
        return None
    return _text(value, what)


@dataclass(frozen=True, slots=True)
class YesNo:
    """A yes/no question, or a statement to judge true or false.

    ``yes`` and ``no`` optionally say what counts as each. The answer is a
    :class:`YesNoAnswer`: a probability, not a boolean.
    """

    kind: ClassVar[str] = "yes_no"

    instructions: str
    yes: str | None = None
    no: str | None = None

    def __post_init__(self) -> None:
        _text(self.instructions, "YesNo.instructions")
        _optional_text(self.yes, "YesNo.yes")
        _optional_text(self.no, "YesNo.no")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.kind, "instructions": self.instructions}
        if self.yes is not None:
            out["yes"] = self.yes
        if self.no is not None:
            out["no"] = self.no
        return out


@dataclass(frozen=True, slots=True)
class Choice:
    """Pick exactly one of a fixed set of options.

    ``options`` maps each option's name to a description of when it applies, or
    to ``None`` to let the name speak for itself. A plain sequence of names is
    accepted and means every description is ``None``. Order is kept.

    Two to :data:`MAX_CHOICE_OPTIONS` options: one option is not a choice, and
    the floor of two is what both vendors read accept.
    """

    kind: ClassVar[str] = "choice"

    instructions: str
    options: Mapping[str, str | None] | Sequence[str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.instructions, "Choice.instructions")
        raw: Any = self.options
        if isinstance(raw, Mapping):
            pairs = list(raw.items())
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            pairs = [(name, None) for name in raw]
        else:
            raise ValueError(
                "Choice.options must be a mapping of option name to description, "
                "or a sequence of option names"
            )
        options: dict[str, str | None] = {}
        for name, description in pairs:
            _text(name, "a Choice option name")
            if name in options:
                raise ValueError(f"Choice option {name!r} is listed twice")
            options[name] = _optional_text(
                description, f"the description of Choice option {name!r}"
            )
        if not 2 <= len(options) <= MAX_CHOICE_OPTIONS:
            raise ValueError(
                f"a Choice takes 2 to {MAX_CHOICE_OPTIONS} options, got {len(options)}"
            )
        object.__setattr__(self, "options", options)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.kind,
            "instructions": self.instructions,
            "options": dict(self.options),
        }


@dataclass(frozen=True, slots=True)
class Score:
    """Rate against an ordered rubric.

    ``levels`` describes each level from lowest to highest; a level's position
    is its score, starting at ``0``. Two to :data:`MAX_SCORE_LEVELS` levels.
    """

    kind: ClassVar[str] = "score"

    instructions: str
    levels: Sequence[str] = ()

    def __post_init__(self) -> None:
        _text(self.instructions, "Score.instructions")
        raw: Any = self.levels
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            raise ValueError("Score.levels must be a sequence of level descriptions")
        levels = tuple(_text(level, "a Score level description") for level in raw)
        if not 2 <= len(levels) <= MAX_SCORE_LEVELS:
            raise ValueError(
                f"a Score takes 2 to {MAX_SCORE_LEVELS} levels, got {len(levels)}"
            )
        object.__setattr__(self, "levels", levels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.kind,
            "instructions": self.instructions,
            "levels": list(self.levels),
        }


Question = YesNo | Choice | Score

_QUESTION_KINDS: dict[str, type] = {cls.kind: cls for cls in (YesNo, Choice, Score)}


def _coerce_question(name: str, value: Any) -> Question:
    if isinstance(value, (YesNo, Choice, Score)):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(
            f"question {name!r} must be a YesNo, Choice or Score, or a mapping "
            "with a 'type' of 'yes_no', 'choice' or 'score'"
        )
    fields = dict(value)
    kind = fields.pop("type", None)
    cls = _QUESTION_KINDS.get(kind) if isinstance(kind, str) else None
    if cls is None:
        valid = ", ".join(repr(k) for k in _QUESTION_KINDS)
        raise ValueError(
            f"question {name!r} has type {kind!r}; expected one of {valid}"
        )
    try:
        return cls(**fields)
    except TypeError as exc:
        raise ValueError(f"question {name!r} is malformed: {exc}") from None


def coerce_questions(
    questions: Mapping[str, Question | Mapping[str, Any]],
) -> tuple[tuple[str, Question], ...]:
    """Normalize the ``questions=`` argument, keeping the caller's order.

    The names are the caller's and come back as the keys of
    :attr:`Decision.answers`. At least one question; every name a non-empty
    string.
    """
    if not isinstance(questions, Mapping):
        raise ValueError(
            "questions must be a mapping of a name you choose to a YesNo, Choice "
            "or Score"
        )
    if not questions:
        raise ValueError("a decision needs at least one question")
    out: list[tuple[str, Question]] = []
    for name, value in questions.items():
        _text(name, "a question name")
        out.append((name, _coerce_question(name, value)))
    return tuple(out)


def validate_state(state: Any) -> Any:
    """Check ``state`` is something every decision endpoint read so far accepts.

    A non-empty string, or a JSON object or array: TypeSafe types ``state`` as
    ``string | object | array`` (openapi.json 0.2.0, read 2026-12-15). It must
    serialize as JSON with finite numbers, because that is how it is sent.
    Returned unchanged: modelpass does not rewrite what the questions are about.
    """
    if isinstance(state, str):
        if not state.strip():
            raise ValueError("state must not be empty")
        return state
    if isinstance(state, (bytes, bytearray)) or not isinstance(state, (Mapping, Sequence)):
        raise ValueError("state must be a string, a mapping or a sequence")
    try:
        json.dumps(state, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"state must serialize as JSON with finite numbers: {exc}") from None
    return state


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    """What one ``decide()`` call asks: the state, and the named questions."""

    state: Any
    questions: tuple[tuple[str, Question], ...]

    @classmethod
    def build(
        cls, state: Any, questions: Mapping[str, Question | Mapping[str, Any]]
    ) -> DecisionRequest:
        return cls(state=validate_state(state), questions=coerce_questions(questions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "questions": {name: question.to_dict() for name, question in self.questions},
        }


def _probability(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite")
    return number


@dataclass(frozen=True, slots=True)
class YesNoAnswer:
    """The probability that the answer is *yes*, from 0 to 1.

    Near 0.5 the model is unsure. There is no boolean here on purpose: the
    threshold is the caller's.
    """

    kind: ClassVar[str] = "yes_no"

    probability: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "probability", _probability(self.probability, "a yes/no probability")
        )

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.kind, "probability": self.probability}


@dataclass(frozen=True, slots=True)
class ChoiceAnswer:
    """The option picked, how sure the model is, and every option's probability."""

    kind: ClassVar[str] = "choice"

    choice: str
    confidence: float
    probabilities: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.choice, "a choice")
        object.__setattr__(
            self, "confidence", _probability(self.confidence, "a choice confidence")
        )
        object.__setattr__(
            self,
            "probabilities",
            {
                _text(name, "an option name"): _probability(
                    value, f"the probability of option {name!r}"
                )
                for name, value in dict(self.probabilities).items()
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.kind,
            "choice": self.choice,
            "confidence": self.confidence,
            "probabilities": dict(self.probabilities),
        }


@dataclass(frozen=True, slots=True)
class ScoreAnswer:
    """The expected level, how sure the model is, and every level's probability.

    ``score`` is the probability-weighted average of the level indices, so it
    may fall between two levels. ``probabilities[i]`` is the probability of
    level ``i``, in the order the question listed its levels.
    """

    kind: ClassVar[str] = "score"

    score: float
    confidence: float
    probabilities: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "score", _probability(self.score, "a score"))
        object.__setattr__(
            self, "confidence", _probability(self.confidence, "a score confidence")
        )
        object.__setattr__(
            self,
            "probabilities",
            tuple(
                _probability(value, f"the probability of level {index}")
                for index, value in enumerate(self.probabilities)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.kind,
            "score": self.score,
            "confidence": self.confidence,
            "probabilities": list(self.probabilities),
        }


@dataclass(frozen=True, slots=True)
class RefusedAnswer:
    """The model declined to answer this one question.

    Not an error and not an answer: the other questions in the same call may
    still have been answered, and a refusal is never turned into a probability.
    A caller reading ``decision["name"]`` should expect this type wherever the
    runtime can refuse per question: ``openai-api`` can, and ``typesafe-api``'s
    response has no such shape.
    """

    kind: ClassVar[str] = "refusal"

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.kind}


Answer = YesNoAnswer | ChoiceAnswer | ScoreAnswer | RefusedAnswer


@dataclass(frozen=True, slots=True)
class Decision:
    """What :meth:`Bridge.decide <modelpass.bridge.Bridge.decide>` returns.

    ``answers`` has one entry per question, under the name the caller gave it,
    in the caller's order; ``decision["name"]`` reads one. ``model`` is the id
    the vendor says answered, which may be a versioned id where an alias was
    asked for. ``usage``, ``receipt``, ``status``, ``reason`` and ``events``
    mean what they mean on :class:`~modelpass.bridge.Answer`; ``status`` is
    always ``ok`` on an object you hold, because every other ending raises.
    """

    answers: Mapping[str, Answer]
    usage: TokenUsage
    receipt: Receipt
    status: TerminalStatus
    connection: str
    model: str | None = None
    reason: str | None = None
    events: tuple[AgentEvent, ...] = field(default=(), repr=False)

    def __getitem__(self, name: str) -> Answer:
        return self.answers[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.answers)

    def __len__(self) -> int:
        return len(self.answers)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form (D11). The events are left out; ask each for its own."""
        return {
            "answers": {name: answer.to_dict() for name, answer in self.answers.items()},
            "model": self.model,
            "usage": self.usage.to_dict(),
            "receipt": self.receipt.to_dict(),
            "status": str(self.status),
            "reason": self.reason,
            "connection": self.connection,
        }
