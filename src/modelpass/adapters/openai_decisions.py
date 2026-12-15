"""OpenAI's Decisions API, as ``openai-api`` serves :meth:`Bridge.decide` (2026-12-15).

The wire mapping only: pure functions over plain data, so the request modelpass
builds and the answers it reads can be tested without a client. The call itself
is :meth:`OpenAIAPIAdapter._decide <modelpass.adapters.openai_api.OpenAIAPIAdapter>`.

**Where every wire fact here was read**: OpenAI's "Create a decision" reference
(https://developers.openai.com/api/reference/resources/decisions/methods/create)
and its Decisions guide (https://developers.openai.com/api/docs/guides/decisions),
both on 2026-12-15. ``POST /v1/decisions`` takes ``model`` (the reference says
only ``gpt-6-luna`` is supported), ``input`` and ``questions`` (1 to 400), and
returns ``answers`` in question order, ``model`` and ``usage``.

**The installed SDK does not type this endpoint.** ``openai`` 2.32.0, the
version this runtime is pinned to, has no ``client.decisions`` (read
2026-12-15); the guide's ``client.decisions.create`` belongs to a later release.
The adapter therefore sends the request through the same client's generic
``post("/decisions", ...)``, which keeps everything the client was built with:
the connection's explicit key, its base URL, no retries, nothing ambient.

What is mapped:

* :class:`~modelpass.decisions.YesNo` -> ``{"type": "predicate", "name",
  "instructions"}``. The API has no field for what counts as yes or no, so a
  ``yes`` / ``no`` description is **appended to the instructions** on labelled
  lines, and the receipt says so. That is the one place this mapping writes
  prompt text of its own; the alternative was to drop a criterion the caller
  wrote, which changes the question silently.
* :class:`~modelpass.decisions.Choice` -> ``{"type": "choice", "name",
  "instructions", "choices": [{"value", "description"?}]}``. Values are sent as
  strings; the API's boolean choice values are not used.
* :class:`~modelpass.decisions.Score` -> ``{"type": "score", "name",
  "instructions", "levels": [{"label"}]}``. modelpass's level is one string, and
  it is sent as the level's ``label``.
* ``state``: a string is ``input`` as written. A JSON object, or an array of
  objects, is sent as one user message holding an ``input_json`` part, which is
  the API's own channel for structured data. Any other array (of strings, of
  numbers, mixed) has no such channel -- an array at the top of ``input`` means
  a list of messages -- and is sent as its compact JSON text, with a receipt
  note.

What is read back: ``predicate`` (a probability), ``choice`` and ``score`` (a
value, a confidence, per-option or per-level probabilities), and **``refusal``**,
which the API may return for one question while answering the others. A refusal
becomes a :class:`~modelpass.decisions.RefusedAnswer` under that question's
name; it is not an error and is never turned into an answer.

What is not sent: images, message history, tool calls, ``prompt_cache_key``,
``prompt_cache_options`` and ``safety_identifier``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from ..decisions import (
    Answer,
    Choice,
    ChoiceAnswer,
    DecisionRequest,
    Question,
    RefusedAnswer,
    Score,
    ScoreAnswer,
    YesNo,
    YesNoAnswer,
)
from ..types import TokenUsage

__all__ = [
    "DECISIONS_MODEL",
    "DECISIONS_PATH",
    "MAX_QUESTIONS",
    "answer_from_wire",
    "decision_notes",
    "input_param",
    "question_param",
    "read_answers",
    "request_body",
    "token_usage",
]

#: The path under the client's base URL (``https://api.openai.com/v1``).
DECISIONS_PATH = "/decisions"

#: The model a decision runs on when the call names none. The reference states
#: only this one is supported (read 2026-12-15). Deliberately **not** the
#: connection's own ``model``: that is the connection's chat model, and a
#: decision sent to it would be refused.
DECISIONS_MODEL = "gpt-6-luna"

#: The most questions one request may carry (reference, read 2026-12-15).
MAX_QUESTIONS = 400


def _instructions(question: YesNo) -> str:
    lines = [question.instructions]
    if question.yes is not None:
        lines.append(f"Yes means: {question.yes}")
    if question.no is not None:
        lines.append(f"No means: {question.no}")
    return "\n".join(lines)


def question_param(name: str, question: Question) -> dict[str, Any]:
    """One question in the Decisions API's shape, carrying the caller's name."""
    if isinstance(question, YesNo):
        return {"type": "predicate", "name": name, "instructions": _instructions(question)}
    if isinstance(question, Choice):
        choices = []
        for value, description in question.options.items():
            choice: dict[str, Any] = {"value": value}
            if description is not None:
                choice["description"] = description
            choices.append(choice)
        return {
            "type": "choice",
            "name": name,
            "instructions": question.instructions,
            "choices": choices,
        }
    if isinstance(question, Score):
        return {
            "type": "score",
            "name": name,
            "instructions": question.instructions,
            "levels": [{"label": level} for level in question.levels],
        }
    raise TypeError(f"not a decision question: {type(question).__name__}")


def _is_json_part(state: Any) -> bool:
    """Whether ``state`` fits ``input_json``: an object, or an array of objects."""
    if isinstance(state, Mapping):
        return True
    return (
        isinstance(state, Sequence)
        and not isinstance(state, (str, bytes))
        and all(isinstance(item, Mapping) for item in state)
    )


def input_param(state: Any) -> Any:
    """``state`` as the request's ``input``. See the module docstring for the rule."""
    if isinstance(state, str):
        return state
    if _is_json_part(state):
        return [{"role": "user", "content": [{"type": "input_json", "data": state}]}]
    return json.dumps(state, allow_nan=False, separators=(",", ":"))


def request_body(model: str, decision: DecisionRequest) -> dict[str, Any]:
    """The request for one call: ``model``, ``input`` and the named questions."""
    return {
        "model": model,
        "input": input_param(decision.state),
        "questions": [question_param(name, q) for name, q in decision.questions],
    }


def decision_notes(decision: DecisionRequest) -> tuple[str, ...]:
    """What the mapping did that the caller did not literally write, for the receipt."""
    notes: list[str] = []
    folded = [
        name
        for name, question in decision.questions
        if isinstance(question, YesNo) and (question.yes or question.no)
    ]
    if folded:
        notes.append(
            "the Decisions API has no field for what counts as yes or no, so the "
            "yes/no descriptions were appended to the instructions on 'Yes means:' "
            f"/ 'No means:' lines for: {', '.join(folded)}"
        )
    state = decision.state
    if not isinstance(state, str):
        if _is_json_part(state):
            notes.append("the state is sent as one input_json part in a user message")
        else:
            notes.append(
                "the state is an array that is not all objects, which input_json "
                "does not take, so it is sent as its compact JSON text"
            )
    return tuple(notes)


def _count(mapping: Any, key: str) -> int:
    value = mapping.get(key) if isinstance(mapping, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def token_usage(usage: Any) -> TokenUsage:
    """The response's usage on modelpass's token fields.

    ``input_tokens_details`` carries ``cached_tokens`` and ``cache_write_tokens``.
    :class:`~modelpass.types.TokenUsage` counts both *beside* ``input_tokens``,
    so both are subtracted from the vendor's ``input_tokens``, the same
    correction ``openai_api.token_usage`` makes for the cached prefix. **That
    both sit inside ``input_tokens`` is read from the field's name and from the
    reference's own example, where they are zero; it has not been observed on a
    cached call.**
    """
    details = usage.get("input_tokens_details") if isinstance(usage, Mapping) else None
    cached = _count(details, "cached_tokens")
    written = _count(details, "cache_write_tokens")
    out_details = usage.get("output_tokens_details") if isinstance(usage, Mapping) else None
    reasoning = out_details.get("reasoning_tokens") if isinstance(out_details, Mapping) else None
    return TokenUsage(
        input_tokens=max(_count(usage, "input_tokens") - cached - written, 0),
        output_tokens=_count(usage, "output_tokens"),
        cached_input_tokens=cached,
        cache_write_tokens=written,
        reasoning_output_tokens=(
            reasoning
            if isinstance(reasoning, int) and not isinstance(reasoning, bool)
            else None
        ),
    )


def answer_from_wire(name: str, question: Question, value: Any) -> Answer:
    """Read one answer, or raise ``ValueError`` saying why it cannot be read.

    A ``refusal`` is an answer the API is allowed to give to any question. Any
    other type must be the one the question asked for, and must be about the
    question's own options or levels.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"the answer to {name!r} is not an object")
    kind = value.get("type")
    if kind == "refusal":
        return RefusedAnswer()
    if isinstance(question, YesNo):
        if kind != "predicate":
            raise ValueError(f"the answer to {name!r} has type {kind!r}, expected 'predicate'")
        return YesNoAnswer(probability=value.get("probability"))
    rows = value.get("probabilities")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError(f"the answer to {name!r} carries no probabilities list")
    if not all(isinstance(row, Mapping) for row in rows):
        raise ValueError(f"the answer to {name!r} has a probability that is not an object")
    if isinstance(question, Choice):
        if kind != "choice":
            raise ValueError(f"the answer to {name!r} has type {kind!r}, expected 'choice'")
        choice = value.get("choice")
        # Typed, as the reference says: the string "true" and the boolean true
        # are different values, and only strings were sent.
        if not isinstance(choice, str) or choice not in question.options:
            raise ValueError(
                f"the answer to {name!r} chose {choice!r}, which the question did not offer"
            )
        by_value = {row.get("value"): row.get("probability") for row in rows}
        if len(by_value) != len(rows) or set(by_value) != set(question.options):
            raise ValueError(f"the answer to {name!r} does not give one probability per option")
        return ChoiceAnswer(
            choice=choice,
            confidence=value.get("confidence"),
            probabilities={option: by_value[option] for option in question.options},
        )
    if kind != "score":
        raise ValueError(f"the answer to {name!r} has type {kind!r}, expected 'score'")
    by_level = {row.get("value"): row.get("probability") for row in rows}
    levels = list(range(len(question.levels)))
    if (
        len(by_level) != len(rows)
        or any(isinstance(key, bool) or not isinstance(key, int) for key in by_level)
        or set(by_level) != set(levels)
    ):
        raise ValueError(f"the answer to {name!r} does not give one probability per level")
    return ScoreAnswer(
        score=value.get("score"),
        confidence=value.get("confidence"),
        probabilities=tuple(by_level[level] for level in levels),
    )


def read_answers(decision: DecisionRequest, wire: Any) -> dict[str, Answer]:
    """Every answer, in question order, or ``ValueError``.

    The API answers in question order and echoes each question's name. Both are
    checked: an answer is read against the question at its position, and its
    echoed name must be that question's.
    """
    if not isinstance(wire, Sequence) or isinstance(wire, (str, bytes)):
        raise ValueError("the response carries no answers list")
    if len(wire) != len(decision.questions):
        raise ValueError(
            f"the response has {len(wire)} answers to {len(decision.questions)} questions"
        )
    answers: dict[str, Answer] = {}
    for (name, question), value in zip(decision.questions, wire, strict=True):
        echoed = value.get("name") if isinstance(value, Mapping) else None
        if echoed != name:
            raise ValueError(
                f"the answer in the position of {name!r} is named {echoed!r}"
            )
        answers[name] = answer_from_wire(name, question, value)
    return answers
