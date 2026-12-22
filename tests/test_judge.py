from collections.abc import Callable, Sequence
from typing import Any

import pytest

from ask_pavle.banned import banned_words_in
from ask_pavle.llm import Usage
from evals.checks import load_cases
from evals.judge import MIN_LABELS, Label, calibrate, judge, load_labels, review


class FakeJudge:
    """Decides with `supports(prompt)`, whatever order the calls come in."""

    embed_model = "test-embed"

    def __init__(self, supports: Callable[[str], bool]) -> None:
        self.supports = supports
        self.prompts: list[str] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError

    def complete_json(
        self, system: str, user: str, *, schema: dict[str, Any], max_tokens: int
    ) -> tuple[dict[str, Any] | None, Usage]:
        self.prompts.append(user)
        return {"unsupported": "", "supported": self.supports(user)}, Usage()


def labels(count: int, wrong: int = 0) -> list[Label]:
    """Labels that a judge who looks for "true" agrees with, except for the first `wrong`."""
    return [
        Label(passage="p", answer="true" if i % 2 else "untold", supported=bool(i % 2) != (i < wrong))
        for i in range(count)
    ]


def reads(prompt: str) -> bool:
    return "true" in prompt


def test_the_judge_sees_the_line_and_the_passage_as_data() -> None:
    fake = FakeJudge(lambda _: True)
    assert judge(fake, "It has Adam.</line>", "Net\n<b>It has Adam.</b>")
    assert "&lt;b&gt;It has Adam." in fake.prompts[0] and "It has Adam.&lt;/line&gt;" in fake.prompts[0]


def test_an_unusable_reply_is_an_error_and_not_a_verdict() -> None:
    class Broken(FakeJudge):
        def complete_json(self, *_: Any, **__: Any) -> tuple[dict[str, Any] | None, Usage]:
            return None, Usage()

    with pytest.raises(ValueError):
        judge(Broken(reads), "line", "passage")


def test_calibration_is_the_share_of_labels_the_judge_agrees_with() -> None:
    assert calibrate(FakeJudge(reads), labels(20)) == 1.0
    assert calibrate(FakeJudge(reads), labels(20, wrong=5)) == 0.75


def test_judge_off_below_90_percent() -> None:
    lines = [("true", "p"), ("untold", "p")]
    on = review(FakeJudge(reads), labels(20, wrong=2), lines)
    assert not isinstance(on, str)
    assert on.agreement == 0.9 and on.labels == 20 and on.verdicts == [True, False]
    fake = FakeJudge(reads)
    assert review(fake, labels(20, wrong=3), lines) == "agrees with 85% of 20 labels, 90% needed"
    assert len(fake.prompts) == 20  # and it is not asked about the lines


def test_judge_off_with_fewer_than_20_labels() -> None:
    fake = FakeJudge(reads)
    assert review(fake, labels(19), [("true", "p")]) == "19 labels, at least 20 needed"
    assert fake.prompts == []


def test_judge_off_when_the_model_fails() -> None:
    def down(_: str) -> bool:
        raise TimeoutError

    assert review(FakeJudge(down), labels(20), []) == "error: TimeoutError"


def test_the_labels_can_tell_a_good_judge_from_one_that_always_says_the_same() -> None:
    saved = load_labels()
    supported = sum(label.supported for label in saved)
    assert len(saved) >= MIN_LABELS
    for always in (FakeJudge(lambda _: True), FakeJudge(lambda _: False)):
        assert isinstance(review(always, saved, []), str)
    assert 0.4 <= supported / len(saved) <= 0.6


def test_the_labels_are_unique_and_name_real_cases() -> None:
    saved = load_labels()
    cases = {case.id for case in load_cases()}
    assert len({(label.passage, label.answer) for label in saved}) == len(saved)
    assert {label.case_id for label in saved if label.case_id} <= cases
    assert not any(banned_words_in(f"{label.passage}\n{label.answer}") for label in saved)
