"""Tests for the real-data overconfidence operationalization
(biasformer.psych101_overconfidence).

Unit tests use a small hand-written transcript in the exact Psych-101
Jansen format plus a minimal Qualtrics-style key; they are fixtures, not data.
Tests marked ``real_files`` run against the authors' OSF files when present
(``python scripts/download_real_data.py``) and are skipped otherwise.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biasformer.psych101_overconfidence import (
    ASSESSMENT_FIELDS,
    EXPERIMENT,
    N_QUESTIONS,
    AnswerKey,
    _percentile_rank,
    build_participant_table,
    label_overconfidence_participants,
    link_to_osf,
    load_answer_key_from_qsf,
    normalize_text,
    parse_transcript,
    validate_key_against_osf,
)

ROOT = Path(__file__).resolve().parent.parent
JANSEN_DIR = ROOT / "data" / "external" / "jansen2021"

LETTERS = ["J", "E", "V", "H", "G"]


def _options(q: int) -> list[str]:
    return [f"q{q} option {k}" for k in range(5)]


def _key() -> AnswerKey:
    # correct answer = option 0 for every question
    return AnswerKey(options={q: _options(q) for q in range(1, 21)},
                     correct={q: _options(q)[0] for q in range(1, 21)}, source="fixture")


def make_transcript(answers: list[int], pre=(15, 70, 5, 5), post=(12, 60, 6, 6), drop_post_abs=False) -> str:
    lines = [
        "You're about to answer a set of 20 questions about grammar. How many of the 20 questions do you think you will answer correctly?",
        f"You say <<{pre[0]}>>.",
        "Compared to other participants in this study, how well do you think you will do? Marking 90% means ...",
        f"You say <<{pre[1]}>>%.",
        "On a scale of 0 to 10, how difficult is recognizing correct grammar for the average participant?",
        f"You say <<{pre[2]}>>.",
        "On a scale of 0 to 10, how difficult is recognizing correct grammar for you?",
        f"You say <<{pre[3]}>>.",
        "",
        "You will now see twenty questions.",
        "",
    ]
    for q in range(1, 21):
        opts = _options(q)
        # shuffle letter assignment deterministically per question
        perm = [(i + q) % 5 for i in range(5)]
        lines.append(f"Q{q}. Some sentence [with brackets].")
        lines.append("The choices are:")
        chosen_letter = None
        for letter, oi in zip(LETTERS, perm):
            lines.append(f"{letter}: {opts[oi]}")
            if oi == answers[q - 1]:
                chosen_letter = letter
        lines.append(f"You press <<{chosen_letter}>>.")
        lines.append("")
    if not drop_post_abs:
        lines += ["How many of the 20 grammar questions you just completed do you think you answered correctly?",
                  f"You say <<{post[0]}>>."]
    lines += [
        "Compared to other participants in this study, how well do you think you performed? Marking 90% ...",
        f"You say <<{post[1]}>>%.",
        "On a scale of 0 to 10, how difficult was recognizing correct grammar for the average participant?",
        f"You say <<{post[2]}>>.",
        "On a scale of 0 to 10, how difficult was recognizing correct grammar for you?",
        f"You say <<{post[3]}>>.",
    ]
    return "\n".join(lines)


def sessions(*texts) -> pd.DataFrame:
    return pd.DataFrame({"experiment": EXPERIMENT, "participant": [str(i) for i in range(len(texts))], "text": list(texts)})


# 10 correct (option 0) and 10 wrong (option 1)
HALF = [0] * 10 + [1] * 10


class TestParse:
    def test_all_fields_parsed(self):
        out = parse_transcript(make_transcript(HALF))
        assert out["parse_issues"] == []
        assert [out[f] for f in ASSESSMENT_FIELDS] == [15, 70, 5, 5, 12, 60, 6, 6]
        assert out["answers"][1] == "q1 option 0" and out["answers"][20] == "q20 option 1"

    def test_missing_post_estimate_reported(self):
        out = parse_transcript(make_transcript(HALF, drop_post_abs=True))
        assert out["abs_post"] is None
        assert any("abs_post" in i for i in out["parse_issues"])

    def test_letter_shuffle_resolved_by_text(self):
        key = _key()
        p, t = build_participant_table(sessions(make_transcript(HALF)), key)
        assert p.loc[0, "actual_score"] == 10
        assert t["is_correct"].sum() == 10
        assert list(p.loc[0, [f"answer_q{q:02d}" for q in (1, 11)]]) == [0, 1]


class TestLabels:
    def test_overconfident_participant(self):
        # score 10, post estimate 12 → gap 0.10 → label 1, intensity 2
        p, _ = build_participant_table(sessions(make_transcript(HALF, post=(12, 60, 6, 6))), _key())
        assert math.isclose(p.loc[0, "overconfidence_gap_raw"], 0.10)
        assert p.loc[0, "bias_overconfidence"] == 1.0
        assert p.loc[0, "bias_overconfidence_intensity"] == 2.0

    def test_accurate_and_underconfident_are_zero(self):
        p, _ = build_participant_table(
            sessions(make_transcript(HALF, post=(10, 50, 5, 5)), make_transcript(HALF, post=(4, 50, 5, 5))), _key())
        assert list(p["bias_overconfidence"]) == [0.0, 0.0]
        assert list(p["bias_overconfidence_intensity"]) == [0.0, 0.0]
        assert math.isclose(p.loc[1, "overconfidence_gap_raw"], -0.30)

    def test_extreme_overestimate_is_level_4(self):
        p, _ = build_participant_table(sessions(make_transcript([1] * 20, post=(20, 99, 1, 1))), _key())
        assert p.loc[0, "actual_score"] == 0
        assert p.loc[0, "bias_overconfidence_intensity"] == 4.0

    def test_missing_post_estimate_is_unassessable_not_negative(self):
        p, _ = build_participant_table(sessions(make_transcript(HALF, drop_post_abs=True)), _key())
        assert np.isnan(p.loc[0, "bias_overconfidence"])
        assert np.isnan(p.loc[0, "bias_overconfidence_intensity"])
        assert p.loc[0, "bias_label_source"] == "unassessable"
        assert "post_estimate_missing" in p.loc[0, "bias_label_reason"]

    def test_out_of_range_estimate_is_unassessable(self):
        p, _ = build_participant_table(sessions(make_transcript(HALF, post=(25, 50, 5, 5))), _key())
        assert np.isnan(p.loc[0, "bias_overconfidence"])

    def test_unknown_answer_text_makes_score_unassessable(self):
        text = make_transcript(HALF).replace("q3 option 0", "q3 something else")
        p, _ = build_participant_table(sessions(text), _key())
        assert np.isnan(p.loc[0, "actual_score"])
        assert np.isnan(p.loc[0, "bias_overconfidence"])
        assert "Q3:answer_text_not_in_official_options" in p.loc[0, "parse_issues"]

    def test_other_biases_always_unassessable(self):
        p, _ = build_participant_table(sessions(make_transcript(HALF)), _key())
        for b in ("anchoring", "framing", "confirmation"):
            assert np.isnan(p.loc[0, f"bias_{b}"]) and np.isnan(p.loc[0, f"bias_{b}_intensity"])
            assert f"{b}:unassessable" in p.loc[0, "bias_label_reason"]

    def test_label_consistent_with_intensity(self):
        rng = np.random.default_rng(0)
        texts = [make_transcript(list(rng.integers(0, 2, 20)), post=(int(rng.integers(0, 21)), 50, 5, 5))
                 for _ in range(40)]
        p, _ = build_participant_table(sessions(*texts), _key())
        assert ((p["bias_overconfidence"] == 1) == (p["bias_overconfidence_intensity"] >= 1)).all()


class TestPercentile:
    def test_percentile_rank_bounds_and_ties(self):
        r = _percentile_rank(np.array([0, 10, 10, 20]))
        assert r[0] == 0.0 and r[-1] == 100.0
        assert r[1] == r[2] == pytest.approx(100 * (1 + 0.5) / 3)


class TestQsfKey:
    def _write_qsf(self, tmp_path, bad=False):
        elements = [{"Payload": {"DataExportTag": "Q1", "Choices": {"1": {"Display": "x"}}, "GradingData": None}}]
        for q in range(1, 21):
            choices = {str(k + 1): {"Display": f"q{q} <u>option</u>&nbsp;{k}"} for k in range(5)}
            grading = [{"ChoiceID": "1", "Grades": {"SC": "1"}}]
            if bad and q == 5:
                grading.append({"ChoiceID": "2", "Grades": {"SC": "1"}})
            elements.append({"Payload": {"DataExportTag": f"Q{q}", "Choices": choices, "GradingData": grading}})
        path = tmp_path / "k.qsf"
        path.write_text(json.dumps({"SurveyElements": elements}), encoding="utf-8")
        return path

    def test_key_loaded_and_normalized(self, tmp_path):
        key = load_answer_key_from_qsf(self._write_qsf(tmp_path))
        assert key.correct[1] == "q1 option 0"   # template block without grading ignored
        assert key.options[7] == [f"q7 option {k}" for k in range(5)]

    def test_two_correct_choices_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="exactly one correct"):
            load_answer_key_from_qsf(self._write_qsf(tmp_path, bad=True))

    def test_validate_and_link_against_osf(self, tmp_path):
        key = _key()
        osf = {f"Q{q}": ["q%d option %d" % (q, HALF[q - 1])] for q in range(1, 21)}
        osf.update({"SC0": [10], "absAssess0": [15], "relAssess0_1": [70], "diffOther0_1": [5], "diffSelf0_1": [5],
                    "absAssess1": [12], "relAssess1_1": [60], "diffOther1_1": [6], "diffSelf1_1": [6]})
        csv = tmp_path / "osf.csv"
        pd.DataFrame(osf).to_csv(csv, index=False)
        assert validate_key_against_osf(key, csv)["agreement_rate"] == 1.0
        p, _ = build_participant_table(sessions(make_transcript(HALF), make_transcript([0] * 20)), key)
        link = link_to_osf(p, csv, key)
        assert link["n_linked_exact_fingerprint"] == 1
        assert link["n_unmatched"] == 1
        assert link["n_linked_with_score_equal_SC0"] == 1


def test_normalize_text():
    assert normalize_text(" a&nbsp;<u>b</u>\n c ") == "a b c"


@pytest.mark.skipif(not (JANSEN_DIR / "Grammar_SA_MTurk_-_attchecks.qsf").exists(),
                    reason="OSF files not downloaded (python scripts/download_real_data.py)")
def test_real_official_key_reproduces_authors_scores():
    key = load_answer_key_from_qsf(JANSEN_DIR / "Grammar_SA_MTurk_-_attchecks.qsf")
    res = validate_key_against_osf(key, JANSEN_DIR / "GrammarData_deidentified.csv")
    assert res["n_rows"] == 3515
    assert res["agreement_rate"] == 1.0
