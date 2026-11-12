"""
biasformer.psych101_overconfidence
==================================
REAL-DATA overconfidence operationalization for Psych-101
``jansen2021dunningkruger/exp1.csv`` (Jansen, Rafferty & Griffiths, 2021,
Nature Human Behaviour 5, 756-763; grammar condition).

What the transcript contains (verified by inspection)
-----------------------------------------------------
Per participant, in order:

1. PRE-test self-assessments (``You say <<..>>``):
   number of the 20 questions they expect to answer correctly (0-20),
   expected percentile relative to other participants (0-100), difficulty
   for the average participant (0-10), difficulty for themselves (0-10).
2. Twenty multiple-choice grammar questions ``Q1..Q20``; five options per
   question whose key letters are shuffled per participant; the chosen
   letter is in ``You press <<X>>``.  NO correctness feedback is shown.
3. POST-test self-assessments: the same four questions, retrospective.

What the transcript does NOT contain
------------------------------------
Whether an answer is correct.  Correctness therefore comes from the
OFFICIAL answer key in the authors' Qualtrics survey file
(``Grammar_SA_MTurk_-_attchecks.qsf``, OSF https://osf.io/er9ms, field
``GradingData``).  The key is validated by re-scoring the authors' own
de-identified responses (``GrammarData_deidentified.csv``) and requiring
exact agreement with the Qualtrics score ``SC0`` for every participant.
Nothing is inferred from participants' answers (no majority-vote keys).

Operationalization (Moore & Healy, 2008: "overestimation")
-----------------------------------------------------------
    gap = (post-test estimated number correct − actual number correct) / 20

* label ``bias_overconfidence`` = 1 if gap > 0, 0 if gap ≤ 0
  (identical to the module-wide rule ``gap > overconfidence_threshold=0``).
* intensity = ``overconfidence_gap_to_intensity(gap)`` (a-priori thresholds
  0 / 0.10 / 0.20 / 0.35, i.e. 1, 2-3, 4-6, ≥7 items over-estimated).
* Secondary, NOT used as a training target: overplacement
  (estimated percentile − actual percentile within the cohort) and the
  pre-test overestimation gap.  Stored for analysis only.

Unit of analysis: the PARTICIPANT (one self-assessment per participant).
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from biasformer.bias_intensity import overconfidence_gap_to_intensity

EXPERIMENT = "jansen2021dunningkruger/exp1.csv"
N_QUESTIONS = 20

# Questions as worded in the Psych-101 transcript → canonical field name.
_ASSESSMENT_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("abs_pre", re.compile(r"how many of the 20 questions do you think you will answer correctly", re.I)),
    ("rel_pre", re.compile(r"how well do you think you will do\?", re.I)),
    ("diff_other_pre", re.compile(r"how difficult is recognizing correct grammar for the average participant", re.I)),
    ("diff_self_pre", re.compile(r"how difficult is recognizing correct grammar for you", re.I)),
    ("abs_post", re.compile(r"how many of the 20 grammar questions you just completed do you think you answered correctly", re.I)),
    ("rel_post", re.compile(r"how well do you think you performed\?", re.I)),
    ("diff_other_post", re.compile(r"how difficult was recognizing correct grammar for the average participant", re.I)),
    ("diff_self_post", re.compile(r"how difficult was recognizing correct grammar for you", re.I)),
]
ASSESSMENT_FIELDS = [name for name, _ in _ASSESSMENT_PATTERNS]

# Self-report fields are NEVER model inputs (they are, or closely proxy,
# one half of the label).
SELF_REPORT_FIELDS = ASSESSMENT_FIELDS

_SAY = re.compile(r"You say <<([^>]*)>>")
_QBLOCK = re.compile(
    r"^Q(\d+)\.\s*(.*?)\nThe choices are:\n(.*?)\nYou press <<([^>]*)>>",
    re.S | re.M,
)
_CHOICE_LINE = re.compile(r"^([A-Z]):\s?(.*)$")


def normalize_text(s: str) -> str:
    """HTML-unescape, drop tags, NBSP→space, collapse whitespace."""
    s = html.unescape(str(s))
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Official answer key
# ---------------------------------------------------------------------------


@dataclass
class AnswerKey:
    """question number → canonical options (QSF choice order) and correct text."""
    options: dict[int, list[str]]
    correct: dict[int, str]
    source: str

    def is_correct(self, q: int, chosen_text: str) -> bool | None:
        if q not in self.correct:
            return None
        return normalize_text(chosen_text) == self.correct[q]

    def option_index(self, q: int, chosen_text: str) -> int | None:
        t = normalize_text(chosen_text)
        try:
            return self.options[q].index(t)
        except (KeyError, ValueError):
            return None


def load_answer_key_from_qsf(qsf_path: Path) -> AnswerKey:
    """Read Q1..Q20 choices and their ``GradingData`` from a Qualtrics .qsf.

    Questions without grading data (e.g. unused template blocks) are
    ignored.  Raises if a question has != 1 graded-correct choice."""
    survey = json.loads(Path(qsf_path).read_text(encoding="utf-8"))
    options: dict[int, list[str]] = {}
    correct: dict[int, str] = {}
    for el in survey["SurveyElements"]:
        p = el.get("Payload")
        if not isinstance(p, dict):
            continue
        tag = p.get("DataExportTag", "")
        m = re.fullmatch(r"Q(\d+)", str(tag))
        grading = p.get("GradingData")
        if not m or not grading:
            continue
        q = int(m.group(1))
        choices = p["Choices"]
        order = sorted(choices, key=lambda k: int(k))
        opts = [normalize_text(choices[k]["Display"]) for k in order]
        graded = [g for g in grading if str(next(iter(g["Grades"].values()))) == "1"]
        if len(graded) != 1:
            raise ValueError(f"Q{q}: expected exactly one correct choice, got {len(graded)}")
        options[q] = opts
        correct[q] = normalize_text(choices[str(graded[0]["ChoiceID"])]["Display"])
    missing = sorted(set(range(1, N_QUESTIONS + 1)) - set(correct))
    if missing:
        raise ValueError(f"answer key missing questions {missing}")
    return AnswerKey(options=options, correct=correct, source=str(qsf_path))


def validate_key_against_osf(key: AnswerKey, osf_csv: Path) -> dict[str, Any]:
    """Re-score the authors' de-identified responses with ``key`` and compare
    with their Qualtrics score ``SC0``.  Returns agreement statistics."""
    df = pd.read_csv(osf_csv, encoding="utf-8", low_memory=False)
    qcols = [f"Q{i}" for i in range(1, N_QUESTIONS + 1)]
    rescored = np.zeros(len(df), dtype=int)
    for i in range(1, N_QUESTIONS + 1):
        rescored += df[f"Q{i}"].map(lambda v: 0 if pd.isna(v) else int(normalize_text(v) == key.correct[i])).to_numpy()
    sc0 = pd.to_numeric(df["SC0"], errors="coerce").to_numpy()
    agree = rescored == sc0
    return {
        "n_rows": int(len(df)),
        "n_exact_agreement": int(agree.sum()),
        "agreement_rate": float(agree.mean()) if len(df) else float("nan"),
        "columns_used": qcols + ["SC0"],
    }


# ---------------------------------------------------------------------------
# Transcript parsing
# ---------------------------------------------------------------------------


def _to_number(raw: str) -> float | None:
    raw = raw.strip().rstrip("%").strip()
    try:
        v = float(raw)
    except ValueError:
        return None
    return v if np.isfinite(v) else None


def parse_transcript(text: str) -> dict[str, Any]:
    """Parse one Jansen transcript into self-assessments and 20 answers.

    Returns dict with the 8 assessment fields (float or None), ``answers``:
    {q: chosen option text or None}, and ``parse_issues``: list[str].
    """
    issues: list[str] = []
    out: dict[str, Any] = {f: None for f in ASSESSMENT_FIELDS}

    # Self-assessments: identify each "You say" by the question preceding it.
    prev_end = 0
    for m in _SAY.finditer(text):
        context = text[prev_end : m.start()]
        prev_end = m.end()
        # only the LAST question line before the response matters
        tail = context.strip().split("\n")
        tail = "\n".join(tail[-3:])
        names = [name for name, pat in _ASSESSMENT_PATTERNS if pat.search(tail)]
        if len(names) != 1:
            issues.append(f"unrecognized_self_assessment_prompt:{tail[:60]!r}")
            continue
        val = _to_number(m.group(1))
        if val is None:
            issues.append(f"non_numeric_self_assessment:{names[0]}")
        if out[names[0]] is not None:
            issues.append(f"duplicate_self_assessment:{names[0]}")
        out[names[0]] = val
    for f in ASSESSMENT_FIELDS:
        if out[f] is None and not any(i.endswith(f) for i in issues):
            issues.append(f"missing_self_assessment:{f}")

    answers: dict[int, str | None] = {q: None for q in range(1, N_QUESTIONS + 1)}
    for m in _QBLOCK.finditer(text):
        q = int(m.group(1))
        letter = m.group(4).strip()
        choices = {}
        for line in m.group(3).split("\n"):
            cm = _CHOICE_LINE.match(line.strip())
            if cm:
                choices[cm.group(1)] = cm.group(2)
        if letter not in choices:
            issues.append(f"Q{q}:chosen_key_not_among_options:{letter}")
            continue
        answers[q] = choices[letter]
    for q, a in answers.items():
        if a is None and not any(i.startswith(f"Q{q}:") for i in issues):
            issues.append(f"Q{q}:missing_answer")
    out["answers"] = answers
    out["parse_issues"] = issues
    return out


# ---------------------------------------------------------------------------
# Labeling
# ---------------------------------------------------------------------------


def _percentile_rank(scores: np.ndarray) -> np.ndarray:
    """% of OTHER participants with a strictly lower score + half the ties
    (the quantity the 'better than X% of participants' question asks for)."""
    s = np.asarray(scores, dtype=float)
    n = len(s)
    if n < 2:
        return np.full(n, np.nan)
    order = np.sort(s)
    lower = np.searchsorted(order, s, side="left")
    ties = np.searchsorted(order, s, side="right") - lower - 1  # exclude self
    return 100.0 * (lower + 0.5 * ties) / (n - 1)


def build_participant_table(
    sessions: pd.DataFrame,
    key: AnswerKey,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all Jansen sessions → (participant_df, trial_df).

    ``sessions`` must have columns ``experiment, participant, text``.
    participant_df: one row per participant with features, measurements,
    bias labels, intensity, provenance.  trial_df: one row per question.
    """
    p_rows: list[dict[str, Any]] = []
    t_rows: list[dict[str, Any]] = []
    for row in sessions.itertuples(index=False):
        parsed = parse_transcript(row.text)
        issues = list(parsed["parse_issues"])
        n_answered, n_correct = 0, 0
        option_idx: list[float] = []
        for q in range(1, N_QUESTIONS + 1):
            a = parsed["answers"][q]
            idx = key.option_index(q, a) if a is not None else None
            # Only answers that match an official option can be scored; an
            # unrecognised text is NOT counted as wrong (that would bias the
            # score downward) - it makes the score unassessable instead.
            corr = key.is_correct(q, a) if (a is not None and idx is not None) else None
            if a is not None and idx is None:
                issues.append(f"Q{q}:answer_text_not_in_official_options")
            if corr is not None:
                n_answered += 1
                n_correct += int(corr)
            option_idx.append(np.nan if idx is None else float(idx))
            t_rows.append({
                "experiment": row.experiment,
                "participant": str(row.participant),
                "trial_index": q - 1,
                "question": q,
                "chosen_text": a,
                "chosen_option_index": idx,
                "is_correct": corr,
            })
        rec: dict[str, Any] = {
            "experiment": row.experiment,
            "participant": str(row.participant),
            **{f: parsed[f] for f in ASSESSMENT_FIELDS},
            "n_answered": n_answered,
            "actual_score": n_correct if n_answered == N_QUESTIONS else np.nan,
            "parse_issues": ";".join(issues),
        }
        for q in range(1, N_QUESTIONS + 1):
            rec[f"answer_q{q:02d}"] = option_idx[q - 1]
        p_rows.append(rec)

    pdf = pd.DataFrame(p_rows)
    tdf = pd.DataFrame(t_rows)
    return label_overconfidence_participants(pdf), tdf


def label_overconfidence_participants(pdf: pd.DataFrame) -> pd.DataFrame:
    """Add overconfidence measurements, binary label, intensity and
    provenance; other three biases are recorded as unassessable."""
    out = pdf.copy()
    score = pd.to_numeric(out["actual_score"], errors="coerce")
    est_post = pd.to_numeric(out["abs_post"], errors="coerce")
    est_pre = pd.to_numeric(out["abs_pre"], errors="coerce")
    rel_post = pd.to_numeric(out["rel_post"], errors="coerce")

    valid_score = score.between(0, N_QUESTIONS)
    valid_post = est_post.between(0, N_QUESTIONS) & (est_post == est_post.round())
    valid_pre = est_pre.between(0, N_QUESTIONS) & (est_pre == est_pre.round())
    valid_rel = rel_post.between(0, 100)

    out["overconfidence_gap_raw"] = np.where(valid_score & valid_post, (est_post - score) / N_QUESTIONS, np.nan)
    out["overestimation_pre_raw"] = np.where(valid_score & valid_pre, (est_pre - score) / N_QUESTIONS, np.nan)
    actual_pct = pd.Series(np.nan, index=out.index)
    actual_pct[valid_score] = _percentile_rank(score[valid_score].to_numpy())
    out["actual_percentile"] = actual_pct
    out["overplacement_post_raw"] = np.where(valid_score & valid_rel, (rel_post - actual_pct) / 100.0, np.nan)

    gap = out["overconfidence_gap_raw"]
    out["bias_overconfidence"] = np.where(gap.notna(), (gap > 0).astype(float), np.nan)
    out["bias_overconfidence_intensity"] = gap.map(lambda g: overconfidence_gap_to_intensity(None if pd.isna(g) else g))

    reasons = []
    for s_ok, p_ok, g in zip(valid_score, valid_post, gap):
        if not s_ok:
            reasons.append("overconfidence:unassessable:incomplete_or_unparseable_answers")
        elif not p_ok:
            reasons.append("overconfidence:unassessable:post_estimate_missing_or_out_of_range_0_20")
        else:
            reasons.append(f"overconfidence:overestimation_gap={g:.4f}(post_estimate-score)/20")
    unassess = {
        "anchoring": "anchoring:unassessable:no_anchor_manipulation_or_anchor_free_control_in_jansen2021",
        "framing": "framing:unassessable:no_gain_loss_frame_manipulation_in_jansen2021",
        "confirmation": "confirmation:unassessable:no_prior_belief_plus_supporting_contradicting_evidence_in_jansen2021",
    }
    for b in ("anchoring", "framing", "confirmation"):
        out[f"bias_{b}"] = np.nan
        out[f"bias_{b}_intensity"] = np.nan
    out["bias_label_valid"] = out["bias_overconfidence"].notna()
    out["bias_label_source"] = np.where(out["bias_label_valid"], "operationalized", "unassessable")
    out["bias_label_reason"] = [
        " | ".join([unassess["anchoring"], unassess["framing"], unassess["confirmation"], r]) for r in reasons
    ]
    out["bias_assessment_status"] = np.where(
        out["bias_label_valid"],
        "overconfidence=operationalized(official answer key, Moore&Healy overestimation); other biases unassessable",
        "all biases unassessable",
    )
    out["label_provenance"] = (
        "actual_score: transcript answers scored with official Qualtrics key "
        "(OSF er9ms, Grammar_SA_MTurk_-_attchecks.qsf GradingData); "
        "estimate: transcript post-test 'You say <<n>>' (0-20)"
    )
    return out


def link_to_osf(pdf: pd.DataFrame, osf_csv: Path, key: AnswerKey) -> dict[str, Any]:
    """Cross-check Psych-101 participants against OSF rows.

    A Psych-101 participant is LINKED to an OSF row when all 8 self-assessment
    responses and all 20 answer texts match exactly.  For linked pairs we
    report whether our transcript-derived score equals the official SC0.
    Rows are matched by content fingerprint, never by position alone.
    """
    osf = pd.read_csv(osf_csv, encoding="utf-8", low_memory=False)
    col_map = {
        "abs_pre": "absAssess0", "rel_pre": "relAssess0_1",
        "diff_other_pre": "diffOther0_1", "diff_self_pre": "diffSelf0_1",
        "abs_post": "absAssess1", "rel_post": "relAssess1_1",
        "diff_other_post": "diffOther1_1", "diff_self_post": "diffSelf1_1",
    }

    def _num(v):
        v = pd.to_numeric(v, errors="coerce")
        return None if pd.isna(v) else float(v)

    def _osf_fp(r):
        nums = tuple(_num(r[c]) for c in col_map.values())
        ans = tuple(key.option_index(q, r[f"Q{q}"]) if isinstance(r[f"Q{q}"], str) else None
                    for q in range(1, N_QUESTIONS + 1))
        return nums + ans

    index: dict[tuple, list[int]] = {}
    for i, r in osf.iterrows():
        index.setdefault(_osf_fp(r), []).append(i)

    linked = ambiguous = unmatched = score_agree = 0
    for r in pdf.itertuples(index=False):
        nums = tuple(None if pd.isna(getattr(r, f)) else float(getattr(r, f)) for f in col_map)
        ans = tuple(None if pd.isna(getattr(r, f"answer_q{q:02d}")) else int(getattr(r, f"answer_q{q:02d}"))
                    for q in range(1, N_QUESTIONS + 1))
        hits = index.get(nums + ans, [])
        if not hits:
            unmatched += 1
            continue
        sc0 = {float(osf.loc[h, "SC0"]) for h in hits}
        if len(hits) > 1:
            ambiguous += 1
        linked += 1
        if len(sc0) == 1 and not pd.isna(r.actual_score) and float(r.actual_score) in sc0:
            score_agree += 1
    return {
        "n_psych101_participants": int(len(pdf)),
        "n_osf_rows": int(len(osf)),
        "n_linked_exact_fingerprint": linked,
        "n_linked_but_fingerprint_not_unique": ambiguous,
        "n_unmatched": unmatched,
        "n_linked_with_score_equal_SC0": score_agree,
    }
