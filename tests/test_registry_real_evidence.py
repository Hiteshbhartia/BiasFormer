"""Registry contracts for the real anchoring/confirmation implementations."""

import math
import json
from pathlib import Path
from dataclasses import replace

import pytest

from biasformer import bias_intensity as bi
from biasformer import psych101_anchoring as anch
from biasformer import psych101_confirmation as conf
from biasformer.bias_registry import (
    POPULATION_ONLY_BIASES, REAL_LABEL_BIASES, REGISTRY, VALID_STATUSES,
    feasibility_rows, intensity_documentation,
)


def test_registry_evidence_levels_and_training():
    assert tuple(REGISTRY) == ("anchoring", "framing", "confirmation", "overconfidence")
    a, c, f = (REGISTRY[b] for b in ("anchoring", "confirmation", "framing"))
    assert (a.status, a.real_data_level) == ("population", "population_only")
    assert a.experiments == anch.EXPERIMENTS
    assert a.module == anch.__name__
    assert "bootstrap" in a.measurement
    assert "0.5" in a.label_rule
    assert "anchoring" in POPULATION_ONLY_BIASES
    assert (c.status, c.real_data_level) == ("real", "individual")
    assert c.experiments == conf.EXPERIMENTS
    assert c.module == conf.__name__
    assert "confirmation" in REAL_LABEL_BIASES
    assert "NaN" in c.label_rule and "40" in c.label_rule
    assert (f.status, f.real_data_level) == ("unsupported", "unsupported") and f.experiments == ()
    assert f.module == "" and f.synthetic_module == "biasformer.bias_labels.label_framing"
    assert all(s.training_status == "not_trained" for s in (a, c, f))


def test_status_validation_includes_unsupported():
    assert all(s.status in VALID_STATUSES for s in REGISTRY.values())
    assert replace(REGISTRY["framing"], status="unsupported").status == "unsupported"
    with pytest.raises(ValueError, match="Unknown bias status"):
        replace(REGISTRY["framing"], status="unrecognized")


def test_exploratory_anchoring_and_separate_framing_demo():
    a = REGISTRY["anchoring"]
    assert "Exploratory population-level association" in a.construct
    assert "inconclusive" in a.measurement and "0.156" in a.measurement
    row = next(r for r in feasibility_rows() if r["bias"] == "anchoring")
    assert "exploratory" in row["decision"] and "inconclusive" in row["confidence"]
    assert "not statistically established" in row["reason"]
    frame_doc = [r for r in intensity_documentation() if r["bias"] == "framing"]
    assert all(r["status"] == "unsupported" and r["intensity_source"] == "synthetic" for r in frame_doc)


@pytest.mark.parametrize("value,level", [(-1, 0), (0, 0), (1e-9, 1),
                                         (0.05, 1), (0.10, 2), (0.30, 3), (0.60, 4), (1, 4)])
def test_real_confirmation_mapping(value, level):
    converter, thresholds = bi.REAL_BIAS_INTENSITY_MAP["confirmation"]
    assert thresholds == REGISTRY["confirmation"].thresholds == bi.CONFIRMATION_LEARNING_THRESHOLDS
    assert converter(value) == conf.confirmation_asymmetry_to_intensity(value) == level


def test_confirmation_documentation_and_synthetic_separation():
    rows = [r for r in intensity_documentation() if r["bias"] == "confirmation"]
    assert len(rows) == 5
    assert all(r["intensity_source"] == "real" for r in rows)
    assert "0.1" in rows[2]["condition"] and "0.3" in rows[2]["condition"]
    assert "alpha_CON" in rows[4]["behavioural_meaning"]
    assert bi.BIAS_INTENSITY_MAP["confirmation"][1] == bi.CONFIRMATION_THRESHOLDS
    assert bi.CONFIRMATION_THRESHOLDS != bi.REAL_BIAS_INTENSITY_MAP["confirmation"][1]
    assert bi.confirmation_asymmetry_to_intensity(0.10) == 1
    real_doc = bi.get_threshold_documentation(source="real")
    assert set(real_doc["intensity_source"]) == {"real"}
    assert "0.1" in real_doc.iloc[2]["condition"]
    for missing in (None, float("nan"), float("inf")):
        assert math.isnan(conf.confirmation_asymmetry_to_intensity(missing))


def test_feasibility_uses_actual_designs():
    rows = {r["bias"]: r for r in feasibility_rows()}
    for name, spec in (("anchoring", REGISTRY["anchoring"]),
                       ("confirmation bias", REGISTRY["confirmation"])):
        assert rows[name]["suitable_experiments"] != "none"
        assert all(e in rows[name]["suitable_experiments"] for e in spec.experiments)
        assert "not trained" in rows[name]["reason"]


def test_committed_analysis_supports_registry_release_levels():
    report = json.loads((Path(__file__).resolve().parents[1] /
                         "reports/person4/three_bias_analysis.json").read_text(encoding="utf-8"))
    c, a = report["confirmation"], report["anchoring"]
    assert tuple(c["experiments"]) == REGISTRY["confirmation"].experiments
    assert tuple(a["experiments"]) == REGISTRY["anchoring"].experiments
    assert c["n_assessable"] > 0
    assert sum(g["assessable"] for g in c["by_experiment"].values()) == c["n_assessable"]
    assert all(g["assessable"] > 0 for g in c["by_experiment"].values())
    obs = report["observation_table"]["by_bias"]
    assert obs["confirmation"]["assessable"] == c["n_assessable"]
    assert obs["anchoring"]["assessable"] == obs["framing"]["assessable"] == 0
    assert not a["participant_reliability"]["individual_labels_released"]
    assert a["participant_reliability"]["spearman_brown"] < anch.MIN_RELIABILITY
