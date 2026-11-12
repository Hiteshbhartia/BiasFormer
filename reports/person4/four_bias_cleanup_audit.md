# Four-bias cleanup audit

The active registry is exactly anchoring, framing, confirmation, overconfidence.
Dedicated out-of-scope code and generated outputs were removed only after their
imports were cleared from retained code and tests. Mixed modules retain shared
four-bias utilities. Dataset builders, training and inference use the same
four-column target order and five-level intensity scale.

Raw data, original experiment metadata, run_pipeline.py, requirements.txt,
.gitignore, shared losses and other contributors' work are preserved. Valid
original-four predictive results are preserved; mixed historical reports were
scope-filtered without changing their retained numerical metrics. Full originals
remain in Git history; nothing was archived outside the project.

Current evidence: no anchoring/framing participant labels; 462 confirmation
labels; 3,192 overconfidence labels. Source splits, reasons, input leakage
restrictions, anchoring bootstrap/reliability and separate confirmation kappa
are retained. Full test results and search results accompany the review.

Final Windows suite: **233 passed, 0 skipped, 10 warnings in 30.02s (exit 0)**. Python 3.12.10, torch 2.15.0+cpu; requirements installed. Exact command and complete output are in `four_bias_test_results.txt`. Original labels and participant splits match source tables exactly.
