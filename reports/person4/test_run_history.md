# Person 4 test provenance

| Historical run | Environment | Exact original command | Result |
|---|---|---|---|
| Original recorded Windows run | Windows 11 build 26300, Python 3.14.2, torch 2.14.1+cpu | python -m pytest tests/ -v | 216 passed, 7 warnings in 12.98s |
| Registry correction | Windows, Python 3.12, no torch | C:/Users/ASUS/AppData/Local/Programs/Python/Python312/python.exe -m pytest -q -rs -p no:cacheprovider --basetemp output/pytest_registry_evidence | 187 passed, 3 skipped, 10 warnings in 25.44s |
| Later requirements-installed run | Windows 11 build 26300, Python 3.12.10, torch 2.15.0+cpu | output/person4_validation_env/Scripts/python.exe -m pytest tests/ -v -rs -p no:cacheprovider --basetemp output/pytest_person4_final_science | 249 passed, 10 warnings in 37.68s |

Historical logs retain original-four entries and full-run historical totals with
an explicit scope-filtering notice. Complete originals remain in Git history.
The current scope is exactly four biases; collection counts change with scope.
The current complete-suite environment, exact command and actual result are
recorded in four_bias_test_results.txt. Raw sources and predictive numerical
results are not altered to make historical runs appear current.

Current complete four-bias run: **233 collected and passed, 0 skipped, 10 warnings, 30.02s**, exit code 0. Interpreter: `output/person4_validation_env/Scripts/python.exe`. Command: `python -m pytest tests/ -v -rs -p no:cacheprovider --basetemp output/pytest_four_bias_final`. Environment: Windows 11 build 26300, Python 3.12.10, torch 2.15.0+cpu, numpy 2.5.1, pandas 3.0.3, scipy 1.18.0, scikit-learn 1.9.0, pyarrow 24.0.0, pytest 9.1.1.
