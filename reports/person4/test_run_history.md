# Person 4 test-run provenance

These runs use different code snapshots and environments. A missing-PyTorch run does not replace a run that exercised the PyTorch modules. Both historical logs are preserved unchanged.

| Run | Environment | Exact test invocation | Result | Log |
|---|---|---|---|---|
| Historical expanded-bias run, 12 November 2026, 14:10 IST | Windows 11 (10.0.26300), Python 3.14.2; torch 2.14.1+cpu; pandas 2.3.3; numpy 2.4.0; scipy 1.17.1; scikit-learn 1.8.0; pyarrow 22.0.0; pytest 9.1.1 | `python -m pytest tests/ -v` after `python -m pip install -r requirements.txt` | 216 passed, 7 warnings, 12.98 s | [test_results.txt](test_results.txt) |
| Historical registry-correction run, 12 November 2026 | Windows, Python 3.12; PyTorch unavailable. Other package versions and the precise Windows build were not captured in this log. | `& 'C:/Users/ASUS/AppData/Local/Programs/Python/Python312/python.exe' -m pytest -q -rs -p no:cacheprovider --basetemp output/pytest_registry_evidence` | 187 passed, 3 skipped, 10 warnings, 25.44 s | [registry_test_results.txt](registry_test_results.txt) |

The three skips in the second run are entire modules: `test_bias_heads_losses.py`, `test_expanded_biases.py`, and `test_training.py`. The 216 and 187 counts therefore cannot be compared as equivalent full-coverage runs. Later added tests also change collection counts.

## Latest requirements-installed Windows run: 249 passed, no skips

A workspace-local environment was created with:

```powershell
& 'C:/Users/ASUS/AppData/Local/Programs/Python/Python312/python.exe' -m venv --system-site-packages output/person4_validation_env
& './output/person4_validation_env/Scripts/python.exe' -m pip install 'torch>=2.0' --index-url https://download.pytorch.org/whl/cpu --timeout 30 --retries 1 --log output/person4_torch_cpu_install.log
& './output/person4_validation_env/Scripts/python.exe' -m pip install -r requirements.txt --no-index --log output/person4_requirements_verified.log
```

The environment reuses installed system packages and installs the missing CPU-only PyTorch requirement locally. The final offline requirements check succeeded, and importing torch reports `2.15.0+cpu` with CUDA unavailable. The new run's complete environment, exact interpreter/test command, collection, warnings and actual result are recorded in [latest_test_results.txt](latest_test_results.txt). Neither historical log is overwritten.

Actual result: **249 collected, 249 passed, 0 skipped, 10 warnings in 37.68 seconds; exit code 0**. The warnings are sparse-pair metric notices and three pandas ArrowStringArray shuffle warnings in existing split-integrity tests. All PyTorch-dependent modules ran. No predictive real-data training run was performed.

Environment: Windows 11 build 10.0.26300, Python 3.12.10, torch 2.15.0+cpu, numpy 2.5.1, pandas 3.0.3, scipy 1.18.0, scikit-learn 1.9.0, pyarrow 24.0.0, pytest 9.1.1.

Exact test command (executed directly as a subprocess):

```text
C:\Users\ASUS\Desktop\Biasformer\output\person4_validation_env\Scripts\python.exe -m pytest tests/ -v -rs -p no:cacheprovider --basetemp output/pytest_person4_final_science
```
