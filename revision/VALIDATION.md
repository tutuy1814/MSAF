# Release Validation

Validation date: 2026-12-04. Scope: the standalone `revision/` supplement.

## Environment

- Windows, Python 3.12.7
- PyTorch 2.15.0+cpu
- NumPy 1.26.4
- Matplotlib 3.9.2
- CPU tests, no dataset or pretrained checkpoint downloads

The lower bounds in requirements.txt are dependency declarations, not a tested
version matrix. CUDA execution and older dependency combinations were not tested.

## Checks Performed

From the repository root:

```bash
python -m unittest discover -s revision/tests -v
python revision/scripts/verify_pipeline.py --device cpu
python revision/scripts/generate_figs.py --output-dir revision/outputs/figures
```

- All 19 unit tests passed, including detached/non-detached gate gradient paths,
  semantic-state selection, patch-count clipping, spectrum/statistic behavior,
  model/loss backward propagation, and calibration formula/metric checks.
- The synthetic smoke check passed with the default 300 calibration steps.
  It checks a fixed query set disjoint from nested class-balanced support sets.
- The plotting script completed and produced seven distinct PNG files.
  The final gate-weight and AUC/ECE plots were visually spot-checked.
- AST comparison with the supplied source, after stripping docstrings, found
  unchanged executable code in `model.py`, `losses.py`, `fsc.py`, and `__init__.py`.
- All 52 top-level literal plot-data assignments were unchanged from the
  supplied plotting script, including its repeated layout-refinement blocks.

## Not Validated

No full training, benchmark accuracy, multi-seed experiment, latency benchmark,
confidence interval, or significance test was rerun. The original `method/`
pipeline was not validated by these checks. Passing software tests does not
resolve the supplied quality-normalization inconsistency or verify plot data.
See `IMPLEMENTATION_NOTES.md` for those limitations.
