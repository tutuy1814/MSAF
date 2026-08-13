"""Top-level package for the MSAF-FSC implementation.

The package groups the paper's reusable components: datasets, model branches,
adaptive fusion, calibration, training/evaluation engines, metrics, and utility
helpers. Executable scripts such as train.py and eval.py import from this
package so the experimental code can stay close to the method described in the
paper while sharing one consistent API.
"""
