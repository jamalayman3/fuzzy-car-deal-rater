# Fuzzy Logic Used-Car Deal Rater

A **hierarchical fuzzy inference system** that rates how attractive a used-car deal is (score 0–100). It is a Type-1 **Mamdani** system made of three subsystems:

- **S1 Base resale potential** from vehicle age, mileage and number of previous owners
- **S2 Quality adjustment** from the verified condition grade and equipment breadth
- **S3 Deal attractiveness** from S1, S2 and the asking-price retention ratio (asking price ÷ original list price)

The full system uses a **96-rule base**, with MIN/MAX inference and centroid defuzzification, and every design decision, rule and test case is documented in the notebooks.

Built as a group project for a fuzzy logic module at Asia Pacific University.

## Notebooks

| Notebook | Purpose |
|---|---|
| `00_fuzzy_system_implementation.ipynb` | Problem statement, inputs and outputs, membership functions, the full 96-rule base, a complete worked inference trace, sensitivity analysis |
| `01_fuzzy_system_testing.ipynb` | Test plan declared before results, a 133-case test suite with expected outputs, and the test report |
| `02_fuzzy_system_demo.ipynb` | Interactive ipywidgets dashboard with presets, input validation, rule firing strengths and the aggregation plot |

The `build_*.py` scripts generate and execute each notebook deterministically, so the notebooks can be rebuilt from code.

## Viewing the work

The notebooks are saved with their executed outputs (membership-function plots, rule matrices, inference traces and test results), so they can be read directly on GitHub. The `src/fuzzy_system` module and pytest files they import are not part of this repository.

## Tech
Python · scikit-fuzzy · pandas · NumPy · Matplotlib · ipywidgets · Jupyter
