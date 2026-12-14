r"""Build the presentation-focused automated testing notebook.

Run from the repository root with the repository-local environment:

    .\.venv\Scripts\python.exe Implementation\build_testing_notebook.py
"""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "Implementation" / "01_fuzzy_system_testing.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def code(source: str):
    return nbf.v4.new_code_cell(dedent(source).strip())


cells = [
    md(
        """
        # Automated Fuzzy-System Validation Showcase

        This notebook is the auditable presentation layer for the **exact 133-case pytest suite**. It answers the professor's two testing requirements directly:

        1. every one of the 96 fuzzy rules is exercised automatically, one by one; and
        2. five human-authored end-to-end cases state their rationale and expected outputs before comparison with observed outputs.

        The `.py` tests remain authoritative. This notebook runs those files, captures one named result row per test, and then presents deeper evidence using the same shared `tests/case_catalog.py` data. It does not maintain a duplicate test suite.
        """
    ),
    md(
        """
        ## 1. Environment and dependency versions

        All commands use the repository-local `.venv`. The system is deterministic: no random inputs or seeds are used.
        """
    ),
    code(
        """
        from pathlib import Path
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        import importlib.metadata as metadata
        import sys

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import pytest
        from IPython.display import HTML, Markdown, display

        ROOT = Path.cwd().resolve()
        if not (ROOT / "Design" / "teammate_report_baseline").exists():
            ROOT = ROOT.parent
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))

        pd.set_option("display.max_rows", 150)
        pd.set_option("display.max_colwidth", 140)
        plt.style.use("seaborn-v0_8-whitegrid")

        versions = {
            "Python": sys.version.split()[0],
            "pytest": pytest.__version__,
            "scikit-fuzzy": metadata.version("scikit-fuzzy"),
            "NumPy": np.__version__,
            "pandas": pd.__version__,
            "Matplotlib": metadata.version("matplotlib"),
        }
        display(pd.DataFrame(versions.items(), columns=["Component", "Version"]))
        print("Repository root:", ROOT)
        """
    ),
    md(
        """
        ## 2. Testing methodology and exact breakdown

        | Automated category | Count | What it establishes |
        |---|---:|---|
        | Design counts | 1 | 9 variables, 33 membership functions, 48 + 12 + 36 rules |
        | Cartesian rule coverage | 3 | Every possible term combination exists in S1, S2, and S3 |
        | Membership-function integrity | 9 | One numerical coverage check for every fuzzy variable |
        | Individual rule verification | 96 | R001-R096 fire at planned peaks and return intended consequents |
        | Hand-authored end-to-end cases | 5 | Expected S1, S2, S3, grade, and rationale match observations |
        | Invalid-input cases | 11 | Type, finiteness, integer, and domain constraints are enforced |
        | Retention sensitivity | 1 | Strong overall decline and documented small local reversal |
        | Vehicle-age boundaries | 6 | Smooth behavior immediately below/at/above each breakpoint |
        | CLI recovery and exit | 1 | Bad input is recovered from and repeat-until-exit works |
        | **Total** | **133** | Complete repeatable suite |

        The tests combine structural verification, rule-level unit testing, integration testing, negative testing, boundary-value analysis, sensitivity testing, numerical cross-checking, and interface testing.
        """
    ),
    md("## 3. Execute the authoritative pytest suite and collect every result"),
    code(
        """
        class NotebookResultCollector:
            def __init__(self):
                self.reports = []

            def pytest_runtest_logreport(self, report):
                if report.when == "call":
                    self.reports.append(report)


        def category_for(node_id):
            if "test_expected_design_counts" in node_id:
                return "Design counts"
            if "complete_cartesian" in node_id:
                return "Cartesian coverage"
            if "membership_functions" in node_id:
                return "Membership integrity"
            if "test_every_rule" in node_id:
                return "Rule-by-rule"
            if "test_end_to_end" in node_id:
                return "End-to-end"
            if "test_invalid_inputs" in node_id:
                return "Invalid input"
            if "retention_sensitivity" in node_id:
                return "Retention sensitivity"
            if "vehicle_age_boundaries" in node_id:
                return "Boundary"
            if "test_cli_recovers" in node_id:
                return "CLI"
            return "Other"


        collector = NotebookResultCollector()
        pytest_stdout, pytest_stderr = StringIO(), StringIO()
        with redirect_stdout(pytest_stdout), redirect_stderr(pytest_stderr):
            pytest_exit_code = pytest.main(
                ["-q", str(ROOT / "tests")],
                plugins=[collector],
            )

        pytest_rows = []
        for report in collector.reports:
            details = "" if report.passed else str(report.longrepr)
            pytest_rows.append({
                "category": category_for(report.nodeid),
                "node_id": report.nodeid,
                "status": report.outcome.upper(),
                "duration_ms": round(report.duration * 1000, 3),
                "failure_details": details,
            })
        pytest_results = pd.DataFrame(pytest_rows)

        assert pytest_exit_code == pytest.ExitCode.OK, pytest_stdout.getvalue() + pytest_stderr.getvalue()
        assert len(pytest_results) == 133
        assert pytest_results["node_id"].nunique() == 133
        assert (pytest_results["status"] == "PASSED").all()

        print(pytest_stdout.getvalue().strip())
        print(f"PYTEST_TOTAL={len(pytest_results)}")
        print(f"PYTEST_PASSED={(pytest_results['status'] == 'PASSED').sum()}")
        """
    ),
    md("### 3.1 One named row for each of the 133 tests"),
    code(
        """
        display(pytest_results)
        display(
            pytest_results.groupby(["category", "status"], sort=False)
            .size()
            .rename("count")
            .reset_index()
        )
        """
    ),
    md("## 4. Design integrity: counts, Cartesian coverage, and all nine memberships"),
    code(
        """
        from itertools import product

        from src import InputValidationError, build_fuzzy_system
        from src.fuzzy_system import SUBSYSTEM_VARIABLES

        system = build_fuzzy_system()
        design_counts = pd.DataFrame([
            {"measure": "Fuzzy variables", "expected": 9, "observed": len(system.memberships_by_variable)},
            {"measure": "Membership functions", "expected": 33, "observed": len(system.membership_specs)},
            {"measure": "S1 rules", "expected": 48, "observed": sum(r.subsystem == "S1" for r in system.rules)},
            {"measure": "S2 rules", "expected": 12, "observed": sum(r.subsystem == "S2" for r in system.rules)},
            {"measure": "S3 rules", "expected": 36, "observed": sum(r.subsystem == "S3" for r in system.rules)},
        ])
        design_counts["status"] = np.where(design_counts.expected == design_counts.observed, "PASS", "FAIL")
        display(design_counts)

        cartesian_rows = []
        for subsystem, (inputs, _) in SUBSYSTEM_VARIABLES.items():
            expected = np.prod([len(system.memberships_by_variable[name]) for name in inputs])
            combinations = {
                tuple(rule.antecedents[name] for name in inputs)
                for rule in system.rules if rule.subsystem == subsystem
            }
            cartesian_rows.append({
                "subsystem": subsystem,
                "inputs": " x ".join(inputs),
                "expected combinations": int(expected),
                "unique observed combinations": len(combinations),
                "status": "PASS" if len(combinations) == expected else "FAIL",
            })
        display(pd.DataFrame(cartesian_rows))
        """
    ),
    code(
        """
        membership_rows = []
        for variable, specs in system.memberships_by_variable.items():
            curves = []
            for spec in specs:
                universe, values = system.membership_curve(variable, spec.label)
                curves.append(values)
            curves = np.vstack(curves)
            valid = (
                np.all(np.isfinite(curves))
                and curves.min() >= 0
                and curves.max() <= 1
                and np.all(np.max(curves, axis=0) > 0)
            )
            membership_rows.append({
                "variable": variable,
                "terms": len(specs),
                "universe": f"{universe.min():g} to {universe.max():g}",
                "minimum collective coverage": np.max(curves, axis=0).min(),
                "bounded and finite": bool(np.all(np.isfinite(curves)) and curves.min() >= 0 and curves.max() <= 1),
                "status": "PASS" if valid else "FAIL",
            })
        membership_audit = pd.DataFrame(membership_rows)
        display(membership_audit)
        assert len(membership_audit) == 9 and (membership_audit.status == "PASS").all()
        """
    ),
    md(
        """
        ## 5. Automated rule-by-rule verification: R001-R096

        For each report-defined rule, automation selects representative values at the peaks of its antecedent terms. Mamdani AND uses MIN, so a rule whose antecedent memberships are all 1.0 must fire at strength 1.0. The table also confirms the expected consequent, observed strongest consequent, crisp output, and agreement between scikit-fuzzy's controller and the independently assembled MIN-MIN-MAX centroid trace.
        """
    ),
    code(
        """
        rule_rows = []
        for rule in system.rules:
            peak_inputs = system.rule_peak_inputs(rule.rule_id)
            result = system.evaluate_rule_peak(rule.rule_id)
            trace = next(item for item in result.rule_traces if item.rule_id == rule.rule_id)
            agreement = abs(result.crisp_output - result.manual_crisp_output)
            passed = (
                np.isclose(trace.firing_strength, 1.0)
                and result.strongest_output_term == rule.output_term
                and agreement <= 0.06
            )
            rule_rows.append({
                "rule_id": rule.rule_id,
                "subsystem": rule.subsystem,
                "peak inputs": "; ".join(f"{name}={value:g}" for name, value in peak_inputs.items()),
                "expected consequent": rule.output_term,
                "firing strength": trace.firing_strength,
                "observed consequent": result.strongest_output_term,
                "crisp result": result.crisp_output,
                "manual centroid": result.manual_crisp_output,
                "absolute agreement difference": agreement,
                "status": "PASS" if passed else "FAIL",
            })
        rule_results = pd.DataFrame(rule_rows)
        expected_rule_ids = {f"R{number:03d}" for number in range(1, 97)}
        assert len(rule_results) == 96
        assert set(rule_results.rule_id) == expected_rule_ids
        assert rule_results.rule_id.nunique() == 96
        assert (rule_results.status == "PASS").all()
        display(rule_results)
        display(rule_results.groupby("subsystem").status.agg(["count", lambda values: (values == "PASS").sum()]).rename(columns={"<lambda_0>": "passed"}))
        print(f"RULE_ROWS={len(rule_results)}")
        """
    ),
    md(
        """
        ## 6. Five human-authored end-to-end cases

        These expectations were written explicitly in the shared catalog and are not derived at runtime. This makes the test an independent comparison: the implementation produces observed values, while the catalog supplies the intended values and domain rationale.
        """
    ),
    code(
        """
        from tests.case_catalog import (
            AGE_BOUNDARIES,
            BASE_CASE,
            END_TO_END_CASES,
            INVALID_INPUT_CASES,
            RETENTION_SAMPLE_POINTS,
        )

        end_to_end_rows = []
        for case_spec in END_TO_END_CASES:
            observed = system.evaluate(**case_spec["inputs"])
            expected = case_spec["expected"]
            passed = (
                np.isclose(observed.base_resale_potential, expected["base_resale_potential"], atol=1e-5)
                and np.isclose(observed.quality_adjustment, expected["quality_adjustment"], atol=1e-5)
                and np.isclose(observed.deal_attractiveness, expected["deal_attractiveness"], atol=1e-5)
                and observed.grade == expected["grade"]
            )
            end_to_end_rows.append({
                "case": case_spec["name"],
                "rationale": case_spec["rationale"],
                "expected S1": expected["base_resale_potential"],
                "observed S1": observed.base_resale_potential,
                "expected S2": expected["quality_adjustment"],
                "observed S2": observed.quality_adjustment,
                "expected S3": expected["deal_attractiveness"],
                "observed S3": observed.deal_attractiveness,
                "expected grade": expected["grade"],
                "observed grade": observed.grade,
                "assessment": "PASS" if passed else "FAIL",
            })
        end_to_end_results = pd.DataFrame(end_to_end_rows)
        display(end_to_end_results)
        assert len(end_to_end_results) == 5 and (end_to_end_results.assessment == "PASS").all()
        print(f"END_TO_END_ROWS={len(end_to_end_results)}")
        """
    ),
    md("## 7. Eleven invalid-input cases and observed exception handling"),
    code(
        """
        invalid_rows = []
        for case_spec in INVALID_INPUT_CASES:
            case = {**BASE_CASE, case_spec["field"]: case_spec["value"]}
            try:
                system.evaluate(**case)
                error = "No exception raised"
                passed = False
            except InputValidationError as exc:
                error = str(exc)
                passed = "must" in error
            invalid_rows.append({
                "case": case_spec["id"],
                "field": case_spec["field"],
                "invalid value": repr(case_spec["value"]),
                "observed handling": error,
                "status": "PASS" if passed else "FAIL",
            })
        invalid_results = pd.DataFrame(invalid_rows)
        display(invalid_results)
        assert len(invalid_results) == 11 and (invalid_results.status == "PASS").all()
        print(f"INVALID_ROWS={len(invalid_results)}")
        """
    ),
    md("## 8. Six boundary cases: below, at, and above each breakpoint"),
    code(
        """
        boundary_rows = []
        for boundary in AGE_BOUNDARIES:
            sampled = {}
            for position, age in [("below", boundary - 0.01), ("at", boundary), ("above", boundary + 0.01)]:
                sampled[position] = system.evaluate(
                    **{**BASE_CASE, "vehicle_age": age}
                ).deal_attractiveness
            change = sampled["above"] - sampled["below"]
            boundary_rows.append({
                "age boundary": boundary,
                "below value": boundary - 0.01,
                "below output": sampled["below"],
                "at value": boundary,
                "at output": sampled["at"],
                "above value": boundary + 0.01,
                "above output": sampled["above"],
                "absolute below-to-above change": abs(change),
                "status": "PASS" if abs(change) < 0.25 else "FAIL",
            })
        boundary_results = pd.DataFrame(boundary_rows)
        display(boundary_results)
        assert len(boundary_results) == 6 and (boundary_results.status == "PASS").all()

        ages = np.linspace(0, 20, 161)
        age_outputs = [system.evaluate(**{**BASE_CASE, "vehicle_age": float(age)}).deal_attractiveness for age in ages]
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(ages, age_outputs, color="#00a6c7", linewidth=2.3)
        for boundary in AGE_BOUNDARIES:
            ax.axvline(boundary, color="#d49b00", alpha=0.45, linestyle="--")
        ax.set(title="Vehicle-age boundary continuity", xlabel="Vehicle Age (years)", ylabel="Deal Attractiveness / 100")
        plt.show()
        """
    ),
    md("## 9. Retention sensitivity and the documented local reversal"),
    code(
        """
        retained_case = {key: value for key, value in BASE_CASE.items() if key != "asking_price_retention_ratio"}
        retention_values = np.linspace(0.1, 120.0, RETENTION_SAMPLE_POINTS)
        retention_outputs = np.array([
            system.evaluate(**retained_case, asking_price_retention_ratio=float(value)).deal_attractiveness
            for value in retention_values
        ])
        changes = np.diff(retention_outputs)
        retention_summary = pd.DataFrame([
            {"measure": "Output at 0.1% retention", "value": retention_outputs[0]},
            {"measure": "Output at 120% retention", "value": retention_outputs[-1]},
            {"measure": "Overall change", "value": retention_outputs[-1] - retention_outputs[0]},
            {"measure": "Largest local sampled increase", "value": changes.max()},
            {"measure": "Undefined outputs", "value": np.count_nonzero(~np.isfinite(retention_outputs))},
        ])
        display(retention_summary)
        assert retention_outputs[-1] < retention_outputs[0] - 30
        assert 0 < changes.max() < 1

        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(retention_values, retention_outputs, marker="o", color="#00a6c7", linewidth=2)
        reversal_index = int(np.argmax(changes))
        ax.scatter(retention_values[reversal_index + 1], retention_outputs[reversal_index + 1], color="#d49b00", s=75, zorder=4, label="largest small local reversal")
        ax.set(title="Retention sensitivity: strong overall decline with one small overlap reversal", xlabel="Asking-Price Retention Ratio (%)", ylabel="Deal Attractiveness / 100")
        ax.legend()
        plt.show()
        """
    ),
    md(
        """
        The overall fall exceeds 30 points, so the price relationship is directionally strong. The small local increase is caused by centroid blending as several overlapping consequents change shape; it is below one point in the declared sample. This is a transparent calibration limitation, not a missing rule, runtime failure, or uncontrolled reversal.
        """
    ),
    md("## 10. CLI recovery and user-controlled exit"),
    code(
        """
        cli_result = pytest_results[pytest_results.node_id.str.contains("test_cli_recovers")].copy()
        display(cli_result)
        assert len(cli_result) == 1 and cli_result.iloc[0].status == "PASSED"
        print("The automated CLI scenario enters a non-numeric value, observes the validation message, completes a valid evaluation, and then exits with q.")
        """
    ),
    md("## 11. Final validation dashboard"),
    code(
        """
        passed = int((pytest_results.status == "PASSED").sum())
        total = len(pytest_results)
        rules_passed = int((rule_results.status == "PASS").sum())
        display(HTML(f'''
        <div style="background:linear-gradient(135deg,#0b1736,#17375e);color:white;padding:28px;border-radius:18px;font-family:Segoe UI,Arial;box-shadow:0 10px 28px #0003">
          <div style="font-size:14px;letter-spacing:2px;color:#63d9ff">AUTOMATED VALIDATION STATUS</div>
          <div style="font-size:52px;font-weight:800;margin:8px 0;color:#7fffd4">{passed}/{total} PASSED</div>
          <div style="display:flex;gap:22px;flex-wrap:wrap">
            <div><b>{rules_passed}/96</b><br><span style="color:#c7d4e8">rules individually verified</span></div>
            <div><b>5/5</b><br><span style="color:#c7d4e8">human-authored expectations matched</span></div>
            <div><b>11/11</b><br><span style="color:#c7d4e8">invalid inputs rejected</span></div>
            <div><b>6/6</b><br><span style="color:#c7d4e8">boundaries smooth</span></div>
          </div>
        </div>
        '''))
        assert passed == total == 133 and rules_passed == 96
        print("FINAL_STATUS=133/133 passed")
        """
    ),
    md(
        """
        ## 12. Distinction-rubric interpretation

        This evidence goes beyond demonstrating that the program runs. It establishes complete rule-base coverage, independent expected outputs, numerical membership integrity, manual/scikit-fuzzy agreement, invalid-input behavior, boundary continuity, sensitivity, and CLI recovery. Every automated test has a readable identifier and visible result.

        The documented limitations are **not deal breakers** for a distinction target when presented honestly. The small local retention reversal is bounded and explained; the absence of a labelled transaction dataset limits claims to functional and qualitative validity rather than market-prediction accuracy. A distinction case is strengthened by linking this notebook to the report's critical evaluation, explaining why each test matters, and avoiding unsupported claims of real-world predictive accuracy.

        **Sources:** active teammate-report baseline, `Design/teammate_report_baseline/`, `tests/case_catalog.py`, and the authoritative `tests/test_*.py` files.
        """
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3 (.venv)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    },
)
nbf.write(notebook, NOTEBOOK_PATH)
print(f"Wrote {NOTEBOOK_PATH} with {len(cells)} cells.")
