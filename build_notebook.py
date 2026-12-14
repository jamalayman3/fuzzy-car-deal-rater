r"""Build the report-aligned fuzzy-system showcase notebook.

Run from the repository root with the repository-local Python environment:

    .\.venv\Scripts\python.exe Implementation\build_notebook.py

The generated notebook is then executed and saved in place with nbconvert.
"""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "Implementation" / "00_fuzzy_system_implementation.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


cells = [
    md(
        r"""
# Hierarchical Used-Car Deal Attractiveness Fuzzy System

This notebook implements the approved Part 2 design as a **three-stage Type-1 Mamdani decision-support system**. Six verified vehicle and price measurements are converted into a 0-100 Deal Attractiveness score and a plain-language screening grade. The notebook exposes the complete path from crisp inputs through fuzzification, all 96 rules, implication, aggregation, centroid defuzzification, validation, and the repeat-until-exit interface.

**Design authority:** `Final Assignment/Fuzzy_Report_Latest_Teammate.docx` plus the matching machine-readable files in `Design/teammate_report_baseline/`. Archived implementations and results are not used as current evidence.
"""
    ),
    md(
        r"""
## 1. Problem statement, objectives, scope, and assumptions

Used-car screening is gradual rather than threshold-only: age, mileage, ownership history, verified condition, equipment breadth, and asking-price context can each be partly favourable and partly unfavourable. The system supports a buyer or evaluator by producing an explainable screening recommendation; it does **not** predict a market price, certify mechanical safety, replace an inspection, or make an autonomous purchase decision.

Objectives:

1. reproduce every report-approved membership function and rule with scikit-fuzzy;
2. show every numerical universe, term, overlap, and inference operator;
3. trace one realistic overlap case from input memberships to its crisp result;
4. test all rules, normal/extreme/boundary cases, and invalid input handling;
5. inspect sensitivity and the wider control surface; and
6. provide the assignment-required program that repeats until the user exits.

Assumptions: measurements have already been verified and use the stated units; Previous Owners is an integer capped at five; values outside the operational ranges are rejected; no randomness is used. The fuzzy universe for retention includes 0 so the left-shoulder function is defined correctly, but the report's operational input rule is enforced as `0 < retention <= 120`.
"""
    ),
    md(
        r"""
## 2. Input and output specification

| Role | Variable | Implementation name | Unit | Operational range | Meaning |
|---|---|---|---|---|---|
| Input | Vehicle Age | `vehicle_age` | completed years | 0-20 | Time since first registration |
| Input | Mileage | `mileage` | km | 0-300,000 | Total distance driven |
| Input | Previous Owners | `previous_owners` | count | integer 0-5 | Completed ownership transfers; five represents five or more |
| Input | Verified Overall Condition | `verified_overall_condition` | grade | 0-5 | NAAA-compatible verified condition assessment |
| Input | Verified Equipment Breadth Index | `verified_equipment_breadth_index` | % | 0-100 | Share of specified equipment categories verified present and operational |
| Input | Asking-Price Retention Ratio | `asking_price_retention_ratio` | % | >0-120 | Asking price divided by verified original base list price |
| Intermediate | Base Resale Potential | `base_resale_potential` | score | 0-100 | Depreciation/ownership profile produced by S1 |
| Intermediate | Quality Adjustment | `quality_adjustment` | score | 0-100 | Verified condition/equipment profile produced by S2 |
| Output | Deal Attractiveness | `deal_attractiveness` | score | 0-100 | Final screening recommendation produced by S3 |
"""
    ),
    md(
        r"""
## 3. Inference configuration and architecture

| Choice | Configuration |
|---|---|
| Model | Type-1 Mamdani, three hierarchical subsystems |
| AND | MIN |
| Implication | MIN clipping |
| Aggregation | MAX |
| Defuzzification | Centroid |
| Rule weights | All 1.0 |
| Intermediate hand-off | Crisp centroid from S1/S2, then re-fuzzified in S3 |
| Invalid external input | Reject with a descriptive error; CLI re-prompts |
| Empty aggregate | Raise `EmptyInferenceError`; never invent a default score |

```text
Age + Mileage + Previous Owners
              |  S1: 48 rules
              v
      Base Resale Potential ----+
                                |
Condition + Equipment           |  S3: 36 rules + Retention Ratio
              |  S2: 12 rules   +-------------------------------> Deal Attractiveness
              v                 |
        Quality Adjustment -----+
```

The decomposition replaces a flat 2,304-combination rule base with 96 locally complete rules. Its trade-off is information compression: S3 receives crisp intermediate centroids rather than the full S1/S2 fuzzy output shapes.
"""
    ),
    md("## 4. Environment and dependencies"),
    code(
        r"""
from pathlib import Path
import importlib.metadata as metadata
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from IPython.display import Markdown, display

ROOT = Path.cwd().resolve()
if not (ROOT / "Design" / "teammate_report_baseline").exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import InputValidationError, build_fuzzy_system
from src.fuzzy_system import EXTERNAL_INPUTS, FINAL_GUIDANCE, VARIABLE_UNITS

pd.set_option("display.max_rows", 110)
pd.set_option("display.max_colwidth", 120)
plt.style.use("seaborn-v0_8-whitegrid")

versions = {
    "Python": sys.version.split()[0],
    "scikit-fuzzy": metadata.version("scikit-fuzzy"),
    "NumPy": np.__version__,
    "SciPy": metadata.version("scipy"),
    "Matplotlib": metadata.version("matplotlib"),
    "pandas": pd.__version__,
}
display(pd.DataFrame(versions.items(), columns=["Component", "Version"]))
print("Repository root:", ROOT)
print("Randomness used: no")
"""
    ),
    md("## 5. Load and audit the active design"),
    code(
        r"""
system = build_fuzzy_system()
rule_counts = pd.Series([rule.subsystem for rule in system.rules]).value_counts().sort_index()
print(f"Loaded {len(system.membership_specs)} membership functions across {len(system.memberships_by_variable)} variables.")
print(f"Loaded {len(system.rules)} rules: " + ", ".join(f"{name}={count}" for name, count in rule_counts.items()))
print("The constructor also verified unique IDs, valid consequents, complete Cartesian rule coverage, and gap-free membership coverage.")
"""
    ),
    md("### 5.1 Linguistic terms and membership-function parameters"),
    code(
        r"""
membership_table = pd.DataFrame(system.membership_parameter_records())
display(membership_table)
"""
    ),
    md("### 5.2 Numerical membership validation"),
    code(
        r"""
membership_audit = []
for variable, specs in system.memberships_by_variable.items():
    curves = []
    for spec in specs:
        universe, values = system.membership_curve(variable, spec.label)
        curves.append(values)
    stacked = np.vstack(curves)
    membership_audit.append({
        "variable": variable,
        "universe_min": universe.min(),
        "universe_max": universe.max(),
        "points": len(universe),
        "minimum_membership": stacked.min(),
        "maximum_membership": stacked.max(),
        "minimum_collective_coverage": np.max(stacked, axis=0).min(),
        "finite": bool(np.all(np.isfinite(stacked))),
        "coverage_gap": bool(np.any(np.max(stacked, axis=0) <= 0)),
    })
membership_audit = pd.DataFrame(membership_audit)
display(membership_audit)
assert membership_audit["finite"].all()
assert not membership_audit["coverage_gap"].any()
assert (membership_audit["minimum_membership"] >= 0).all()
assert (membership_audit["maximum_membership"] <= 1).all()
"""
    ),
    md("### 5.3 Membership-function plots for all nine variables"),
    code(
        r"""
def plot_membership_partitions(system):
    variables = list(system.memberships_by_variable)
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)
    for ax, variable in zip(axes.flat, variables):
        for spec in system.memberships_by_variable[variable]:
            universe, values = system.membership_curve(variable, spec.label)
            ax.plot(universe, values, linewidth=2, label=spec.label)
        ax.set_title(variable)
        ax.set_xlabel(VARIABLE_UNITS[variable])
        ax.set_ylabel("Membership degree")
        ax.set_ylim(-0.02, 1.05)
        ax.legend(fontsize=8)
    return fig

plot_membership_partitions(system)
plt.show()
"""
    ),
    md(
        r"""
The extreme concepts use trapezoidal shoulders so values near a domain boundary remain fully in the extreme class. Interior concepts use triangular functions for transparent peaks and gradual overlap. Every curve reaches 1.0, every neighbouring transition is visible on the real unit scale, and the numerical audit confirms no valid universe point has zero collective membership.
"""
    ),
    md("## 6. Complete 96-rule base and rule matrices"),
    code(
        r"""
rule_table = pd.DataFrame(system.rule_records())
display(rule_table)
"""
    ),
    code(
        r"""
def rule_matrix(subsystem, row_variable, column_variable, fixed=None):
    rows = []
    for rule in system.rules:
        if rule.subsystem != subsystem:
            continue
        if fixed and any(rule.antecedents[name] != term for name, term in fixed.items()):
            continue
        rows.append({
            row_variable: rule.antecedents[row_variable],
            column_variable: rule.antecedents[column_variable],
            "output": rule.output_term,
        })
    return pd.DataFrame(rows).pivot(index=row_variable, columns=column_variable, values="output")

for owner_term in [spec.label for spec in system.memberships_by_variable["Previous Owners"]]:
    display(Markdown(f"**S1 ownership slice: {owner_term}**"))
    display(rule_matrix("S1", "Vehicle Age", "Mileage", {"Previous Owners": owner_term}))

display(Markdown("**S2 condition-equipment matrix**"))
display(rule_matrix("S2", "Verified Overall Condition", "Verified Equipment Breadth Index"))

for retention_term in [spec.label for spec in system.memberships_by_variable["Asking-Price Retention Ratio"]]:
    display(Markdown(f"**S3 retention slice: {retention_term}**"))
    display(rule_matrix("S3", "Base Resale Potential", "Quality Adjustment", {"Asking-Price Retention Ratio": retention_term}))
"""
    ),
    md(
        r"""
The rule base comes directly from the report-matched CSV. S1 never improves when an age, mileage, or transfer-history linguistic category worsens. S2 deliberately lets Poor condition force Adverse and Excellent condition force Favourable regardless of equipment. At each S3 linguistic peak, increasing the retention category never improves the consequent. All rules have unit weight and unambiguous AND grouping.
"""
    ),
    md("## 7. Representative complete inference case"),
    md(
        r"""
The representative case is intentionally placed in several overlap regions:

| Input | Value | Scenario meaning |
|---|---:|---|
| Vehicle Age | 7 years | overlap between Newer and Mature |
| Mileage | 125,000 km | overlap between Moderate and High |
| Previous Owners | 2 | peak Moderate Transfer History, overlapping High Transfer History boundary |
| Verified Condition | 3.8/5 | mainly Good, partly Excellent |
| Equipment Breadth | 65% | overlap between Standard and Premium |
| Retention Ratio | 62% | overlap between Moderate and High Retention |

**Expected before execution:** depreciation should limit potential, verified quality should be favourable, and the moderately high price retention should pull the final result toward **Fair**, possibly bordering Good. Several rules should activate, producing a non-trivial aggregate.
"""
    ),
    code(
        r"""
representative_case = {
    "vehicle_age": 7,
    "mileage": 125_000,
    "previous_owners": 2,
    "verified_overall_condition": 3.8,
    "verified_equipment_breadth_index": 65,
    "asking_price_retention_ratio": 62,
}
representative = system.evaluate(**representative_case)
display(pd.DataFrame([representative.as_record()]).T.rename(columns={0: "Value"}))
"""
    ),
    md("### 7.1 Fuzzification degrees"),
    code(
        r"""
def membership_records(stage):
    rows = []
    for variable, terms in stage.memberships.items():
        crisp = stage.inputs[variable]
        for term, degree in terms.items():
            rows.append({
                "stage": stage.subsystem,
                "variable": variable,
                "crisp_value": crisp,
                "unit": VARIABLE_UNITS[variable],
                "term": term,
                "membership_degree": degree,
            })
    return rows

fuzzification_table = pd.DataFrame(
    membership_records(representative.s1)
    + membership_records(representative.s2)
    + membership_records(representative.s3)
)
display(fuzzification_table)
"""
    ),
    code(
        r"""
def plot_crisp_memberships(system, variable_values):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for ax, (variable, value) in zip(axes.flat, variable_values.items()):
        for spec in system.memberships_by_variable[variable]:
            universe, values = system.membership_curve(variable, spec.label)
            ax.plot(universe, values, linewidth=2, label=spec.label)
        ax.axvline(value, color="black", linestyle="--", linewidth=1.5, label=f"crisp = {value:g}")
        ax.set_title(variable)
        ax.set_xlabel(VARIABLE_UNITS[variable])
        ax.set_ylabel("Membership degree")
        ax.set_ylim(-0.02, 1.05)
        ax.legend(fontsize=8)
    return fig

external_display_values = dict(zip(EXTERNAL_INPUTS, representative.external_inputs.values()))
plot_crisp_memberships(system, external_display_values)
plt.show()
"""
    ),
    md("### 7.2 Every rule's firing strength"),
    code(
        r"""
for stage in (representative.s1, representative.s2, representative.s3):
    display(Markdown(f"**{stage.subsystem}: {stage.output_variable} - all rule strengths**"))
    trace_table = pd.DataFrame(stage.rule_records())
    display(trace_table)
    print(f"Active rules: {len(stage.active_rules)} / {len(stage.rule_traces)}")
"""
    ),
    md("### 7.3 Strongest activated rules and consequent implication"),
    code(
        r"""
for stage in (representative.s1, representative.s2, representative.s3):
    active = pd.DataFrame([trace.as_record() for trace in stage.active_rules])
    active = active.sort_values("firing_strength", ascending=False)
    display(Markdown(f"**{stage.subsystem} active-rule trace**"))
    display(active)
"""
    ),
    code(
        r"""
s3_subsystem = system.subsystems["S3"]
s3_active = sorted(representative.s3.active_rules, key=lambda item: item.firing_strength, reverse=True)
fig, axes = plt.subplots(len(s3_active), 1, figsize=(11, 2.6 * len(s3_active)), sharex=True, constrained_layout=True)
if len(s3_active) == 1:
    axes = [axes]
for ax, trace in zip(axes, s3_active):
    consequent = s3_subsystem.consequent[trace.output_term].mf
    contribution = np.fmin(trace.firing_strength, consequent)
    ax.plot(representative.s3.output_universe, consequent, "--", color="grey", label=trace.output_term)
    ax.fill_between(representative.s3.output_universe, 0, contribution, alpha=0.55)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("membership")
    ax.set_title(f"{trace.rule_id}: {trace.output_term}, firing strength={trace.firing_strength:.4f}")
    ax.legend()
axes[-1].set_xlabel("Deal Attractiveness [score / 100]")
plt.show()
"""
    ),
    md("### 7.4 MAX aggregation and centroid defuzzification"),
    code(
        r"""
fig, ax = plt.subplots(figsize=(12, 5))
for spec in system.memberships_by_variable["Deal Attractiveness"]:
    universe, values = system.membership_curve("Deal Attractiveness", spec.label)
    ax.plot(universe, values, linestyle="--", alpha=0.6, label=spec.label)
ax.fill_between(
    representative.s3.output_universe,
    0,
    representative.s3.aggregated_output,
    color="tab:blue",
    alpha=0.45,
    label="MAX aggregate",
)
ax.axvline(
    representative.deal_attractiveness,
    color="black",
    linewidth=2,
    label=f"centroid = {representative.deal_attractiveness:.2f}",
)
ax.set_title("Representative final aggregate and crisp Deal Attractiveness")
ax.set_xlabel("Deal Attractiveness [score / 100]")
ax.set_ylabel("Membership degree")
ax.set_ylim(0, 1.05)
ax.legend(ncol=2)
plt.show()

print(f"scikit-fuzzy ControlSystem centroid: {representative.s3.crisp_output:.6f}")
print(f"independent trace centroid:          {representative.s3.manual_crisp_output:.6f}")
print(f"absolute difference:                 {abs(representative.s3.crisp_output - representative.s3.manual_crisp_output):.8f}")
"""
    ),
    md(
        r"""
### 7.5 Interpretation

Mechanically, S1 combines the partly Newer/Mature age and Moderate/High mileage memberships into a below-midpoint potential score. S2 is dominated by Good condition with Standard/Premium equipment, producing a favourable quality score. S3 then combines those crisp intermediate scores with Moderate/High Retention memberships. MAX aggregation leaves a Fair-centred region with some Good support, and centroid defuzzification gives the crisp result.

In domain terms, the vehicle is a **Fair** screening candidate: verified quality helps, but the depreciation profile and asking-price retention prevent a stronger recommendation. This agrees with the qualitative expectation stated before execution and should lead to comparison/inspection rather than automatic acceptance.
"""
    ),
    md(
        r"""
## 8. Reusable inference and failure handling

`FuzzySystem.evaluate(...)` is the single reusable component used by the notebook, tests, surface analysis, and CLI. It validates the six external inputs; runs S1 and S2; re-fuzzifies their crisp centroids in S3; returns all memberships, all 96 firing strengths, aggregates, and crisp outputs; and raises a descriptive exception if validation or inference fails. This prevents a separate interface-specific copy of the fuzzy logic.
"""
    ),
    code(
        r"""
invalid_examples = [
    ("non-numeric age", {**representative_case, "vehicle_age": "seven"}),
    ("fractional owners", {**representative_case, "previous_owners": 2.5}),
    ("zero retention", {**representative_case, "asking_price_retention_ratio": 0}),
    ("retention above range", {**representative_case, "asking_price_retention_ratio": 121}),
]
invalid_results = []
for name, case in invalid_examples:
    try:
        system.evaluate(**case)
        outcome = "unexpectedly accepted"
    except InputValidationError as exc:
        outcome = str(exc)
    invalid_results.append({"invalid case": name, "observed handling": outcome})
display(pd.DataFrame(invalid_results))
"""
    ),
    md("## 9. Test plan and expected behaviour (declared before results)"),
    code(
        r"""
test_plan = [
    {
        "test": "discounted strong vehicle",
        "case": dict(vehicle_age=3, mileage=35_000, previous_owners=1, verified_overall_condition=4.5, verified_equipment_breadth_index=80, asking_price_retention_ratio=35),
        "expected": {"Excellent"},
        "reason": "strong depreciation/quality profile plus a low retention ratio",
    },
    {
        "test": "balanced vehicle",
        "case": dict(vehicle_age=8, mileage=100_000, previous_owners=2, verified_overall_condition=3.2, verified_equipment_breadth_index=55, asking_price_retention_ratio=60),
        "expected": {"Fair"},
        "reason": "central terms should produce the central final region",
    },
    {
        "test": "overpriced weak vehicle",
        "case": dict(vehicle_age=18, mileage=250_000, previous_owners=5, verified_overall_condition=1, verified_equipment_breadth_index=20, asking_price_retention_ratio=110),
        "expected": {"Poor"},
        "reason": "low potential, adverse quality, and very high retention",
    },
    {
        "test": "minimum operational inputs",
        "case": dict(vehicle_age=0, mileage=0, previous_owners=0, verified_overall_condition=0, verified_equipment_breadth_index=0, asking_price_retention_ratio=0.1),
        "expected": {"Fair"},
        "reason": "the extreme discount compensates for adverse verified quality in S3",
    },
    {
        "test": "maximum inputs",
        "case": dict(vehicle_age=20, mileage=300_000, previous_owners=5, verified_overall_condition=5, verified_equipment_breadth_index=100, asking_price_retention_ratio=120),
        "expected": {"Weak"},
        "reason": "excellent quality cannot fully offset very low potential and maximum retention",
    },
    {
        "test": "representative overlap",
        "case": representative_case,
        "expected": {"Fair"},
        "reason": "favourable quality is moderated by depreciation and price retention",
    },
]
display(pd.DataFrame([{**{k: v for k, v in item.items() if k != "case"}, "inputs": item["case"]} for item in test_plan]))
"""
    ),
    md("### 9.1 Test results"),
    code(
        r"""
test_results = []
for item in test_plan:
    result = system.evaluate(**item["case"])
    test_results.append({
        "test": item["test"],
        "expected": ", ".join(sorted(item["expected"])),
        "potential": round(result.base_resale_potential, 3),
        "quality": round(result.quality_adjustment, 3),
        "crisp output": round(result.deal_attractiveness, 3),
        "observed region": result.grade,
        "assessment": "PASS" if result.grade in item["expected"] else "REVIEW",
        "explanation": result.recommendation,
    })
test_results = pd.DataFrame(test_results)
display(test_results)
assert (test_results["assessment"] == "PASS").all()
"""
    ),
    md("### 9.2 Boundary analysis"),
    code(
        r"""
boundary_rows = []
for boundary in [2, 4, 6, 8, 14, 16]:
    values = []
    for age in [boundary - 0.01, boundary, boundary + 0.01]:
        result = system.evaluate(**{**representative_case, "vehicle_age": age})
        values.append(result.deal_attractiveness)
    boundary_rows.append({
        "age boundary": boundary,
        "below": values[0],
        "at": values[1],
        "above": values[2],
        "below-to-above change": values[2] - values[0],
    })
display(pd.DataFrame(boundary_rows))

age_values = np.linspace(0, 20, 41)
age_outputs = [system.evaluate(**{**representative_case, "vehicle_age": float(age)}).deal_attractiveness for age in age_values]
plt.figure(figsize=(11, 4))
plt.plot(age_values, age_outputs, marker="o", markersize=3)
plt.title("Vehicle-age sensitivity around fuzzy transitions")
plt.xlabel("Vehicle Age [years]")
plt.ylabel("Deal Attractiveness [score / 100]")
plt.show()
"""
    ),
    md("### 9.3 Defuzzification-method comparison"),
    code(
        r"""
defuzzification_results = []
for method in ["centroid", "bisector", "mom", "som", "lom"]:
    value = float(fuzz.defuzz(
        representative.s3.output_universe,
        representative.s3.aggregated_output,
        method,
    ))
    defuzzification_results.append({"method": method, "crisp score": value})
display(pd.DataFrame(defuzzification_results))
"""
    ),
    md(
        r"""
Centroid remains the approved choice because it uses the entire aggregated area, including conflicting Fair and Good support. Maximum-based methods look only at the highest plateau and therefore discard meaningful shape information; smallest/largest of maximum can also appear artificially conservative or aggressive.
"""
    ),
    md("### 9.4 Retention-ratio sensitivity"),
    code(
        r"""
retention_values = np.linspace(0.1, 120, 49)
retention_outputs = np.array([
    system.evaluate(**{**representative_case, "asking_price_retention_ratio": float(value)}).deal_attractiveness
    for value in retention_values
])
changes = np.diff(retention_outputs)
plt.figure(figsize=(11, 4))
plt.plot(retention_values, retention_outputs, linewidth=2)
plt.title("Retention-ratio sensitivity for the representative vehicle")
plt.xlabel("Asking-Price Retention Ratio [%]")
plt.ylabel("Deal Attractiveness [score / 100]")
plt.show()
print(f"Overall change: {retention_outputs[-1] - retention_outputs[0]:.3f} points")
print(f"Largest local upward sampled step: {changes.max():.3f} points")
print(f"Undefined results: {np.count_nonzero(~np.isfinite(retention_outputs))}")
"""
    ),
    md(
        r"""
The overall response decreases substantially as asking-price retention rises, matching the rule-base policy. A small local reversal can occur in an overlap region because several Potential, Quality, and Retention terms fire together and centroid blending changes the aggregate shape. This is a documented model limitation rather than a missing rule or empty-output hole.
"""
    ),
    md("### 9.5 Two-input control surface"),
    code(
        r"""
surface_ages = np.linspace(0, 20, 11)
surface_retentions = np.linspace(0.1, 120, 11)
surface = np.empty((len(surface_ages), len(surface_retentions)))
started = time.perf_counter()
for i, age in enumerate(surface_ages):
    for j, retention in enumerate(surface_retentions):
        surface[i, j] = system.evaluate(
            **{
                **representative_case,
                "vehicle_age": float(age),
                "asking_price_retention_ratio": float(retention),
            }
        ).deal_attractiveness
elapsed = time.perf_counter() - started

fig, ax = plt.subplots(figsize=(11, 6))
image = ax.imshow(
    surface,
    origin="lower",
    aspect="auto",
    extent=[surface_retentions.min(), surface_retentions.max(), surface_ages.min(), surface_ages.max()],
    cmap="viridis",
    vmin=0,
    vmax=100,
)
contours = ax.contour(surface_retentions, surface_ages, surface, colors="white", linewidths=0.7)
ax.clabel(contours, inline=True, fontsize=8, fmt="%.0f")
ax.set_title("Deal Attractiveness surface: Vehicle Age vs Retention Ratio")
ax.set_xlabel("Asking-Price Retention Ratio [%]")
ax.set_ylabel("Vehicle Age [years]")
fig.colorbar(image, ax=ax, label="Deal Attractiveness [score / 100]")
plt.show()
print(f"Grid evaluations: {surface.size}; elapsed: {elapsed:.2f} s; undefined cells: {np.count_nonzero(~np.isfinite(surface))}")
"""
    ),
    md("### 9.6 Rule-coverage analysis"),
    code(
        r"""
coverage_rows = []
for rule in system.rules:
    result = system.evaluate_rule_peak(rule.rule_id)
    trace = next(item for item in result.rule_traces if item.rule_id == rule.rule_id)
    coverage_rows.append({
        "rule_id": rule.rule_id,
        "subsystem": rule.subsystem,
        "planned consequent": rule.output_term,
        "firing strength at planned peak": trace.firing_strength,
        "observed strongest output": result.strongest_output_term,
        "covered": trace.firing_strength > 0 and result.strongest_output_term == rule.output_term,
    })
coverage_table = pd.DataFrame(coverage_rows)
display(coverage_table)
display(coverage_table.groupby("subsystem")["covered"].agg(["count", "sum", "all"]))
assert coverage_table["covered"].all()
"""
    ),
    md(
        r"""
## 10. Evidence level, performance, and reproducibility

All 96 rules fire at their report-planned peak and yield the intended strongest consequent. The automated suite separately checks design integrity, every rule, normal/extreme/boundary cases, invalid values, trace agreement, sensitivity, and CLI recovery. The notebook runs deterministically from top to bottom using the repository `.venv` and declared requirements.

No expert-labelled transaction dataset is available in the active baseline, so these results establish **functional and qualitative validity**, not statistical pricing accuracy. Claims are limited accordingly.
"""
    ),
    md(
        r"""
## 11. Repeat-until-exit interactive program

The assignment interaction requirement is implemented in `src/cli.py`. It validates each response, explains the error, re-prompts until corrected, evaluates repeated cases, and stops only when the user enters `q`, `quit`, or `exit`.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src
```
"""
    ),
    md("## 12. Final clean demonstration"),
    code(
        r"""
final_demo = system.evaluate(**representative_case)
active_final_rules = sorted(
    final_demo.s3.active_rules,
    key=lambda item: item.firing_strength,
    reverse=True,
)
print("Inputs:")
for name, value in final_demo.external_inputs.items():
    print(f"  {name}: {value:g} {VARIABLE_UNITS[name]}")
print("\nStrongest final-stage rules:")
for trace in active_final_rules[:5]:
    print(f"  {trace.rule_id}: strength={trace.firing_strength:.3f} -> {trace.output_term}")
print(f"\nDeal Attractiveness: {final_demo.deal_attractiveness:.2f}/100 [{final_demo.grade}]")
print("Recommendation:", final_demo.recommendation)
"""
    ),
    md(
        r"""
## 13. Results summary

- All 33 report-approved membership functions are loaded from the active design file, stay within `[0, 1]`, reach their intended peak/plateau, and collectively cover every universe.
- The complete 48 + 12 + 36 rule architecture is constructed with scikit-fuzzy and independently traced with the same MIN-MIN-MAX-centroid configuration.
- The representative overlap case produces an explainable Fair recommendation; all memberships, rule strengths, contributions, aggregate, and centroid are visible above.
- All planned rule-peak checks reach the intended consequent, and the normal, extreme, boundary, and invalid-input cases behave as stated in the predeclared test plan.
- Boundary changes are gradual and the control surface has no undefined cells. Retention has the expected large overall negative effect, with a small local overlap reversal documented for later calibration.
"""
    ),
    md(
        r"""
## 14. Limitations and future improvements

1. Membership breakpoints and consequents are research-informed design assumptions rather than parameters calibrated on labelled transactions.
2. Crisp S1/S2 hand-offs compress the earlier fuzzy evidence before S3.
3. The system assumes verified, correctly scaled inputs and omits brand, model, service history, accident history, geography, and current market conditions.
4. The final score is a screening aid, not a price estimate, safety certificate, or autonomous purchase decision.
5. Centroid blending can create a small local sensitivity reversal even though the linguistic retention slices are monotone.

Future work should obtain expert-labelled cases, compare recommendations with observed screening decisions, calibrate membership breakpoints/rule weights, quantify uncertainty in the input evidence, test alternative hierarchical hand-offs, and specifically constrain or tune the small non-monotone overlap region.
"""
    ),
    md(
        r"""
## 15. Conclusion

The approved hierarchical used-car fuzzy system has been implemented with six external inputs, two intermediate scores, one final Deal Attractiveness score, and 96 explainable Mamdani rules. The representative trace shows how partial memberships and competing rules form a final aggregate rather than a black-box number. Fresh rule, boundary, invalid-input, sensitivity, and surface checks establish repeatable functional behaviour while keeping the absence of statistical accuracy evidence explicit.

## References

- Teammate report: `Final Assignment/Fuzzy_Report_Latest_Teammate.docx`.
- Active machine-readable design: `Design/teammate_report_baseline/`.
- scikit-fuzzy documentation, *The Tipping Problem - The Hard Way* and *New API* examples: https://scikit-fuzzy.github.io/scikit-fuzzy/auto_examples/
- Mamdani, E. H., & Assilian, S. (1975). An experiment in linguistic synthesis with a fuzzy logic controller.
- Zadeh, L. A. (1965). Fuzzy sets.
- Domain and membership-function sources cited in the teammate report remain the authority for the approved design rationale.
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
        "language_info": {"name": "python", "version": "3.14"},
    },
)
nbf.write(notebook, NOTEBOOK_PATH)
print(f"Wrote {NOTEBOOK_PATH} with {len(cells)} cells.")
