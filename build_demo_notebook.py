r"""Build the themed interactive fuzzy-system demonstration notebook.

Run from the repository root with the repository-local environment:

    .\.venv\Scripts\python.exe Implementation\build_demo_notebook.py
"""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "Implementation" / "02_fuzzy_system_demo.ipynb"


def md(source: str, *, tags=()):
    cell = nbf.v4.new_markdown_cell(dedent(source).strip())
    if tags:
        cell.metadata["tags"] = list(tags)
    return cell


def code(source: str, *, tags=()):
    cell = nbf.v4.new_code_cell(dedent(source).strip())
    if tags:
        cell.metadata["tags"] = list(tags)
    return cell


cells = [
    md(
        """
        # DriveSense Fuzzy Vehicle Evaluator

        A notebook-native demonstration of the report-approved three-stage Mamdani system. Enter verified vehicle information and two prices; the dashboard calculates the asking-price retention ratio and explains the resulting screening recommendation.

        **Price assumption:** Asking Price and Original New-Vehicle Price use the same currency. “Original” means the verified original base new-vehicle list price. Currency conversion and current-market price estimation are outside scope.
        """
    ),
    code(
        """
        from pathlib import Path
        import sys

        import ipywidgets as widgets
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from IPython.display import HTML, clear_output, display

        ROOT = Path.cwd().resolve()
        if not (ROOT / "Design" / "teammate_report_baseline").exists():
            ROOT = ROOT.parent
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))

        from src import (
            InputValidationError,
            build_fuzzy_system,
            calculate_retention_ratio,
            evaluate_from_prices,
        )

        system = build_fuzzy_system()
        plt.style.use("dark_background")
        """,
        tags=("remove_input",),
    ),
    code(
        """
        assert calculate_retention_ratio(60_000, 100_000) == 60.0

        for asking, original in [(0, 100_000), (-1, 100_000), (60_000, 0), (60_000, -1)]:
            try:
                calculate_retention_ratio(asking, original)
                raise AssertionError("Invalid price was accepted")
            except InputValidationError:
                pass

        try:
            evaluate_from_prices(
                system,
                vehicle_age=8,
                mileage=100_000,
                previous_owners=2,
                verified_overall_condition=3.2,
                verified_equipment_breadth_index=55,
                asking_price=121_000,
                original_new_price=100_000,
            )
            raise AssertionError("Retention ratio above 120% was accepted")
        except InputValidationError:
            pass

        price_based = evaluate_from_prices(
            system,
            vehicle_age=8,
            mileage=100_000,
            previous_owners=2,
            verified_overall_condition=3.2,
            verified_equipment_breadth_index=55,
            asking_price=60_000,
            original_new_price=100_000,
        )
        direct = system.evaluate(
            vehicle_age=8,
            mileage=100_000,
            previous_owners=2,
            verified_overall_condition=3.2,
            verified_equipment_breadth_index=55,
            asking_price_retention_ratio=60,
        )
        assert price_based.retention_ratio == 60.0
        assert np.isclose(price_based.result.deal_attractiveness, direct.deal_attractiveness)
        display(HTML("<div style='display:none'>DEMO_SMOKE_CHECKS=PASS</div>"))
        """,
        tags=("remove_input",),
    ),
    md(
        """
        ## Interactive dashboard

        Use a preset or enter your own verified measurements. The dashboard starts with the balanced example already evaluated. Validation appears inside the interface rather than as a kernel traceback.
        """
    ),
    code(
        '''
        THEME_CSS = """
        <style>
        :root { --navy:#071426; --slate:#10243d; --panel:#152b46; --cyan:#61dafb; --teal:#36d7b7; --gold:#f6ae2d; --text:#eef6ff; --muted:#a9bbce; }
        body, .jp-Notebook, .voila-notebook { background:#071426 !important; color:var(--text) !important; }
        .ds-shell { font-family:"Segoe UI",Inter,Arial,sans-serif; color:var(--text); width:100%; }
        .ds-hero { background:linear-gradient(120deg,#0a1d35 0%,#123b55 65%,#07586b 100%); padding:22px 26px; border-radius:18px; border:1px solid #2d5774; box-shadow:0 12px 32px #0006; }
        .ds-kicker { color:var(--cyan); letter-spacing:2.2px; font-size:12px; font-weight:800; }
        .ds-title { font-size:30px; line-height:1.1; font-weight:800; margin:5px 0 8px; color:#fff; }
        .ds-subtitle { color:#c5d9ea; font-size:14px; max-width:900px; }
        .ds-panel { background:linear-gradient(180deg,#132b47,#0e2138); border:1px solid #284966; border-radius:16px; padding:16px; box-shadow:0 8px 22px #0004; min-width:0; overflow:hidden; }
        .ds-section { color:var(--cyan); font-size:13px; font-weight:800; letter-spacing:1px; text-transform:uppercase; margin:2px 0 10px; }
        .ds-ratio { background:#071b2d; border:1px solid #2a6077; border-radius:12px; padding:12px; color:#dff8ff; }
        .ds-ratio strong { color:var(--cyan); font-size:22px; }
        .ds-note { color:var(--muted); font-size:12px; line-height:1.45; }
        .ds-alert { background:#4b1e2b; color:#ffd9e1; border:1px solid #a54b64; padding:11px 13px; border-radius:10px; margin-top:8px; }
        .ds-card-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(155px,1fr)); gap:12px; margin-bottom:14px; }
        .ds-card { background:linear-gradient(145deg,#173451,#10253d); border:1px solid #31536d; border-radius:14px; padding:15px; min-height:90px; }
        .ds-card-label { color:#9bb1c7; font-size:11px; letter-spacing:.8px; text-transform:uppercase; }
        .ds-card-value { color:#fff; font-size:26px; font-weight:800; margin-top:5px; }
        .ds-card-unit { color:#86a0b8; font-size:12px; }
        .ds-grade { border:2px solid currentColor; }
        .ds-recommendation { background:#0b2034; border-left:4px solid var(--gold); border-radius:8px; padding:13px 15px; margin:8px 0 16px; color:#ecf6ff; }
        .ds-rule { margin:8px 0; }
        .ds-rule-head { display:flex; justify-content:space-between; gap:10px; color:#d7e6f3; font-size:12px; }
        .ds-bar-bg { height:8px; background:#071728; border-radius:99px; overflow:hidden; margin-top:4px; }
        .ds-bar-fill { height:100%; background:linear-gradient(90deg,var(--cyan),var(--gold)); border-radius:99px; }
        .ds-explain { color:#c1d3e3; line-height:1.55; font-size:13px; }
        .ds-footer { color:#829bb2; font-size:11px; padding:8px 12px; text-align:center; }
        .ds-widget-panel .widget-label { color:#d8e7f4 !important; font-weight:600; }
        .ds-widget-panel input, .ds-widget-panel select { background:#eef6ff !important; color:#082033 !important; border:1px solid #55728b !important; }
        .ds-panel img, .ds-panel canvas, .ds-panel svg { max-width:100% !important; height:auto !important; }
        .ds-panel table { font-size:11px; }
        .ds-content-grid { grid-template-columns:minmax(300px,.38fr) minmax(0,.62fr) !important; min-width:0 !important; }
        .ds-evaluate button { background:var(--gold) !important; color:#15202a !important; font-weight:800 !important; border:none !important; }
        .ds-reset button { background:#29445c !important; color:white !important; border:1px solid #55728b !important; }
        .ds-preset button { background:#123854 !important; color:#dff8ff !important; border:1px solid #2a7894 !important; font-size:11px !important; }
        @media (max-width:900px) { .ds-title{font-size:25px} .ds-card-grid{grid-template-columns:repeat(2,minmax(130px,1fr));} .ds-content-grid{grid-template-columns:minmax(0,1fr) !important;} }
        </style>
        """
        display(HTML(THEME_CSS))
        ''',
        tags=("remove_input",),
    ),
    code(
        """
        age = widgets.FloatSlider(value=8, min=0, max=20, step=0.1, description="Vehicle Age", continuous_update=False, readout_format=".1f", style={"description_width":"150px"}, layout=widgets.Layout(width="100%"))
        mileage = widgets.BoundedFloatText(value=100_000, min=0, max=300_000, step=1_000, description="Mileage (km)", style={"description_width":"150px"}, layout=widgets.Layout(width="100%"))
        owners = widgets.BoundedIntText(value=2, min=0, max=5, description="Previous Owners", style={"description_width":"150px"}, layout=widgets.Layout(width="100%"))
        condition = widgets.FloatSlider(value=3.2, min=0, max=5, step=0.1, description="Condition / 5", continuous_update=False, readout_format=".1f", style={"description_width":"150px"}, layout=widgets.Layout(width="100%"))
        equipment = widgets.FloatSlider(value=55, min=0, max=100, step=1, description="Equipment (%)", continuous_update=False, style={"description_width":"150px"}, layout=widgets.Layout(width="100%"))
        asking_price = widgets.FloatText(value=60_000, description="Asking Price", step=1_000, style={"description_width":"150px"}, layout=widgets.Layout(width="100%"))
        original_price = widgets.FloatText(value=100_000, description="Original New Price", step=1_000, style={"description_width":"150px"}, layout=widgets.Layout(width="100%"))

        ratio_display = widgets.HTML()
        validation_display = widgets.HTML()
        result_output = widgets.Output(layout=widgets.Layout(width="100%"))

        evaluate_button = widgets.Button(description="Evaluate Vehicle", icon="car", button_style="", layout=widgets.Layout(width="64%", height="42px"))
        reset_button = widgets.Button(description="Reset", icon="refresh", layout=widgets.Layout(width="34%", height="42px"))
        evaluate_button.add_class("ds-evaluate")
        reset_button.add_class("ds-reset")

        strong_button = widgets.Button(description="Strong Discounted", layout=widgets.Layout(width="32%"))
        balanced_button = widgets.Button(description="Balanced", layout=widgets.Layout(width="32%"))
        weak_button = widgets.Button(description="Weak / Overpriced", layout=widgets.Layout(width="32%"))
        for button in (strong_button, balanced_button, weak_button):
            button.add_class("ds-preset")

        PRESETS = {
            "strong": dict(age=3, mileage=35_000, owners=1, condition=4.5, equipment=80, asking=35_000, original=100_000),
            "balanced": dict(age=8, mileage=100_000, owners=2, condition=3.2, equipment=55, asking=60_000, original=100_000),
            "weak": dict(age=18, mileage=250_000, owners=5, condition=1.0, equipment=20, asking=110_000, original=100_000),
        }
        """,
        tags=("remove_input",),
    ),
    code(
        '''
        GRADE_COLORS = {
            "Poor": "#ff6b6b",
            "Weak": "#ff9f43",
            "Fair": "#f6c85f",
            "Good": "#36d7b7",
            "Excellent": "#72e59a",
        }


        def update_ratio(*_):
            try:
                ratio = calculate_retention_ratio(asking_price.value, original_price.value)
                state = "" if ratio <= 120 else "<br><span style='color:#ff9b9b'>Above the model's 120% operational maximum</span>"
                ratio_display.value = (
                    "<div class='ds-ratio'><span>Retention Ratio = Asking Price / Original New-Vehicle Price × 100</span>"
                    f"<br><strong>{ratio:.2f}%</strong>{state}</div>"
                )
            except InputValidationError as exc:
                ratio_display.value = f"<div class='ds-ratio'><strong>—</strong><br><span style='color:#ffb8c5'>{exc}</span></div>"


        def membership_table(result):
            rows = []
            for stage in (result.s1, result.s2, result.s3):
                for variable, terms in stage.memberships.items():
                    for term, degree in terms.items():
                        if degree > 0:
                            rows.append({
                                "Stage": stage.subsystem,
                                "Variable": variable,
                                "Term": term,
                                "Degree": degree,
                            })
            return pd.DataFrame(rows).sort_values(["Stage", "Variable", "Degree"], ascending=[True, True, False])


        def active_rule_html(result):
            active = sorted(result.s3.active_rules, key=lambda item: item.firing_strength, reverse=True)[:6]
            if not active:
                return "<div class='ds-note'>No active final-stage rules.</div>"
            blocks = []
            for trace in active:
                strength = trace.firing_strength
                blocks.append(
                    "<div class='ds-rule'>"
                    f"<div class='ds-rule-head'><span><b>{trace.rule_id}</b> → {trace.output_term}</span><span>{strength:.3f}</span></div>"
                    f"<div class='ds-bar-bg'><div class='ds-bar-fill' style='width:{strength*100:.1f}%'></div></div>"
                    f"<div class='ds-note'>{trace.readable_rule}</div>"
                    "</div>"
                )
            return "".join(blocks)


        def render_result(price_result):
            result = price_result.result
            grade_color = GRADE_COLORS.get(result.grade, "#61dafb")
            strongest = max(result.s3.active_rules, key=lambda item: item.firing_strength)
            cards = f"""
            <div class='ds-card-grid'>
              <div class='ds-card'><div class='ds-card-label'>S1 Base Resale Potential</div><div class='ds-card-value'>{result.base_resale_potential:.2f}</div><div class='ds-card-unit'>score / 100</div></div>
              <div class='ds-card'><div class='ds-card-label'>S2 Quality Adjustment</div><div class='ds-card-value'>{result.quality_adjustment:.2f}</div><div class='ds-card-unit'>score / 100</div></div>
              <div class='ds-card'><div class='ds-card-label'>Retention Ratio</div><div class='ds-card-value'>{price_result.retention_ratio:.2f}%</div><div class='ds-card-unit'>calculated without premature rounding</div></div>
              <div class='ds-card ds-grade' style='color:{grade_color}'><div class='ds-card-label'>Final Deal Attractiveness</div><div class='ds-card-value' style='color:{grade_color}'>{result.deal_attractiveness:.2f}</div><div><b>{result.grade}</b></div></div>
            </div>
            <div class='ds-recommendation'><b>Recommendation:</b> {result.recommendation}</div>
            """
            explanation = f"""
            <div class='ds-explain'>
            The system first converts Age, Mileage, and Previous Owners into <b>S1 = {result.base_resale_potential:.2f}</b>.
            Condition and Equipment form <b>S2 = {result.quality_adjustment:.2f}</b>. S3 re-fuzzifies both scores and combines them with the calculated
            <b>{price_result.retention_ratio:.2f}% retention ratio</b>. The strongest displayed final-stage rule is <b>{strongest.rule_id}</b>
            at firing strength <b>{strongest.firing_strength:.3f}</b>. MAX aggregation combines every active consequent and centroid defuzzification
            produces <b>{result.deal_attractiveness:.2f}/100 ({result.grade})</b>.
            </div>
            """

            with result_output:
                clear_output(wait=True)
                display(HTML(cards))
                display(HTML("<div class='ds-section'>Active memberships</div>"))
                table = membership_table(result)
                display(table.style.format({"Degree": "{:.3f}"}).background_gradient(subset=["Degree"], cmap="YlGnBu", vmin=0, vmax=1))
                display(HTML("<div class='ds-section' style='margin-top:18px'>Strongest active final-stage rules</div>" + active_rule_html(result)))
                display(HTML("<div class='ds-section' style='margin-top:18px'>Final aggregate and centroid</div>"))
                fig, ax = plt.subplots(figsize=(10, 3.8), facecolor="#0e2138")
                ax.set_facecolor("#0e2138")
                for spec in system.memberships_by_variable["Deal Attractiveness"]:
                    universe, values = system.membership_curve("Deal Attractiveness", spec.label)
                    ax.plot(universe, values, linestyle="--", alpha=.42, linewidth=1.2, label=spec.label)
                ax.fill_between(result.s3.output_universe, 0, result.s3.aggregated_output, color="#61dafb", alpha=.48, label="MAX aggregate")
                ax.axvline(result.deal_attractiveness, color="#f6ae2d", linewidth=2.6, label=f"centroid {result.deal_attractiveness:.2f}")
                ax.set(xlabel="Deal Attractiveness / 100", ylabel="Membership", ylim=(0, 1.05))
                ax.grid(alpha=.15)
                ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.22))
                fig.tight_layout()
                display(fig)
                plt.close(fig)
                display(HTML("<div class='ds-section' style='margin-top:12px'>How the result was produced</div>" + explanation))


        def evaluate_ui(*_):
            validation_display.value = ""
            try:
                price_result = evaluate_from_prices(
                    system,
                    vehicle_age=age.value,
                    mileage=mileage.value,
                    previous_owners=owners.value,
                    verified_overall_condition=condition.value,
                    verified_equipment_breadth_index=equipment.value,
                    asking_price=asking_price.value,
                    original_new_price=original_price.value,
                )
            except (InputValidationError, ValueError, TypeError) as exc:
                validation_display.value = f"<div class='ds-alert'><b>Please correct the input:</b> {exc}</div>"
                with result_output:
                    clear_output(wait=True)
                    display(HTML("<div class='ds-panel ds-note'>No result was produced. Correct the highlighted pricing or vehicle value and evaluate again.</div>"))
                return
            render_result(price_result)


        def apply_preset(name):
            preset = PRESETS[name]
            age.value = preset["age"]
            mileage.value = preset["mileage"]
            owners.value = preset["owners"]
            condition.value = preset["condition"]
            equipment.value = preset["equipment"]
            asking_price.value = preset["asking"]
            original_price.value = preset["original"]
            update_ratio()
            evaluate_ui()


        asking_price.observe(update_ratio, names="value")
        original_price.observe(update_ratio, names="value")
        evaluate_button.on_click(evaluate_ui)
        reset_button.on_click(lambda _: apply_preset("balanced"))
        strong_button.on_click(lambda _: apply_preset("strong"))
        balanced_button.on_click(lambda _: apply_preset("balanced"))
        weak_button.on_click(lambda _: apply_preset("weak"))
        ''',
        tags=("remove_input",),
    ),
    code(
        '''
        hero = widgets.HTML("""
        <div class='ds-shell ds-hero'>
          <div class='ds-kicker'>REPORT-ALIGNED MAMDANI DECISION SUPPORT</div>
          <div class='ds-title'>DriveSense Fuzzy Vehicle Evaluator</div>
          <div class='ds-subtitle'>Explore how verified vehicle attributes and price retention combine across 96 explainable rules. This is a screening aid—not a price estimate, inspection, or autonomous purchase decision.</div>
        </div>
        """)

        input_panel = widgets.VBox([
            widgets.HTML("<div class='ds-section'>Vehicle evidence</div>"),
            age, mileage, owners, condition, equipment,
            widgets.HTML("<div class='ds-section' style='margin-top:12px'>Same-currency pricing</div>"),
            asking_price, original_price, ratio_display,
            widgets.HTML("<div class='ds-note'>Retention Ratio = Asking Price / Original New-Vehicle Price × 100. Values above 120% are outside the approved operational range.</div>"),
            widgets.HBox([evaluate_button, reset_button], layout=widgets.Layout(width="100%", justify_content="space-between")),
            validation_display,
            widgets.HTML("<div class='ds-section' style='margin-top:14px'>Preset cases</div>"),
            widgets.HBox([strong_button, balanced_button, weak_button], layout=widgets.Layout(width="100%", justify_content="space-between")),
        ], layout=widgets.Layout(width="100%", min_width="0"))
        input_panel.add_class("ds-shell")
        input_panel.add_class("ds-panel")
        input_panel.add_class("ds-widget-panel")

        result_panel = widgets.VBox([
            widgets.HTML("<div class='ds-shell ds-section'>Evaluation evidence</div>"),
            result_output,
        ], layout=widgets.Layout(width="100%", min_width="0"))
        result_panel.add_class("ds-shell")
        result_panel.add_class("ds-panel")

        footer = widgets.HTML("<div class='ds-footer'>Type-1 Mamdani · MIN conjunction · MIN implication · MAX aggregation · centroid defuzzification · 96 rules</div>")

        content_grid = widgets.GridBox(
            children=[input_panel, result_panel],
            layout=widgets.Layout(
                width="100%",
                grid_template_columns="minmax(330px, 0.38fr) minmax(480px, 0.62fr)",
                grid_gap="16px",
                align_items="flex-start",
            ),
        )
        content_grid.add_class("ds-content-grid")
        app = widgets.AppLayout(
            header=hero,
            center=content_grid,
            footer=footer,
            pane_heights=["150px", "1fr", "42px"],
            layout=widgets.Layout(width="100%", min_height="900px"),
        )
        app.add_class("ds-shell")

        update_ratio()
        evaluate_ui()
        display(app)
        display(HTML("<div style='display:none'>DASHBOARD_INITIAL_CASE=BALANCED_EVALUATED</div>"))
        ''',
        tags=("remove_input",),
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
        "voila": {"theme": "dark", "strip_sources": True},
    },
)
nbf.write(notebook, NOTEBOOK_PATH)
print(f"Wrote {NOTEBOOK_PATH} with {len(cells)} cells.")
