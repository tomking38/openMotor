"""Family-to-CEA mapping, S/ke spread stats, and the CEA family-fit CLI."""

import math
import os
import tempfile
import unittest

from erosion_fit.catalog import load_catalog, select_motors
from erosion_fit.cea_families import (
    DEFAULT_MODEL_TEXT,
    DEFAULT_OUTPUT_DIR,
    PARAM_FOR_QUANTITY,
    apply_family_cea,
    bound_hit,
    build_spread_rows,
    cea_recipe,
    filter_motors,
    format_comparison_lines,
    format_spread_table,
    mapping_for_family,
    paired_comparisons,
    parse_bounds,
    parse_family_list,
    parse_weights,
    quantity_for_model,
    render_summary_markdown,
    resolve_chemistries,
    resolve_jobs,
    resolve_models,
    spread_stats,
    validate_preset_ids,
    write_csv,
)
from erosion_fit.fit_erosion_cea_by_family import build_parser
from erosion_fit.global_fit import ALL_MODELS, param_name
from motorlib.cea import PRESETS
from motorlib.erosion import EROSION_MODELS
from uilib.defaults import BT_PROPS

_CATALOG = os.path.join(os.path.dirname(__file__), "..", "..", "erosion_fit", "motors.yaml")

# Every family that is enabled in motors.yaml today, and its dedicated preset.
_ENABLED_PRESETS = {
    "Blue Thunder": "at-blue-thunder",
    "Dark Matter": "at-dark-matter",
    "Mojave Green": "at-mojave-green",
    "New Blue Thunder": "at-new-blue-thunder",
    "Propellant X": "at-propellant-x",
    "Redline": "at-redline",
    "Super Thunder": "at-super-thunder",
    "Warp 9": "at-warp-9",
    "White Lightning": "at-white-lightning",
}


class TestFamilyCeaMapping(unittest.TestCase):
    def test_preset_ids_exist(self):
        self.assertEqual(validate_preset_ids(), [])
        ids = {preset["id"] for preset in PRESETS}
        for preset_id in _ENABLED_PRESETS.values():
            self.assertIn(preset_id, ids)

    def test_every_enabled_catalog_family_is_a_clean_preset(self):
        catalog = load_catalog(_CATALOG)
        enabled = select_motors(catalog)
        families = {motor.get("prop_info") for motor in enabled}
        self.assertEqual(families, set(_ENABLED_PRESETS))
        for family, preset_id in _ENABLED_PRESETS.items():
            mapping = mapping_for_family(family)
            self.assertTrue(mapping.clean, family)
            self.assertEqual(mapping.kind, "preset")
            self.assertEqual(mapping.preset_id, preset_id)
            self.assertTrue(mapping.uses_cea)

    def test_name_normalization_still_hits_the_clean_preset(self):
        for label in ("blue thunder", "RCS - Blue Thunder", "WARP 9", "Propellant X"):
            mapping = mapping_for_family(label)
            self.assertTrue(mapping.clean, label)
            self.assertIsNotNone(mapping.preset_id)

    def test_documented_fallbacks_warn_and_do_not_invent_formulations(self):
        slow = mapping_for_family("Super White Lightning")
        self.assertFalse(slow.clean)
        self.assertEqual(slow.kind, "fallback")
        self.assertEqual(slow.preset_id, "at-white-lightning")
        self.assertIn("White Lightning", slow.note)

        for family in ("Black Max", "Blackjack", "black jack", "Metalstorm", "White Lightning/Warp 9", None):
            mapping = mapping_for_family(family)
            self.assertFalse(mapping.clean, family)
            self.assertEqual(mapping.kind, "manual", family)
            self.assertIsNone(mapping.preset_id)
            self.assertTrue(mapping.note)

    def test_recipe_preserves_burn_rate_and_matches_preset_ingredients(self):
        original_tabs = [dict(tab) for tab in BT_PROPS["tabs"]]
        original_density = BT_PROPS["density"]
        updated, mapping = apply_family_cea(BT_PROPS, "Blue Thunder")
        self.assertEqual(BT_PROPS["tabs"], original_tabs)
        self.assertNotIn("cea", BT_PROPS)
        self.assertEqual(updated["tabs"], original_tabs)
        self.assertEqual(updated["density"], original_density)
        self.assertTrue(updated["cea"]["useCea"])
        self.assertEqual(updated["cea"]["equilibrium"], "shifting")
        self.assertEqual(updated["cea"]["cstarEfficiency"], 1.0)
        self.assertEqual(mapping.preset_id, "at-blue-thunder")
        recipe = cea_recipe("at-blue-thunder")
        preset = next(item for item in PRESETS if item["id"] == "at-blue-thunder")
        self.assertEqual(recipe["ingredients"], [dict(item) for item in preset["ingredients"]])
        self.assertAlmostEqual(sum(item["weightPercent"] for item in recipe["ingredients"]), 100.0)

    def test_manual_family_does_not_attach_cea(self):
        updated, mapping = apply_family_cea(BT_PROPS, "Black Max")
        self.assertNotIn("cea", updated)
        self.assertEqual(mapping.kind, "manual")


class TestSpreadStats(unittest.TestCase):
    def test_sample_std_iqr_cv_and_ratio(self):
        stats = spread_stats([1, 2, 3, 4, 5])
        self.assertEqual(stats["n"], 5)
        self.assertAlmostEqual(stats["mean"], 3.0)
        self.assertAlmostEqual(stats["median"], 3.0)
        self.assertAlmostEqual(stats["std"], math.sqrt(2.5))
        self.assertAlmostEqual(stats["iqr"], 2.0)
        self.assertAlmostEqual(stats["cv"], math.sqrt(2.5) / 3.0)
        self.assertAlmostEqual(stats["min"], 1.0)
        self.assertAlmostEqual(stats["max"], 5.0)
        self.assertAlmostEqual(stats["ratio_max_min"], 5.0)

    def test_single_value_has_zero_spread(self):
        stats = spread_stats([4.0])
        self.assertEqual(stats["n"], 1)
        self.assertAlmostEqual(stats["std"], 0.0)
        self.assertAlmostEqual(stats["cv"], 0.0)
        self.assertAlmostEqual(stats["iqr"], 0.0)
        self.assertAlmostEqual(stats["ratio_max_min"], 1.0)

    def test_empty_and_non_finite_values_are_dropped(self):
        empty = spread_stats([])
        self.assertEqual(empty["n"], 0)
        self.assertTrue(math.isnan(empty["mean"]))
        skipped = spread_stats([1.0, float("nan"), None, float("inf"), 3.0])
        self.assertEqual(skipped["n"], 2)
        self.assertAlmostEqual(skipped["mean"], 2.0)

    def test_zero_minimum_ratio_is_infinite(self):
        stats = spread_stats([0.0, 2.0])
        self.assertTrue(math.isinf(stats["ratio_max_min"]))
        zeros = spread_stats([0.0, 0.0])
        self.assertAlmostEqual(zeros["cv"], 0.0)
        self.assertTrue(math.isnan(zeros["ratio_max_min"]))

    def test_spread_rows_pair_s_against_ke(self):
        rows = build_spread_rows(
            chemistry="cea",
            model="bartz",
            s_by_family=[1.0, 2.0, 3.0, 4.0],
            s_by_motor=[1.0, 1.0, 2.0, 4.0],
            ke_by_family=[1e-10, 2e-10, 3e-10, 4e-10],
            ke_by_motor=[1e-10, 2e-10, 4e-10],
        )
        self.assertEqual(
            [(row["quantity"], row["scope"], row["param"]) for row in rows],
            [
                ("S", "family", "erosion_scale"),
                ("S", "motor", "erosion_scale"),
                ("ke", "family", "erosion_coeff"),
                ("ke", "motor", "erosion_coeff"),
            ],
        )
        comparisons = paired_comparisons(rows)
        self.assertEqual([row["scope"] for row in comparisons], ["family", "motor"])
        family = comparisons[0]
        # Same shape scaled by 1e-10, so the CVs match and the ratio is 1.
        self.assertAlmostEqual(family["cv_s"], family["cv_ke"])
        self.assertAlmostEqual(family["cv_s_over_cv_ke"], 1.0)
        table = format_spread_table(rows)
        self.assertIn("max/min", table)
        self.assertIn("bartz", table)
        self.assertTrue(format_comparison_lines(comparisons))

    def test_constant_scale_rows_omit_s(self):
        rows = build_spread_rows(
            chemistry="legacy",
            model="constantScale",
            s_by_family=[],
            s_by_motor=[],
            ke_by_family=[1e-10, 3e-10],
            ke_by_motor=[1e-10],
            include_s=False,
        )
        self.assertTrue(all(row["quantity"] == "ke" for row in rows))
        self.assertEqual(paired_comparisons(rows), [])

    def test_markdown_mentions_definitions_and_warnings(self):
        spread = build_spread_rows(
            chemistry="cea",
            model="geisler",
            s_by_family=[1.0, 1.5],
            s_by_motor=[1.0, 2.0],
            ke_by_family=[1e-10, 4e-10],
            ke_by_motor=[1e-10, 4e-10],
        )
        text = render_summary_markdown(
            config={"chemistry": "cea", "models": "geisler", "n_motors": 2},
            mapping_rows=[
                {
                    "family": "Black Max",
                    "n_motors": 1,
                    "kind": "manual",
                    "preset_id": "",
                    "note": "No AeroTech CEA surrogate for Black Max.",
                }
            ],
            spread_rows=spread,
            comparisons=paired_comparisons(spread),
            family_fits=[
                {
                    "chemistry": "cea",
                    "model": "geisler",
                    "quantity": "S",
                    "family": "Blue Thunder",
                    "n_motors": 2,
                    "value": 1.25,
                    "mean_rmse": 0.1,
                },
                {
                    "chemistry": "cea",
                    "model": "geisler",
                    "quantity": "S",
                    "family": "Propellant X",
                    "n_motors": 1,
                    "value": 49.98,
                    "mean_rmse": 0.16,
                    "at_bound": "upper",
                },
            ],
            failures=["L1520T: boom"],
        )
        self.assertIn("erosion_scale", text)
        self.assertIn("erosion_coeff", text)
        self.assertIn("CV(S)/CV(ke)", text)
        self.assertIn("not a clean CEA preset", text)
        self.assertIn("L1520T: boom", text)
        self.assertIn("Blue Thunder", text)
        self.assertIn("Fits on a bound", text)
        self.assertIn("Propellant X", text)


class TestCliHelpers(unittest.TestCase):
    def test_s_and_ke_match_global_fit_parameter_names(self):
        self.assertEqual(PARAM_FOR_QUANTITY["S"], "erosion_scale")
        self.assertEqual(PARAM_FOR_QUANTITY["ke"], "erosion_coeff")
        for model in ALL_MODELS:
            self.assertIn(model, EROSION_MODELS)
            self.assertEqual(param_name(model), PARAM_FOR_QUANTITY[quantity_for_model(model)])
        for model in ("bartz", "evansNonmetal", "geisler", "evansMetal"):
            self.assertEqual(quantity_for_model(model), "S")
        self.assertEqual(quantity_for_model("constantScale"), "ke")

    def test_resolve_models_and_chemistries(self):
        self.assertEqual(
            resolve_models(DEFAULT_MODEL_TEXT, ALL_MODELS),
            ["bartz", "evansNonmetal", "geisler"],
        )
        self.assertEqual(resolve_models("all", ALL_MODELS), list(ALL_MODELS))
        self.assertEqual(resolve_models("bartz,bartz,geisler", ALL_MODELS), ["bartz", "geisler"])
        with self.assertRaises(ValueError):
            resolve_models("nope", ALL_MODELS)
        with self.assertRaises(ValueError):
            resolve_models("all,bartz", ALL_MODELS)
        self.assertEqual(resolve_chemistries(False, False), ["cea"])
        self.assertEqual(resolve_chemistries(True, False), ["legacy"])
        self.assertEqual(resolve_chemistries(False, True), ["cea", "legacy"])
        with self.assertRaises(ValueError):
            resolve_chemistries(True, True)

    def test_bound_hit_uses_global_fit_tolerance(self):
        self.assertEqual(bound_hit(49.98, (0.0, 50.0)), "upper")
        self.assertEqual(bound_hit(12.2, (0.0, 50.0)), "")
        self.assertEqual(bound_hit(0.0, (0.0, 5e-8)), "lower")
        self.assertEqual(bound_hit(1e-12, (0.0, 5e-8)), "lower")
        self.assertEqual(bound_hit(1.7e-9, (0.0, 5e-8)), "")

    def test_weights_bounds_jobs_and_family_filter(self):
        self.assertEqual(parse_weights("rmse=1,impulse=0.5"), {"rmse": 1.0, "impulse": 0.5})
        with self.assertRaises(ValueError):
            parse_weights("rmse")
        self.assertEqual(parse_bounds("0, 10"), (0.0, 10.0))
        self.assertIsNone(parse_bounds(None))
        with self.assertRaises(ValueError):
            parse_bounds("2,1")
        self.assertEqual(resolve_jobs(0, cpu_count=16), 4)
        self.assertEqual(resolve_jobs(0, cpu_count=2), 2)
        self.assertEqual(resolve_jobs(1, cpu_count=16), 1)
        with self.assertRaises(ValueError):
            resolve_jobs(-1)
        self.assertEqual(parse_family_list("Blue Thunder, Redline"), ["Blue Thunder", "Redline"])
        self.assertIsNone(parse_family_list(None))

        catalog = load_catalog(_CATALOG)
        enabled = select_motors(catalog)
        selected = filter_motors(enabled, families=["redline", "Blue Thunder"], limit=3)
        self.assertEqual(len(selected), 3)
        self.assertTrue(all(motor["prop_info"] in ("Blue Thunder", "Redline") for motor in selected))
        # Catalog order, not alphabetical: Blue Thunder is the first enabled motor.
        self.assertEqual(selected[0]["prop_info"], "Blue Thunder")
        self.assertEqual(filter_motors(enabled, families=["Blue Thunder"], limit=0), [])

    def test_parser_defaults_and_flags(self):
        parser = build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.models, "bartz,evansNonmetal,geisler")
        self.assertEqual(args.output_dir, DEFAULT_OUTPUT_DIR)
        self.assertFalse(args.no_cea)
        self.assertFalse(args.compare_baseline)
        self.assertEqual(args.maxiter, 25)
        self.assertEqual(args.timestep, 0.001)
        self.assertEqual(args.jobs, 0)
        self.assertIsNone(args.limit)
        self.assertTrue(args.catalog.endswith(os.path.join("erosion_fit", "motors.yaml")))

        flagged = parser.parse_args(
            ["--models", "all", "--no-cea", "--families", "Warp 9", "--limit", "2", "--jobs", "1"]
        )
        self.assertEqual(flagged.models, "all")
        self.assertTrue(flagged.no_cea)
        self.assertEqual(flagged.families, "Warp 9")
        self.assertEqual(flagged.limit, 2)
        self.assertEqual(flagged.jobs, 1)

    def test_write_csv_preserves_header_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "nested", "spread.csv")
            write_csv(path, [{"n": 2, "cv": 0.5, "mean": 1.25}], fieldnames=("n", "mean", "cv"))
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
        self.assertTrue(text.startswith("n,mean,cv\n"))
        self.assertIn("2,1.25,0.5", text)
