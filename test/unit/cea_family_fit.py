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
        self.assertIn("GSD", text)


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
        self.assertEqual(resolve_jobs(0, cpu_count=16), 16)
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
        self.assertFalse(args.family_only)
        self.assertFalse(args.no_resume)
        self.assertIsNone(args.ke_from)
        self.assertEqual(args.search, "log10")
        self.assertFalse(args.replot_only)
        self.assertFalse(args.skip_thrust_curves)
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


_USER_LOG = """\
[14/46] done cea constantScale ke motor I600R  erosion_coeff=4.998e-08  mean_rmse=0.0000  nfev=16  AT UPPER BOUND
[20/46] done cea constantScale ke motor J825R  erosion_coeff=4.998e-08  mean_rmse=0.0000  nfev=16  AT UPPER BOUND
[23/46] done cea constantScale ke motor K1275R  erosion_coeff=4.998e-08  mean_rmse=0.0000  nfev=16  AT UPPER BOUND
[45/46] done cea constantScale ke family Redline n=4  erosion_coeff=4.998e-08  mean_rmse=0.1435  nfev=16  AT UPPER BOUND
[1/46] done cea constantScale ke motor H220T  erosion_coeff=2.32e-10  mean_rmse=0.0595  nfev=16
[8/46] done cea constantScale ke family Blue Thunder n=8  erosion_coeff=7.1e-11  mean_rmse=0.0800  nfev=16
"""


class TestDegenerateObjective(unittest.TestCase):
    def test_empty_or_zero_sim_is_not_a_perfect_score(self):
        from erosion_fit.metrics import DEGENERATE_OBJECTIVE, score

        measured_t = [0.0, 0.1, 0.2, 0.3]
        measured_f = [0.0, 10.0, 8.0, 0.0]
        stats_meas = {"impulse": 1.5, "burn_time": 0.2, "peak": 10.0}
        stats_dead = {"impulse": 0.0, "burn_time": 0.0, "peak": 0.0}
        empty = score(stats_dead, stats_meas, measured_t, measured_f, [], [])
        zeros = score(stats_dead, stats_meas, measured_t, measured_f, [0.0, 1.0], [0.0, 0.0])
        for metrics in (empty, zeros):
            self.assertGreaterEqual(metrics["objective"], DEGENERATE_OBJECTIVE)
            self.assertGreater(metrics["rmse"], 0.0)
            self.assertNotEqual(metrics["rmse"], 0.0)
        matched = score(
            {"impulse": 1.5, "burn_time": 0.2, "peak": 10.0},
            stats_meas,
            measured_t,
            measured_f,
            measured_t,
            measured_f,
        )
        self.assertLess(matched["rmse"], 0.05)
        self.assertLess(matched["objective"], 1.0)


class TestKeImport(unittest.TestCase):
    def test_console_log_lines_and_redline_rejection(self):
        from erosion_fit.fit_checkpoint import load_ke_source, parse_ke_log, reject_saved_fit

        rows = parse_ke_log(_USER_LOG, source="run.log")
        by_name = {(row["scope"], row["name"]): row for row in rows}
        self.assertEqual(by_name[("motor", "I600R")]["value"], 4.998e-08)
        self.assertEqual(by_name[("motor", "I600R")]["rmse"], 0.0)
        self.assertEqual(by_name[("motor", "I600R")]["at_bound"], "upper")
        self.assertEqual(by_name[("motor", "I600R")]["chemistry"], "cea")
        self.assertEqual(by_name[("family", "Redline")]["n_motors"], 4)
        self.assertAlmostEqual(by_name[("family", "Redline")]["rmse"], 0.1435)
        self.assertAlmostEqual(by_name[("motor", "H220T")]["value"], 2.32e-10)
        self.assertAlmostEqual(by_name[("family", "Blue Thunder")]["value"], 7.1e-11)
        self.assertEqual(by_name[("family", "Blue Thunder")]["n_motors"], 8)

        bounds = (0.0, 5e-8)
        for name in ("I600R", "J825R", "K1275R"):
            reason = reject_saved_fit(by_name[("motor", name)], family="Redline", quantity="ke", bounds=bounds)
            self.assertIn("perfect fit", reason, name)
        family_reason = reject_saved_fit(
            by_name[("family", "Redline")], family="Redline", quantity="ke", bounds=bounds
        )
        self.assertIn("upper bound", family_reason)
        self.assertEqual(
            reject_saved_fit(by_name[("motor", "H220T")], family="Blue Thunder", quantity="ke", bounds=bounds),
            "",
        )
        self.assertEqual(
            reject_saved_fit(
                by_name[("family", "Blue Thunder")], family="Blue Thunder", quantity="ke", bounds=bounds
            ),
            "",
        )

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "console.log")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(_USER_LOG)
            loaded, notes = load_ke_source(path)
        self.assertEqual(len(loaded), 6)
        self.assertTrue(any("console log" in note for note in notes))

    def test_csv_sources_and_chemistry_warning(self):
        from erosion_fit.fit_checkpoint import chemistry_warning, load_ke_source

        with tempfile.TemporaryDirectory() as directory:
            per_motor = os.path.join(directory, "per_motor.csv")
            with open(per_motor, "w", encoding="utf-8") as handle:
                handle.write(
                    "chemistry,model,quantity,scope,family,designation,value,mean_rmse,at_bound\n"
                    "cea,constantScale,ke,motor,Blue Thunder,H220T,2.32e-10,0.0595,\n"
                    "cea,bartz,S,motor,Blue Thunder,H220T,0.8,0.09,\n"
                )
            per_family = os.path.join(directory, "per_family.csv")
            with open(per_family, "w", encoding="utf-8") as handle:
                handle.write(
                    "chemistry,model,quantity,scope,family,value,mean_rmse,n_motors\n"
                    "cea,constantScale,ke,family,Blue Thunder,7.1e-11,0.08,8\n"
                )
            summary = os.path.join(directory, "summary.csv")
            with open(summary, "w", encoding="utf-8") as handle:
                handle.write("designation,prop_info,erosion_coeff,rmse\nL1520T,Blue Thunder,1.5e-10,0.11\n")
            global_csv = os.path.join(directory, "global_per_motor.csv")
            with open(global_csv, "w", encoding="utf-8") as handle:
                handle.write(
                    "designation,model,erosion_coeff,rmse\n"
                    "K1103X,constantScale,1.7e-9,0.08\n"
                    "K1103X,bartz,0,0.09\n"
                )

            cea_rows, _notes = load_ke_source(per_motor)
            self.assertEqual([row["name"] for row in cea_rows], ["H220T"])
            self.assertEqual(cea_rows[0]["chemistry"], "cea")
            family_rows, _notes = load_ke_source(per_family)
            self.assertEqual(family_rows[0]["scope"], "family")
            self.assertEqual(family_rows[0]["name"], "Blue Thunder")
            legacy_rows, notes = load_ke_source(summary)
            self.assertEqual(legacy_rows[0]["chemistry"], "unknown")
            self.assertIn("legacy", notes[0])
            global_rows, _notes = load_ke_source(global_csv)
            self.assertEqual([row["name"] for row in global_rows], ["K1103X"])
            self.assertIn(
                "not the cea",
                chemistry_warning(legacy_rows, "cea").lower(),
            )
            self.assertEqual(chemistry_warning(cea_rows, "cea"), "")


class TestCheckpointResume(unittest.TestCase):
    def test_matching_settings_skip_and_bad_records_do_not(self):
        from erosion_fit.fit_checkpoint import (
            CheckpointStore,
            fit_key,
            reject_saved_fit,
            settings_hash,
            task_key,
            task_settings,
        )

        task = {
            "chemistry": "cea",
            "model": "constantScale",
            "quantity": "ke",
            "scope": "motor",
            "family": "Blue Thunder",
            "designation": "H220T",
            "motors": ["H220T"],
            "bounds": (0.0, 5e-8),
            "timestep": 0.001,
            "maxiter": 25,
            "weights": {"rmse": 1.0, "impulse": 0.5},
            "preset_id": "at-blue-thunder",
            "description": "cea constantScale ke motor H220T",
        }
        other = dict(task)
        other["maxiter"] = 8
        self.assertNotEqual(task_key(task), task_key(other))
        digest = settings_hash(task_settings(task))
        key = fit_key("cea", "constantScale", "motor", "H220T", digest)
        self.assertEqual(key, task_key(task))
        self.assertIn("|log10|", key)
        linear = dict(task)
        linear["search"] = "linear"
        self.assertNotEqual(task_key(task), task_key(linear))

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoints.jsonl")
            store = CheckpointStore(path, resume=True)
            store.append(
                {
                    "key": key,
                    "chemistry": "cea",
                    "model": "constantScale",
                    "quantity": "ke",
                    "scope": "motor",
                    "name": "H220T",
                    "family": "Blue Thunder",
                    "value": 2.32e-10,
                    "rmse": 0.0595,
                    "at_bound": "",
                }
            )
            reloaded = CheckpointStore(path, resume=True)
            saved = reloaded.get(task_key(task))
            self.assertIsNotNone(saved)
            self.assertEqual(
                reject_saved_fit(saved, family="Blue Thunder", quantity="ke", bounds=(0.0, 5e-8)),
                "",
            )
            fresh = CheckpointStore(path, resume=False)
            self.assertIsNone(fresh.get(key))

        bad = {"value": 4.998e-08, "rmse": 0.0, "at_bound": "upper", "family": "Redline"}
        self.assertTrue(reject_saved_fit(bad, family="Redline", quantity="ke", bounds=(0.0, 5e-8)))
        # The log10 ke interval is [1e-12, 5e-8]. The old pinned value is still
        # inside the historical absolute tolerance of that upper bound.
        self.assertTrue(
            reject_saved_fit(
                {"value": 4.998e-08, "rmse": 0.14, "at_bound": "", "family": "Redline"},
                family="Redline",
                quantity="ke",
                bounds=(1e-12, 5e-8),
            )
        )


class TestLogSearchAndSpread(unittest.TestCase):
    def test_default_bounds_are_positive_and_model_specific(self):
        from erosion_fit.global_fit import default_bounds, resolve_search_bounds

        self.assertEqual(default_bounds("constantScale"), (1e-12, 5e-8))
        self.assertEqual(default_bounds("bartz"), (1e-3, 100.0))
        self.assertEqual(default_bounds("evansNonmetal"), (1e-2, 1000.0))
        self.assertEqual(default_bounds("geisler"), (1e-2, 1000.0))
        self.assertEqual(default_bounds("evansMetal"), (1e-2, 1000.0))
        # A legacy (0, 50) override cannot be a log10 endpoint. The continuous
        # search starts at the model floor and 0 stays a separate candidate.
        self.assertEqual(resolve_search_bounds("geisler", (0.0, 50.0), "log10"), (1e-2, 50.0))
        self.assertEqual(resolve_search_bounds("geisler", (1e-2, 1000.0), "linear"), (1e-2, 1000.0))

    def test_log_search_finds_an_interior_minimum_and_can_pick_zero(self):
        from erosion_fit.global_fit import minimize_on_scale

        def bowl(value):
            if value <= 0.0:
                return 10.0
            return (math.log10(value) - 1.0) ** 2

        solved = minimize_on_scale(bowl, (1e-2, 1000.0), search="log10", maxiter=40, model="geisler")
        self.assertFalse(solved["picked_zero"])
        self.assertAlmostEqual(solved["value"], 10.0, delta=0.05)
        self.assertEqual(solved["search_bounds"], (1e-2, 1000.0))

        def prefer_zero(value):
            return 0.0 if value == 0.0 else 1.0

        solved = minimize_on_scale(prefer_zero, (1e-2, 1000.0), search="log10", maxiter=20, model="geisler")
        self.assertTrue(solved["picked_zero"])
        self.assertEqual(solved["value"], 0.0)

    def test_near_bound_band_and_zero_is_not_a_pin(self):
        from erosion_fit.cea_families import bound_proximity

        bounds = (1e-2, 1000.0)
        self.assertEqual(bound_proximity(1000.0, bounds, search="log10"), "upper")
        self.assertEqual(bound_proximity(900.0, bounds, search="log10"), "near_upper")
        self.assertEqual(bound_proximity(50.0, bounds, search="log10"), "")
        self.assertEqual(bound_proximity(0.0105, bounds, search="log10"), "near_lower")
        self.assertEqual(bound_proximity(1e-2, bounds, search="log10"), "lower")
        self.assertEqual(bound_proximity(0.0, bounds, search="log10"), "")

    def test_gsd_and_ex_bound_columns(self):
        from erosion_fit.cea_families import spread_stats

        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        stats = spread_stats(values)
        logs = [math.log(value) for value in values]
        mean = sum(logs) / len(logs)
        var = sum((item - mean) ** 2 for item in logs) / (len(logs) - 1)
        self.assertAlmostEqual(stats["gsd"], math.exp(math.sqrt(var)))
        self.assertAlmostEqual(spread_stats([4.0])["gsd"], 1.0)
        self.assertTrue(math.isnan(spread_stats([])["gsd"]))

        rows = build_spread_rows(
            chemistry="cea",
            model="geisler",
            s_by_family=[1.0, 2.0, 1000.0],
            s_by_motor=[1.0, 2.0],
            ke_by_family=[1e-10, 2e-10],
            ke_by_motor=[1e-10],
            s_family_pinned=[False, False, True],
        )
        family = rows[0]
        self.assertEqual(family["n"], 3)
        self.assertEqual(family["n_ex_bound"], 2)
        self.assertAlmostEqual(family["ratio_ex_bound"], 2.0)
        self.assertGreater(family["gsd"], 1.0)
        text = render_summary_markdown(
            config={"search": "log10"},
            mapping_rows=[],
            spread_rows=rows,
            comparisons=paired_comparisons(rows),
            family_fits=[
                {
                    "chemistry": "cea",
                    "model": "geisler",
                    "quantity": "S",
                    "family": "Propellant X",
                    "n_motors": 1,
                    "value": 900.0,
                    "mean_rmse": 0.2,
                    "at_bound": "",
                    "near_bound": "upper",
                }
            ],
            failures=[],
            motor_fits=[
                {
                    "chemistry": "cea",
                    "model": "geisler",
                    "quantity": "S",
                    "scope": "motor",
                    "family": "Propellant X",
                    "designation": "M2050X-P",
                    "n_motors": 1,
                    "value": 1000.0,
                    "mean_rmse": 0.2,
                    "at_bound": "upper",
                }
            ],
        )
        self.assertIn("Fits near a bound", text)
        self.assertIn("M2050X-P", text)
        self.assertIn("GSD", text)

    def test_checkpoint_jsonl_ke_import_skips_s_and_rejects_redline(self):
        from erosion_fit.fit_checkpoint import load_ke_source, reject_saved_fit

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoints.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(
                    '{"key":"old","chemistry":"cea","model":"geisler","quantity":"S",'
                    '"scope":"motor","name":"M2050X-P","value":50,"rmse":0.82,"at_bound":"upper"}\n'
                )
                handle.write(
                    '{"key":"ke","chemistry":"cea","model":"constantScale","quantity":"ke",'
                    '"scope":"motor","name":"H220T","family":"Blue Thunder","value":2.32e-10,'
                    '"rmse":0.0595,"at_bound":""}\n'
                )
                handle.write(
                    '{"key":"bad","chemistry":"cea","model":"constantScale","quantity":"ke",'
                    '"scope":"family","name":"Redline","family":"Redline","value":4.998e-08,'
                    '"rmse":0.1435,"at_bound":"upper"}\n'
                )
            rows, notes = load_ke_source(directory)
        names = {(row["scope"], row["name"]) for row in rows}
        self.assertIn(("motor", "H220T"), names)
        self.assertIn(("family", "Redline"), names)
        self.assertNotIn(("motor", "M2050X-P"), names)
        self.assertTrue(any("checkpoint" in note for note in notes))
        redline = next(row for row in rows if row["name"] == "Redline")
        self.assertIn("upper bound", reject_saved_fit(redline, family="Redline", quantity="ke", bounds=(1e-12, 5e-8)))


class TestDiagnosticFigures(unittest.TestCase):
    def _write_tables(self, directory):
        motor = os.path.join(directory, "per_motor.csv")
        family = os.path.join(directory, "per_family.csv")
        header = (
            "chemistry,model,quantity,scope,family,designation,value,mean_rmse,"
            "at_bound,near_bound,bound_lo,bound_hi,search\n"
        )
        with open(motor, "w", encoding="utf-8") as handle:
            handle.write(header)
            handle.write("cea,constantScale,ke,motor,Blue Thunder,H220T,2.3e-10,0.06,,,1e-12,5e-8,log10\n")
            handle.write("cea,constantScale,ke,motor,Propellant X,M2050X-P,1.2e-9,0.11,,,1e-12,5e-8,log10\n")
            handle.write("cea,bartz,S,motor,Blue Thunder,H220T,1.4,0.07,,,1e-3,100,log10\n")
            handle.write("cea,bartz,S,motor,Propellant X,M2050X-P,12,0.15,,,1e-3,100,log10\n")
            handle.write("cea,evansNonmetal,S,motor,Blue Thunder,H220T,40,0.08,,,1e-2,1000,log10\n")
            handle.write("cea,evansNonmetal,S,motor,Propellant X,M2050X-P,900,0.22,,upper,1e-2,1000,log10\n")
            handle.write("cea,geisler,S,motor,Blue Thunder,H220T,0,0.09,lower,,1e-2,1000,log10\n")
            handle.write("cea,geisler,S,motor,Propellant X,M2050X-P,220,0.18,,,1e-2,1000,log10\n")
        with open(family, "w", encoding="utf-8") as handle:
            handle.write(header)
            handle.write("cea,constantScale,ke,family,Blue Thunder,,7e-11,0.08,,,1e-12,5e-8,log10\n")
            handle.write("cea,constantScale,ke,family,Propellant X,,8e-10,0.16,,,1e-12,5e-8,log10\n")
            handle.write("cea,bartz,S,family,Blue Thunder,,1.6,0.08,,,1e-3,100,log10\n")
            handle.write("cea,bartz,S,family,Propellant X,,9,0.16,,,1e-3,100,log10\n")
            handle.write("cea,evansNonmetal,S,family,Blue Thunder,,35,0.09,,,1e-2,1000,log10\n")
            handle.write("cea,evansNonmetal,S,family,Propellant X,,1000,0.40,upper,,1e-2,1000,log10\n")
            handle.write("cea,geisler,S,family,Blue Thunder,,18,0.10,,,1e-2,1000,log10\n")
            handle.write("cea,geisler,S,family,Propellant X,,240,0.19,,,1e-2,1000,log10\n")

    def test_summary_and_thrust_figures_from_saved_rows(self):
        import warnings

        from erosion_fit.family_plotting import plot_family_sheet, plot_motor_thrust, write_summary_figures

        with tempfile.TemporaryDirectory() as directory:
            self._write_tables(directory)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                paths = write_summary_figures(directory)
                t = [0.0, 0.2, 0.5, 1.0, 1.4]
                measured = [0.0, 400.0, 900.0, 700.0, 0.0]
                curves = [
                    {
                        "kind": "baseline",
                        "model": "constantScale",
                        "value": 0.0,
                        "ok": True,
                        "rmse": 0.2,
                        "t": t,
                        "f": [0.0, 300.0, 700.0, 500.0, 0.0],
                    },
                    {
                        "kind": "fit",
                        "model": "geisler",
                        "value": 220.0,
                        "source": "motor",
                        "ok": True,
                        "rmse": 0.08,
                        "t": t,
                        "f": [0.0, 390.0, 880.0, 690.0, 0.0],
                    },
                ]
                motor_path = os.path.join(directory, "M2050X-P.png")
                sheet_path = os.path.join(directory, "propellant_x.png")
                plot_motor_thrust(
                    motor_path,
                    designation="M2050X-P",
                    family="Propellant X",
                    t_meas=t,
                    f_meas=measured,
                    curves=curves,
                )
                plot_family_sheet(
                    sheet_path,
                    family="Propellant X",
                    motors=[
                        {"designation": "M2050X-P", "t_meas": t, "f_meas": measured, "curves": curves},
                        {"designation": "K1103X", "t_meas": t, "f_meas": measured, "curves": curves},
                    ],
                )
            user_warnings = [item for item in caught if issubclass(item.category, UserWarning)]
            self.assertEqual(user_warnings, [], [str(item.message) for item in user_warnings])
            self.assertEqual(len(paths), 3)
            for path in paths + [motor_path, sheet_path]:
                self.assertTrue(os.path.isfile(path), path)
                with open(path, "rb") as handle:
                    self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")
                    handle.seek(0, os.SEEK_END)
                    self.assertGreater(handle.tell(), 5000)
