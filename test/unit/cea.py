"""NASA CEA propellant integration.

The numerical checks need the ``cea`` package. The GUI checks need PyQt and
are skipped when the offscreen platform cannot start. Legacy propellants never
enter the CEA path, and those assertions do not call CEA.
"""

import math
import os
import unittest
import warnings

import numpy as np
import yaml

import motorlib.cea as cea_mod
import motorlib.erosion as er
import motorlib.grains
import motorlib.motor
import motorlib.propellant

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_MANUAL = {
    "name": "Manual",
    "density": 1680.0,
    "tabs": [{
        "minPressure": 0.0,
        "maxPressure": 1.4e7,
        "a": 4.2e-5,
        "n": 0.32,
        "k": 1.24,
        "t": 2700.0,
        "m": 24.1,
    }],
}


def _recipe(preset_id, **overrides):
    preset = next(item for item in cea_mod.PRESETS if item["id"] == preset_id)
    block = {
        "useCea": True,
        "equilibrium": "shifting",
        "initialTemperature": cea_mod.DEFAULT_T0,
        "cstarEfficiency": 1.0,
        "ingredients": [dict(item) for item in preset["ingredients"]],
    }
    block.update(overrides)
    return block


def _propellant(cea_block=None, manual=None):
    props = dict(manual or _MANUAL)
    props["tabs"] = [dict(tab) for tab in props["tabs"]]
    if cea_block is not None:
        props["cea"] = cea_block
    return motorlib.propellant.Propellant(props)


def _rel(left, right):
    return abs(left - right) / max(abs(right), 1e-12)


def _end_burner(propellant, enable_cea=True):
    motor = motorlib.motor.Motor()
    motor.config.setProperties({"timestep": 0.02, "ambPressure": 101325, "enableNasaCea": enable_cea})
    grain = motorlib.grains.EndBurningGrain()
    grain.setProperties({"diameter": 0.075, "length": 0.04})
    motor.grains.append(grain)
    motor.nozzle.setProperties({
        "throat": 0.010,
        "exit": 0.022,
        "efficiency": 0.92,
        "divAngle": 12,
        "convAngle": 35,
        "throatLength": 0.003,
        "erosionModel": "constantScale",
        "erosionCoeff": 0.0,
    })
    motor.propellant = propellant
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = motor.runSimulation()
    return result


class TestCeaCatalog(unittest.TestCase):
    def test_missing_package_message_is_friendly(self):
        saved = cea_mod._CEA_IMPORT
        cea_mod._CEA_IMPORT = False
        try:
            self.assertFalse(cea_mod.cea_available())
            message = cea_mod.availability_message()
        finally:
            cea_mod._CEA_IMPORT = saved
        self.assertIn("pip install cea", message)
        self.assertIn("manual", message.lower())
        if saved:
            self.assertTrue(cea_mod.cea_available())

    def test_presets_normalize_and_include_labeled_surrogates(self):
        standard = _recipe("apcp-70-14-16")
        normalized = cea_mod.normalize_ingredients(standard["ingredients"])
        self.assertAlmostEqual(sum(item["weight"] for item in normalized), 1.0)
        self.assertAlmostEqual(cea_mod.theoretical_density(standard["ingredients"]), 1753.0, delta=15.0)
        labels = [preset["label"] for preset in cea_mod.PRESETS]
        self.assertIn("KNO3/Sucrose 65/35", labels)
        self.assertIn("KNO3/Sorbitol 65/35", labels)
        surrogates = [preset for preset in cea_mod.PRESETS if preset.get("surrogate")]
        self.assertGreaterEqual(len(surrogates), 9)
        self.assertTrue(all("SDS surrogate" in preset["label"] for preset in surrogates))
        self.assertIn("proprietary", surrogates[0]["notes"].lower())

    def test_usable_gamma_falls_back_when_equilibrium_exponent_is_not_physical(self):
        value, source = cea_mod.usable_gamma(1.21, 1.19)
        self.assertEqual(source, "equilibrium")
        self.assertAlmostEqual(value, 1.21)
        value, source = cea_mod.usable_gamma(0.989, 1.192)
        self.assertEqual(source, "frozen")
        self.assertAlmostEqual(value, 1.192)
        value, source = cea_mod.usable_gamma(float("nan"), 0.5)
        self.assertEqual(source, "floor")
        self.assertGreater(value, 1.0)

    def test_custom_formula_parser(self):
        formula = cea_mod.parse_formula("C=7.075 H=10.65 O=0.223 N=0.063")
        self.assertAlmostEqual(formula["C"], 7.075)
        self.assertEqual(cea_mod.parse_formula("BA=1 N=2 O=6")["BA"], 1.0)


class TestCeaEquilibrium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not cea_mod.cea_available():
            raise unittest.SkipTest("cea package is not installed")

    def test_apcp_textbook_point(self):
        row = cea_mod.evaluate(_recipe("apcp-70-14-16"), cea_mod.P_REF_PA)
        self.assertAlmostEqual(row["tc"], 3398.0, delta=15.0)
        self.assertAlmostEqual(row["cstar"], 1590.0, delta=15.0)
        self.assertGreater(row["gamma"], 1.05)
        self.assertLess(row["gamma"], 1.30)
        self.assertGreater(row["molarMass"], 20.0)
        self.assertLess(row["molarMass"], 32.0)
        self.assertGreater(row["condensedMassFraction"], 0.2)

    def test_knsu_temperature(self):
        row = cea_mod.evaluate(_recipe("knsu-65-35"), cea_mod.P_REF_PA)
        self.assertAlmostEqual(row["tc"], 1720.0, delta=40.0)
        self.assertGreater(row["cstar"], 800.0)
        # K2CO3 and other condensed potassium salts are a large part of the stream.
        self.assertGreater(row["condensedMassFraction"], 0.2)
        self.assertLess(row["condensedMassFraction"], 0.8)

    def test_redline_shifting_gamma_stays_above_one(self):
        # Above ~6 MPa the Redline surrogate sits on the MgO melt line (Tc pinned
        # at 3100 K) and CEA's equilibrium isentropic exponent falls below 1.
        # Nozzle algebra uses the frozen cp/cv there, and the table says so.
        cea_mod.clear_cache()
        recipe = _recipe("at-redline")
        table = cea_mod.build_pressure_table(recipe)
        self.assertGreater(float(table.columns["gamma"].min()), 1.0)
        row = table.interpolate(cea_mod.P_REF_PA)
        self.assertGreater(row["gamma"], 1.05)
        self.assertLess(row["gamma"], 1.30)
        self.assertLess(row["gammaEquilibrium"], 1.0)
        self.assertTrue(any("not greater than 1" in note for note in table.warnings))
        self.assertTrue(any("cp/cv" in note for note in table.warnings))
        preview = cea_mod.format_preview(cea_mod.evaluate(recipe, cea_mod.P_REF_PA))
        self.assertIn("Warning:", preview)

    def test_blue_thunder_surrogate_matches_reference_sweep(self):
        # Chamber gas-phase X_H2O at 1000 psi from the verified family sweep.
        row = cea_mod.evaluate(_recipe("at-blue-thunder"), cea_mod.P_REF_PA)
        self.assertAlmostEqual(row["xH2O"], 0.26902, delta=0.01)
        self.assertAlmostEqual(row["mu"], 7.53e-5, delta=1.5e-5)
        self.assertGreater(row["pr"], 0.4)
        self.assertLess(row["pr"], 0.9)

    def test_frozen_differs_from_shifting(self):
        ingredients = [
            {"key": "AP", "weightPercent": 80.0},
            {"key": "HTPB", "weightPercent": 20.0},
        ]
        shifting = cea_mod.evaluate({"ingredients": ingredients, "equilibrium": "shifting"}, cea_mod.P_REF_PA)
        frozen = cea_mod.evaluate({"ingredients": ingredients, "equilibrium": "frozen"}, cea_mod.P_REF_PA)
        self.assertGreater(shifting["cstar"], frozen["cstar"] + 1.0)
        self.assertAlmostEqual(shifting["tc"], frozen["tc"], delta=1.0)

    def test_initial_temperature_is_passed_through(self):
        cold = cea_mod.evaluate(_recipe("apcp-70-14-16", initialTemperature=298.15), cea_mod.P_REF_PA)
        warm = cea_mod.evaluate(_recipe("apcp-70-14-16", initialTemperature=350.0), cea_mod.P_REF_PA)
        self.assertGreater(warm["tc"], cold["tc"])
        self.assertLess(warm["tc"] - cold["tc"], 40.0)

    def test_pressure_table_matches_direct_cea(self):
        recipe = _recipe("apcp-70-14-16")
        table = cea_mod.build_pressure_table(recipe)
        grid = table.pressures
        probe = math.sqrt(float(grid[3]) * float(grid[4]))
        approx = table.interpolate(probe)
        direct = cea_mod.solve_at_pressure(recipe, probe)
        for key in ("tc", "gamma", "molarMass", "cstar", "xH2O"):
            self.assertLess(_rel(approx[key], direct[key]), 0.005, key)
        # A node of the table is the direct solution, not an interpolation.
        node = float(grid[4])
        at_node = table.interpolate(node)
        direct_node = cea_mod.solve_at_pressure(recipe, node)
        self.assertAlmostEqual(at_node["tc"], direct_node["tc"], delta=0.05)
        again = cea_mod.build_pressure_table(recipe)
        self.assertIs(again, table)

    def test_cstar_efficiency_scales_delivered_cstar(self):
        ideal = cea_mod.evaluate(_recipe("apcp-70-14-16"), cea_mod.P_REF_PA)
        scaled = cea_mod.evaluate(_recipe("apcp-70-14-16", cstarEfficiency=0.95), cea_mod.P_REF_PA)
        self.assertAlmostEqual(scaled["cstar"] / ideal["cstar"], 0.95, places=6)


class TestCeaPropellantIntegration(unittest.TestCase):
    def test_legacy_properties_round_trip_without_cea_key(self):
        propellant = _propellant()
        stored = propellant.getProperties()
        self.assertEqual(stored["tabs"], _MANUAL["tabs"])
        self.assertNotIn("cea", stored)
        self.assertAlmostEqual(stored["sigmaP"], 0.002)
        self.assertAlmostEqual(stored["burnRateReferenceTemp"], 298.15)
        again = motorlib.propellant.Propellant(yaml.safe_load(yaml.safe_dump(stored)))
        self.assertEqual(again.getProperties(), stored)
        self.assertFalse(again.ceaRequested())
        self.assertEqual(again.getCombustionProperties(1.0e6), (4.2e-5, 0.32, 1.24, 2700.0, 24.1))

    def test_cea_block_round_trips_through_yaml_and_motor(self):
        block = _recipe("knsu-65-35")
        propellant = _propellant(block)
        propellant.setProperties({"density": 1800.0})
        self.assertIsNotNone(propellant.cea)
        stored = propellant.getProperties()
        loaded = motorlib.propellant.Propellant(yaml.safe_load(yaml.safe_dump(stored)))
        self.assertEqual(loaded.cea["equilibrium"], "shifting")
        self.assertEqual(loaded.cea["ingredients"][0]["key"], "KNO3")
        self.assertTrue(loaded.ceaRequested())
        motor = motorlib.motor.Motor()
        motor.propellant = loaded
        motor.config.setProperty("enableNasaCea", False)
        cloned = motorlib.motor.Motor(motor.getDict())
        self.assertFalse(cloned.config.getProperty("enableNasaCea"))
        self.assertEqual(cloned.propellant.cea["ingredients"], loaded.cea["ingredients"])
        propellant.setProperties({"cea": None})
        self.assertIsNone(propellant.cea)
        self.assertNotIn("cea", propellant.getProperties())

    def test_old_motor_config_keeps_cea_enabled_by_default(self):
        motor = motorlib.motor.Motor()
        stored = motor.getDict()
        del stored["config"]["enableNasaCea"]
        loaded = motorlib.motor.Motor(stored)
        self.assertTrue(loaded.config.getProperty("enableNasaCea"))

    def test_cea_off_matches_manual_simulation_bit_for_bit(self):
        baseline = _end_burner(_propellant(), enable_cea=True)
        inactive = _end_burner(_propellant(_recipe("apcp-70-14-16", useCea=False)), enable_cea=True)
        suppressed = _end_burner(_propellant(_recipe("apcp-70-14-16")), enable_cea=False)
        base_p = baseline.channels["pressure"].getData()
        base_f = baseline.channels["force"].getData()
        self.assertTrue(baseline.success)
        self.assertEqual(len(base_p), 805)
        self.assertAlmostEqual(max(base_p), 345617.17561747064, places=6)
        self.assertAlmostEqual(float(max(base_f)), 5.199213288527452, places=6)
        for other in (inactive, suppressed):
            self.assertEqual(other.channels["pressure"].getData(), base_p)
            self.assertEqual(other.channels["force"].getData(), base_f)
            self.assertEqual(other.channels["time"].getData(), baseline.channels["time"].getData())

    @unittest.skipUnless(cea_mod.cea_available(), "cea package is not installed")
    def test_cea_on_drives_pressure_varying_thermo_and_erosion(self):
        propellant = _propellant(_recipe("apcp-70-14-16"))
        low = propellant.getCombustionProperties(1.0e6)
        high = propellant.getCombustionProperties(10.0e6)
        self.assertEqual(low[0], 4.2e-5)
        self.assertEqual(low[1], 0.32)
        self.assertGreater(high[3], low[3] + 20.0)  # Tc rises with pressure
        self.assertNotAlmostEqual(low[2], 1.24, places=2)  # gamma is CEA's, not the manual tab
        self.assertAlmostEqual(propellant.getCStar(cea_mod.P_REF_PA), 1590.0, delta=15.0)
        with cea_mod.cea_simulation_scope(True):
            self.assertEqual(propellant.getCombustionProperties(1.0e6), (4.2e-5, 0.32, 1.24, 2700.0, 24.1))
        state = propellant.getCeaErosionState(cea_mod.P_REF_PA)
        for key in ("xH2O", "yH2O", "yOH", "mu", "pr", "cp", "tc"):
            self.assertGreater(state[key], 0.0)
            self.assertTrue(math.isfinite(state[key]))
        common = dict(throat_d=0.018, cstar=state["cstar"], gamma=state["gamma"],
                      temp_k=state["tc"], molar_mass_g=state["molarMass"], nozzle_density=1900.0)
        for model in (er.MODEL_GEISLER, er.MODEL_BARTZ, er.MODEL_EVANS_NONMETAL, er.MODEL_EVANS_METAL):
            rate = er.calc_radial_erosion_rate(
                model, cea_mod.P_REF_PA,
                oxidizer_fraction=state["xH2O"], oh_fraction=state["yOH"],
                water_mass_fraction=state["yH2O"], mu=state["mu"], pr=state["pr"], cp=state["cp"],
                **common,
            )
            self.assertGreater(rate, 0.0)
            self.assertTrue(math.isfinite(rate))
        # Evans uses Y_H2O when CEA provides it, and the manual mole-fraction slot otherwise.
        manual = er.calc_radial_erosion_rate(
            er.MODEL_EVANS_NONMETAL, cea_mod.P_REF_PA, oxidizer_fraction=0.40, oh_fraction=0.02, **common,
        )
        with_mass = er.calc_radial_erosion_rate(
            er.MODEL_EVANS_NONMETAL, cea_mod.P_REF_PA,
            oxidizer_fraction=0.40, oh_fraction=0.02, water_mass_fraction=state["yH2O"], **common,
        )
        self.assertNotAlmostEqual(manual, with_mass, places=8)
        approximate = er.calc_radial_erosion_rate(er.MODEL_BARTZ, cea_mod.P_REF_PA, oxidizer_fraction=0.40, **common)
        from_cea = er.calc_radial_erosion_rate(
            er.MODEL_BARTZ, cea_mod.P_REF_PA,
            oxidizer_fraction=state["xH2O"], mu=state["mu"], pr=state["pr"], cp=state["cp"], **common,
        )
        self.assertNotAlmostEqual(approximate, from_cea, places=8)
        result = _end_burner(propellant, enable_cea=True)
        self.assertTrue(result.success)
        self.assertGreater(max(result.channels["pressure"].getData()), 1.0e5)
        self.assertNotAlmostEqual(max(result.channels["pressure"].getData()), 345617.17561747064, places=0)


def _qt_ready():
    try:
        from PyQt6.QtWidgets import QApplication
    except Exception:
        return False
    try:
        return (QApplication.instance() or QApplication([])) is not None
    except Exception:
        return False


@unittest.skipUnless(_qt_ready(), "PyQt offscreen platform is not available")
@unittest.skipUnless(cea_mod.cea_available(), "cea package is not installed")
class TestCeaPropellantEditor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_editor_switches_modes_runs_cea_and_simulates(self):
        from PyQt6.QtWidgets import QApplication, QWidget

        from uilib.defaults import DEFAULT_PREFERENCES
        from uilib.preferencesManager import Preferences
        from uilib.widgets.propellantEditor import PropellantEditor

        host = QWidget()
        editor = PropellantEditor(host)
        if editor.parent() is not None:
            editor.parent().show()
        host.show()
        editor.show()
        editor.setPreferences(Preferences(DEFAULT_PREFERENCES))
        propellant = _propellant()
        propellant.setProperty("name", "CEA GUI")
        editor.loadProperties(propellant)
        QApplication.processEvents()
        self.assertFalse(editor._cea_mode)
        self.assertFalse(editor.ceaPanel.isVisible())
        manual = editor.getProperties()
        self.assertNotIn("cea", manual)

        editor.useCeaButton.click()
        QApplication.processEvents()
        self.assertTrue(editor._cea_mode)
        self.assertTrue(editor.ceaPanel.isVisible())
        editor.ceaPanel.preset.setCurrentIndex(1)
        editor.ceaPanel.runButton.click()
        QApplication.processEvents()
        preview = editor.ceaPanel.preview.text()
        self.assertIn("Tc", preview)
        self.assertIn("339", preview)

        editor.manualButton.click()
        QApplication.processEvents()
        self.assertFalse(editor._cea_mode)
        self.assertFalse(editor.ceaPanel.isVisible())
        reverted = editor.getProperties()
        self.assertFalse(reverted["cea"]["useCea"])
        self.assertEqual(reverted["cea"]["ingredients"][0]["key"], "AP")
        self.assertEqual(reverted["tabs"][0]["k"], 1.24)

        editor.useCeaButton.click()
        QApplication.processEvents()
        saved = editor.getProperties()
        self.assertTrue(saved["cea"]["useCea"])
        live = motorlib.propellant.Propellant(saved)
        result = _end_burner(live, enable_cea=True)
        self.assertTrue(result.success)
        self.assertGreater(max(result.channels["pressure"].getData()), 1.0e5)
        self.assertFalse(any(alert.level.name == "ERROR" for alert in result.alerts))


def _card(key):
    return cea_mod.INGREDIENTS[key]


class TestAddedIngredients(unittest.TestCase):
    def test_catalog_cards(self):
        labels = [spec.label for spec in cea_mod.INGREDIENTS.values()]
        self.assertEqual(len(labels), len(set(labels)))
        for key, label in (
            ("AP200", "AP (200 µm)"),
            ("AP90", "AP (90 µm)"),
            ("ERAPOL", "Erapol CC5/65"),
            ("CASTOR", "Castor oil"),
            ("DOA", "DOA"),
            ("MDI", "MDI"),
            ("IPDI", "IPDI"),
            ("CUCR2O4", "CuCr2O4"),
        ):
            self.assertEqual(_card(key).label, label)
            self.assertEqual(_card(key).key, key)

        for key in ("AP200", "AP90"):
            spec = _card(key)
            self.assertEqual(spec.cea_name, "NH4CLO4(I)")
            self.assertEqual(spec.cea_name, _card("AP").cea_name)
            self.assertAlmostEqual(spec.density, 1.95)
            self.assertAlmostEqual(spec.density, _card("AP").density)
            self.assertIsNone(spec.formula)
            self.assertIsNone(spec.enthalpy)

        self._assert_custom(
            "ERAPOL",
            {"C": 5.459, "H": 10.104, "O": 1.385, "N": 0.149},
            100.00, -293.0, 1.10,
        )
        self._assert_custom(
            "CASTOR",
            {"C": 57.0, "H": 104.0, "O": 9.0},
            933.45, -2569.0, 0.961,
        )
        self._assert_custom("DOA", {"C": 22.0, "H": 42.0, "O": 4.0}, 370.57, -1357.0, 0.927)
        self._assert_custom(
            "MDI",
            {"C": 15.0, "H": 10.0, "N": 2.0, "O": 2.0},
            250.25, -101.0, 1.23,
        )
        self._assert_custom(
            "IPDI",
            {"C": 12.0, "H": 18.0, "N": 2.0, "O": 2.0},
            222.28, -365.0, 1.062,
        )
        self._assert_custom("CUCR2O4", {"CU": 1.0, "CR": 2.0, "O": 4.0}, 231.54, -1285.0, 5.40)
        # Sr(NO3)2 must be sent as SR. Mixed-case Sr is omitted from the element balance.
        self.assertEqual(_card("SRN").formula_dict(), {"SR": 1.0, "N": 2.0, "O": 6.0})

    def _assert_custom(self, key, formula, molecular_weight, enthalpy, density):
        spec = _card(key)
        self.assertIsNone(spec.cea_name)
        self.assertEqual(spec.formula_dict(), formula)
        self.assertEqual(spec.enthalpy_units, "kJ/mol")
        self.assertAlmostEqual(spec.molecular_weight, molecular_weight)
        self.assertAlmostEqual(spec.enthalpy, enthalpy)
        self.assertAlmostEqual(spec.density, density)
        self.assertAlmostEqual(cea_mod.formula_weight(formula), molecular_weight, delta=0.05)

    def test_mixed_case_symbols_become_cea_symbols(self):
        parsed = cea_mod.parse_formula("Cu=1 Cr=2 O=4 Sr=1 Al=1 Cl=1")
        self.assertEqual(parsed, {"CU": 1.0, "CR": 2.0, "O": 4.0, "SR": 1.0, "AL": 1.0, "CL": 1.0})
        self.assertAlmostEqual(cea_mod.formula_weight({"Cu": 1, "Cr": 2, "O": 4}), 231.5342, delta=0.001)
        self.assertAlmostEqual(
            cea_mod.theoretical_density([
                {"key": "AP200", "weightPercent": 49.0},
                {"key": "AP90", "weightPercent": 21.0},
                {"key": "ERAPOL", "weightPercent": 12.0},
                {"key": "CASTOR", "weightPercent": 3.0},
                {"key": "AL", "weightPercent": 15.0},
            ]),
            1802.33,
            delta=0.1,
        )

    def test_bimodal_ap_collapses_to_one_library_reactant(self):
        items = cea_mod.normalize_ingredients([
            {"key": "AP90", "weightPercent": 20.0},
            {"key": "AP200", "weightPercent": 30.0},
            {"key": "AP", "weightPercent": 20.0},
            {"key": "AL", "weightPercent": 30.0},
        ])
        merged, species = cea_mod._mixture_reactants(None, items)
        self.assertEqual(species, ["NH4CLO4(I)", "AL(cr)"])
        self.assertEqual(merged[0]["key"], "AP90")
        self.assertAlmostEqual(merged[0]["weight"], 0.70)
        self.assertAlmostEqual(sum(item["weight"] for item in merged), 1.0)

        custom = cea_mod.normalize_ingredients([
            {"key": "AP200", "weightPercent": 50.0},
            {"key": "custom", "weightPercent": 25.0, "custom": {
                "name": "NH4CLO4(I)",
                "formula": {"N": 1, "H": 4, "CL": 1, "O": 4},
                "enthalpy": -295.0,
                "density": 1.95,
            }},
            {"key": "custom", "weightPercent": 25.0, "custom": {
                "name": "NH4CLO4(I)",
                "formula": {"N": 1, "H": 4, "CL": 1, "O": 4},
                "enthalpy": -295.0,
                "density": 1.95,
            }},
        ])
        if not cea_mod.cea_available():
            merged_only = cea_mod._coalesce_library_species(custom)
            self.assertEqual(len(merged_only), 3)
            return
        _merged, species = cea_mod._mixture_reactants(cea_mod._load_nasa_cea(), custom)
        names = [getattr(item, "name", item) for item in species]
        self.assertEqual(names[0], "NH4CLO4(I)")
        self.assertEqual(names[1:], ["NH4CLO4(I)_2", "NH4CLO4(I)_3"])


_BIMODAL = [
    {"key": "AP200", "weightPercent": 49.0},
    {"key": "AP90", "weightPercent": 21.0},
    {"key": "ERAPOL", "weightPercent": 12.0},
    {"key": "CASTOR", "weightPercent": 3.0},
    {"key": "AL", "weightPercent": 15.0},
]


def _at(ingredients):
    return cea_mod.solve_at_pressure({"ingredients": ingredients}, cea_mod.P_REF_PA)


def _finite_chamber(testcase, row):
    testcase.assertTrue(math.isfinite(row["tc"]))
    testcase.assertGreater(row["tc"], 1500.0)
    testcase.assertLess(row["tc"], 4500.0)
    testcase.assertTrue(math.isfinite(row["cstar"]))
    testcase.assertGreater(row["cstar"], 800.0)
    testcase.assertTrue(math.isfinite(row["gamma"]))
    testcase.assertGreater(row["gamma"], 1.05)


class TestAddedIngredientEquilibrium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not cea_mod.cea_available():
            raise unittest.SkipTest("cea package is not installed")

    def test_bimodal_ap_matches_a_single_ap_line(self):
        split = _at(_BIMODAL)
        combined = _at([
            {"key": "AP", "weightPercent": 70.0},
            {"key": "ERAPOL", "weightPercent": 12.0},
            {"key": "CASTOR", "weightPercent": 3.0},
            {"key": "AL", "weightPercent": 15.0},
        ])
        both_plus_standard = _at([
            {"key": "AP", "weightPercent": 20.0},
            {"key": "AP200", "weightPercent": 30.0},
            {"key": "AP90", "weightPercent": 20.0},
            {"key": "ERAPOL", "weightPercent": 12.0},
            {"key": "CASTOR", "weightPercent": 3.0},
            {"key": "AL", "weightPercent": 15.0},
        ])
        for row in (split, combined, both_plus_standard):
            _finite_chamber(self, row)
        self.assertAlmostEqual(split["tc"], combined["tc"], delta=0.05)
        self.assertAlmostEqual(split["cstar"], combined["cstar"], delta=0.05)
        self.assertAlmostEqual(both_plus_standard["tc"], combined["tc"], delta=0.05)
        self.assertAlmostEqual(both_plus_standard["cstar"], combined["cstar"], delta=0.05)

        nasa = cea_mod._load_nasa_cea()
        normalized = cea_mod.normalize_ingredients(_BIMODAL)
        _merged, species = cea_mod._mixture_reactants(nasa, normalized)
        names = [getattr(item, "name", item) for item in species]
        self.assertEqual(names, ["NH4CLO4(I)", "ERAPOL", "CASTOR", "AL(cr)"])

    def test_doa_mdi_and_ipdi_solve(self):
        cases = {
            "DOA": [
                {"key": "AP", "weightPercent": 70.0},
                {"key": "HTPB", "weightPercent": 14.0},
                {"key": "DOA", "weightPercent": 4.0},
                {"key": "AL", "weightPercent": 12.0},
            ],
            "MDI": [
                {"key": "AP", "weightPercent": 72.0},
                {"key": "ERAPOL", "weightPercent": 12.0},
                {"key": "MDI", "weightPercent": 2.0},
                {"key": "AL", "weightPercent": 14.0},
            ],
            "IPDI": [
                {"key": "AP", "weightPercent": 72.0},
                {"key": "HTPB", "weightPercent": 12.0},
                {"key": "IPDI", "weightPercent": 2.0},
                {"key": "AL", "weightPercent": 14.0},
            ],
        }
        for name, ingredients in cases.items():
            with self.subTest(name=name):
                _finite_chamber(self, _at(ingredients))

    def test_copper_chromite_keeps_copper_and_chromium(self):
        ingredients = [
            {"key": "AP", "weightPercent": 68.0},
            {"key": "HTPB", "weightPercent": 14.0},
            {"key": "AL", "weightPercent": 16.0},
            {"key": "CUCR2O4", "weightPercent": 2.0},
        ]
        _finite_chamber(self, _at(ingredients))
        masses, names = _chamber_mass_fractions(ingredients)
        self.assertTrue(any(name.startswith("Cu") for name in names))
        self.assertTrue(any(name.startswith("Cr") for name in names))
        copper = sum(value for name, value in masses.items() if name.startswith("Cu"))
        chromium = sum(value for name, value in masses.items() if name.startswith("Cr"))
        self.assertGreater(copper, 0.002)
        self.assertGreater(chromium, 0.004)

        mixed = [
            {"key": "AP", "weightPercent": 80.0},
            {"key": "HTPB", "weightPercent": 18.0},
            {"key": "custom", "weightPercent": 2.0, "custom": {
                "name": "cat",
                "formula": {"Cu": 1, "Cr": 2, "O": 4},
                "molecularWeight": 231.54,
                "enthalpy": -1285.0,
                "enthalpyUnits": "kJ/mol",
                "density": 5.40,
            }},
        ]
        _finite_chamber(self, _at(mixed))
        masses, names = _chamber_mass_fractions(mixed)
        self.assertTrue(any(name.startswith("Cu") for name in names))
        self.assertTrue(any(name.startswith("Cr") for name in names))
        self.assertGreater(sum(value for name, value in masses.items() if name.startswith("Cr")), 0.004)


def _chamber_mass_fractions(ingredients):
    """One chamber rocket solve, using the same reactant builder as the library."""
    nasa = cea_mod._load_nasa_cea()
    recipe = {"ingredients": ingredients}
    normalized, _t0, _mode, _pmin, _pmax, _points = cea_mod._recipe_options(recipe)
    merged, species = cea_mod._mixture_reactants(nasa, normalized)
    weights = np.array([item["weight"] for item in merged], dtype=float)
    weights /= weights.sum()
    reactants = nasa.Mixture(species)
    products = nasa.Mixture(species, products_from_reactants=True)
    solver = nasa.RocketSolver(products, reactants=reactants, transport=True)
    solution = nasa.RocketSolution(solver)
    enthalpy = float(reactants.calc_property(nasa.ENTHALPY, weights, cea_mod.DEFAULT_T0))
    hc = enthalpy / float(nasa.R)
    pressure_bar = float(cea_mod.P_REF_PA) * 1.0e-5
    solver.solve(
        solution, weights, pressure_bar,
        pi_p=[max(pressure_bar / 1.01325, 1.05)],
        iac=True, hc=hc,
    )
    masses = {name: float(values[0]) for name, values in solution.mass_fractions.items()}
    return masses, products.species_names


@unittest.skipUnless(_qt_ready(), "PyQt offscreen platform is not available")
class TestCeaIngredientDropdown(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_new_ingredients_are_selectable(self):
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QHeaderView

        from uilib.widgets.ceaPropellantEditor import CeaPropellantPanel

        panel = CeaPropellantPanel()
        panel._add_row()
        panel._add_row()
        combo = panel.table.cellWidget(0, 0)
        labels = [combo.itemText(i) for i in range(combo.count())]
        for label in (
            "AP (200 µm)",
            "AP (90 µm)",
            "Erapol CC5/65",
            "Castor oil",
            "DOA",
            "MDI",
            "IPDI",
            "CuCr2O4",
        ):
            self.assertEqual(labels.count(label), 1, label)
        self.assertEqual(len(labels), len(set(labels)))
        self.assertNotIn("CUCR2O4", labels)
        self.assertNotIn("AP200", labels)
        cucr = combo.findText("CuCr2O4")
        self.assertEqual(combo.itemData(cucr), "CUCR2O4")
        tip = combo.itemData(combo.findText("Erapol CC5/65"), Qt.ItemDataRole.ToolTipRole)
        self.assertIn("100:100", tip)
        self.assertIn("CU", combo.itemData(cucr, Qt.ItemDataRole.ToolTipRole))
        header = panel.table.horizontalHeader()
        self.assertEqual(header.sectionResizeMode(0), QHeaderView.ResizeMode.Stretch)
        self.assertEqual(header.sectionResizeMode(1), QHeaderView.ResizeMode.ResizeToContents)

        combo.setCurrentIndex(combo.findText("AP (200 µm)"))
        other = panel.table.cellWidget(1, 0)
        other.setCurrentIndex(other.findText("AP (90 µm)"))
        self.assertEqual(panel._rows[0]["key"], "AP200")
        self.assertEqual(panel._rows[1]["key"], "AP90")
        saved = panel.to_block(True)
        self.assertEqual([item["key"] for item in saved["ingredients"]], ["AP200", "AP90"])


if __name__ == "__main__":
    unittest.main()
