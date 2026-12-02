"""Grain-temperature burn-rate sensitivity and the CEA solid-enthalpy offset."""

import math
import os
import unittest
import warnings

import motorlib.temperatureEffects as te
import motorlib.grains
import motorlib.motor
import motorlib.propellant
import motorlib.units

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_TAB = {
    "minPressure": 0.0,
    "maxPressure": 1.4e7,
    "a": 4.2e-5,
    "n": 0.32,
    "k": 1.24,
    "t": 2700.0,
    "m": 24.1,
}


def _motor(temperature=298.15, enabled=False):
    motor = motorlib.motor.Motor()
    motor.config.setProperties({
        "timestep": 0.02,
        "ambPressure": 101325,
        "enableTemperatureEffects": enabled,
        "grainTemperature": temperature,
        "erosiveModel": "Off",
    })
    grain = motorlib.grains.EndBurningGrain()
    grain.setProperties({"diameter": 0.09, "length": 0.05})
    motor.grains.append(grain)
    motor.nozzle.setProperties({
        "throat": 0.007, "exit": 0.020, "efficiency": 0.95,
        "divAngle": 12, "convAngle": 35, "throatLength": 0.003,
        "erosionModel": "constantScale", "erosionCoeff": 0.0,
    })
    motor.propellant = motorlib.propellant.Propellant({
        "name": "Soak", "density": 1680.0, "tabs": [dict(_TAB)],
        "sigmaP": 0.002, "burnRateReferenceTemp": 298.15,
    })
    return motor


def _run(motor):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return motor.runSimulation()


class TestTemperatureSensitivity(unittest.TestCase):
    def test_pi_k_and_unit_factor(self):
        self.assertAlmostEqual(te.pressure_exponent_sensitivity(0.002, 0.32), 0.002 / 0.68)
        self.assertIsNone(te.pressure_exponent_sensitivity(0.002, 1.0))
        self.assertEqual(te.rate_factor(0.002, 298.15, 298.15), 1.0)
        self.assertAlmostEqual(motorlib.units.convert(298.15, "K", "°C"), 25.0, places=6)
        self.assertAlmostEqual(motorlib.units.convert(25.0, "°C", "K"), 298.15, places=6)
        self.assertAlmostEqual(motorlib.units.convert(0.002, "1/K", "%/K"), 0.2, places=8)

    def test_off_matches_the_manual_end_burner(self):
        motor = motorlib.motor.Motor()
        motor.config.setProperties({
            "timestep": 0.02, "ambPressure": 101325,
            "enableTemperatureEffects": False, "erosiveModel": "Off",
        })
        grain = motorlib.grains.EndBurningGrain()
        grain.setProperties({"diameter": 0.075, "length": 0.04})
        motor.grains.append(grain)
        motor.nozzle.setProperties({
            "throat": 0.010, "exit": 0.022, "efficiency": 0.92,
            "divAngle": 12, "convAngle": 35, "throatLength": 0.003,
            "erosionModel": "constantScale", "erosionCoeff": 0.0,
        })
        motor.propellant = motorlib.propellant.Propellant({
            "name": "Baseline", "density": 1680.0, "tabs": [dict(_TAB)],
        })
        result = _run(motor)
        pressure = result.channels["pressure"].getData()
        force = result.channels["force"].getData()
        self.assertEqual(len(pressure), 805)
        self.assertAlmostEqual(max(pressure), 345617.17561747064, places=6)
        self.assertAlmostEqual(float(max(force)), 5.199213288527452, places=6)

    def test_reference_temperature_matches_off_bit_for_bit(self):
        off = _run(_motor(298.15, enabled=False))
        nominal = _run(_motor(298.15, enabled=True))
        self.assertEqual(nominal.channels["pressure"].getData(), off.channels["pressure"].getData())
        self.assertEqual(nominal.channels["force"].getData(), off.channels["force"].getData())

    def test_cold_nominal_hot_follow_pi_k(self):
        cold = _run(_motor(243.15, enabled=True))    # -30 °C
        nominal = _run(_motor(298.15, enabled=True))  # 25 °C
        hot = _run(_motor(328.15, enabled=True))      # +55 °C
        pressures = [max(item.channels["pressure"].getData()) for item in (cold, nominal, hot)]
        times = [item.channels["time"].getLast() for item in (cold, nominal, hot)]
        thrusts = [float(max(item.channels["force"].getData())) for item in (cold, nominal, hot)]
        self.assertLess(pressures[0], pressures[1])
        self.assertLess(pressures[1], pressures[2])
        self.assertLess(times[2], times[1])
        self.assertLess(times[1], times[0])
        self.assertLess(thrusts[0], thrusts[1])
        self.assertLess(thrusts[1], thrusts[2])
        pi_k = te.pressure_exponent_sensitivity(0.002, _TAB["n"])
        expected = math.exp(pi_k * (328.15 - 298.15))
        self.assertAlmostEqual(pressures[2] / pressures[1], expected, places=3)


class TestCeaEnthalpyCoupling(unittest.TestCase):
    def test_chamber_temperature_rises_from_cold_to_hot_soak(self):
        import motorlib.cea as cea_mod
        if not cea_mod.cea_available():
            self.skipTest("cea package is not installed")
        recipe = {
            "equilibrium": "shifting",
            "ingredients": [
                {"key": "AP", "weightPercent": 70.0},
                {"key": "HTPB", "weightPercent": 14.0},
                {"key": "AL", "weightPercent": 16.0},
            ],
        }
        rows = []
        for kelvin in (233.15, 298.15, 333.15):
            block = dict(recipe)
            block["initialTemperature"] = kelvin
            row = cea_mod.evaluate(block, cea_mod.P_REF_PA)
            self.assertTrue(math.isfinite(row["tc"]))
            self.assertTrue(math.isfinite(row["cstar"]))
            self.assertGreater(row["tc"], 2500.0)
            rows.append(row)
        self.assertLess(rows[0]["tc"], rows[1]["tc"])
        self.assertLess(rows[1]["tc"], rows[2]["tc"])
        self.assertLess(rows[0]["cstar"], rows[2]["cstar"])
        # 298.15 K offset is zero, so the textbook point is unchanged.
        self.assertAlmostEqual(rows[1]["tc"], 3398.0, delta=15.0)
        self.assertAlmostEqual(rows[1]["cstar"], 1590.0, delta=15.0)

    def test_motor_grain_temperature_overrides_the_recipe(self):
        import motorlib.cea as cea_mod
        if not cea_mod.cea_available():
            self.skipTest("cea package is not installed")
        motor = _motor(333.15, enabled=True)
        motor.propellant.setProperties({"cea": {
            "useCea": True,
            "equilibrium": "shifting",
            "initialTemperature": 298.15,
            "ingredients": [
                {"key": "AP", "weightPercent": 80.0},
                {"key": "HTPB", "weightPercent": 20.0},
            ],
        }})
        cold = _motor(233.15, enabled=True)
        cold.propellant = motor.propellant
        with te.temperature_scope(cold):
            cold_tc = cold.propellant.getCombustionProperties(6.0e6)[3]
        with te.temperature_scope(motor):
            hot_tc = motor.propellant.getCombustionProperties(6.0e6)[3]
        self.assertGreater(hot_tc, cold_tc)


_QT_APP = None


def _qt_ready():
    global _QT_APP
    try:
        from PyQt6.QtWidgets import QApplication
        _QT_APP = QApplication.instance() or QApplication([])
        if not hasattr(_QT_APP, "isDarkMode"):
            _QT_APP.isDarkMode = lambda: False
        return _QT_APP is not None
    except Exception:
        return False


@unittest.skipUnless(_qt_ready(), "PyQt offscreen platform is not available")
class TestTemperatureEditor(unittest.TestCase):
    def test_propellant_and_motor_controls_round_trip_and_simulate(self):
        from PyQt6.QtWidgets import QWidget

        from uilib.defaults import DEFAULT_PREFERENCES
        from uilib.preferencesManager import Preferences
        from uilib.widgets.motorEditor import MotorEditor
        from uilib.widgets.propellantEditor import PropellantEditor

        host = QWidget()
        host.show()
        prop_editor = PropellantEditor(host)
        if prop_editor.parent() is not None:
            prop_editor.parent().show()
        prop_editor.show()
        prop_editor.setPreferences(Preferences(DEFAULT_PREFERENCES))
        propellant = motorlib.propellant.Propellant({
            "name": "Soak GUI", "density": 1680.0, "tabs": [dict(_TAB)],
        })
        prop_editor.loadProperties(propellant)
        self.assertIn("π_K", prop_editor.piKLabel.text())
        self.assertIn("0.002941", prop_editor.piKLabel.text())
        saved = prop_editor.getProperties()
        self.assertAlmostEqual(saved["sigmaP"], 0.002)
        self.assertAlmostEqual(saved["burnRateReferenceTemp"], 298.15)

        motor_editor = MotorEditor(host)
        if motor_editor.parent() is not None:
            motor_editor.parent().show()
        config = motorlib.motor.MotorConfig()
        motor_editor.loadObject(config)
        self.assertFalse(motor_editor.propertyEditors["enableTemperatureEffects"].getValue())
        motor_editor.propertyEditors["enableTemperatureEffects"].editor.setChecked(True)
        # 55 °C in kelvin, entered in the internal unit unless preferences say otherwise.
        motor_editor.propertyEditors["grainTemperature"].editor.setValue(328.15)
        config_props = motor_editor.getProperties()
        self.assertTrue(config_props["enableTemperatureEffects"])
        self.assertAlmostEqual(config_props["grainTemperature"], 328.15, places=4)
        reloaded = motorlib.motor.MotorConfig()
        reloaded.setProperties(config_props)
        self.assertTrue(reloaded.getProperty("enableTemperatureEffects"))
        self.assertAlmostEqual(reloaded.getProperty("grainTemperature"), 328.15, places=4)
        motor = _motor(328.15, enabled=True)
        motor.propellant = motorlib.propellant.Propellant(saved)
        result = _run(motor)
        self.assertTrue(result.success)
        self.assertGreater(max(result.channels["pressure"].getData()), 345617.0)


if __name__ == "__main__":
    unittest.main()
