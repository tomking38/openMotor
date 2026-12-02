"""Erosive burning: Lenoir–Robillard, Mukunda–Paul, and the motor switch."""

import os
import unittest
import warnings

import motorlib.erosiveBurning as eb
import motorlib.grains
import motorlib.motor
import motorlib.propellant

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

def _bates_motor(model="Off", cea=False):
    motor = motorlib.motor.Motor()
    motor.config.setProperties({
        "timestep": 0.005,
        "ambPressure": 101325,
        "erosiveModel": model,
        "enableTemperatureEffects": False,
        "enableNasaCea": True,
        "maxPressure": 7.0e7,
    })
    # Thin web, long port: mass flux stays above the Mukunda threshold out to
    # the progressive Kn peak, so both models raise the peak pressure.
    grain = motorlib.grains.BatesGrain()
    grain.setProperties({
        "diameter": 0.030,
        "length": 0.50,
        "coreDiameter": 0.018,
        "inhibitedEnds": "Both",
    })
    motor.grains.append(grain)
    motor.nozzle.setProperties({
        "throat": 0.009,
        "exit": 0.020,
        "efficiency": 0.92,
        "divAngle": 12,
        "convAngle": 40,
        "throatLength": 0.002,
        "erosionModel": "constantScale",
        "erosionCoeff": 0.0,
    })
    props = {
        "name": "Erosive",
        "density": 1700.0,
        "tabs": [{
            "minPressure": 0.0,
            "maxPressure": 7.0e7,
            "a": 2.5e-5,
            "n": 0.40,
            "k": 1.22,
            "t": 3000.0,
            "m": 23.0,
        }],
    }
    if cea:
        props["cea"] = {
            "useCea": True,
            "equilibrium": "shifting",
            "initialTemperature": 298.15,
            "cstarEfficiency": 1.0,
            "ingredients": [
                {"key": "AP", "weightPercent": 80.0},
                {"key": "HTPB", "weightPercent": 20.0},
            ],
        }
    motor.propellant = motorlib.propellant.Propellant(props)
    return motor


def _run(motor):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return motor.runSimulation()


def _peak_ratio(result):
    peak = 1.0
    for frame in result.channels["erosiveRatio"].getData():
        peak = max(peak, max(frame))
    return peak


class TestLenoirRobillard(unittest.TestCase):
    def test_no_crossflow_is_base_rate(self):
        self.assertEqual(eb.lenoir_robillard_rate(0.01, 0.0, 0.2, 1e-4, 53, 1700), 0.01)
        self.assertEqual(eb.lenoir_robillard_rate(0.01, 1000.0, 0.0, 1e-4, 53, 1700), 0.01)
        self.assertEqual(eb.lenoir_robillard_rate(0.01, 1000.0, 0.2, 0.0, 53, 1700), 0.01)

    def test_solver_residual_and_sensitivities(self):
        base = eb.lenoir_robillard_rate(0.008, 4000.0, 0.3, 2.0e-5, 53.0, 1700.0, scale=1.0)
        self.assertGreater(base, 0.008)
        gain = 2.0e-5 * (4000.0 ** 0.8) * (0.3 ** -0.2)
        erosive = gain * __import__("math").exp(-53.0 * 1700.0 * base / 4000.0)
        self.assertAlmostEqual(base, 0.008 + erosive, places=8)
        faster = eb.lenoir_robillard_rate(0.008, 8000.0, 0.3, 2.0e-5, 53.0, 1700.0)
        longer = eb.lenoir_robillard_rate(0.008, 4000.0, 0.8, 2.0e-5, 53.0, 1700.0)
        hotter = eb.lenoir_robillard_rate(0.008, 4000.0, 0.3, 4.0e-5, 53.0, 1700.0)
        damped = eb.lenoir_robillard_rate(0.008, 4000.0, 0.3, 2.0e-5, 120.0, 1700.0)
        self.assertGreater(faster, base)
        self.assertLess(longer, base)
        self.assertGreater(hotter, base)
        self.assertLess(damped, base)

    def test_alpha_from_transport_is_positive(self):
        alpha = eb.alpha_from_heat_transfer(2000.0, 8.0e-5, 0.7, 1700.0, 1250.0, 3000.0, 900.0, 298.15)
        self.assertGreater(alpha, 0.0)
        self.assertLess(alpha, 1.0e-3)


class TestMukundaPaul(unittest.TestCase):
    def test_threshold_is_strict(self):
        self.assertEqual(eb.mukunda_paul_ratio(0.0), 1.0)
        self.assertEqual(eb.mukunda_paul_ratio(35.0), 1.0)
        self.assertEqual(eb.mukunda_paul_ratio(34.9), 1.0)
        self.assertGreater(eb.mukunda_paul_ratio(35.1), 1.0)
        self.assertGreater(eb.mukunda_paul_ratio(80.0, scale=2.0), eb.mukunda_paul_ratio(80.0, scale=1.0))

    def test_low_flux_rate_is_base_rate(self):
        # Huge viscosity and a large port keep g under the threshold.
        rate = eb.mukunda_paul_rate(0.005, 50.0, 1700.0, 0.05, 1.0e-2, scale=1.0)
        self.assertEqual(rate, 0.005)
        parameter = eb.mukunda_mass_flux_parameter(50.0, 0.005, 1700.0, 0.05, 1.0e-2)
        self.assertLessEqual(parameter, eb.MUKUNDA_G_THRESHOLD)


class TestErosiveMotor(unittest.TestCase):
    def test_off_matches_manual_end_burner(self):
        motor = motorlib.motor.Motor()
        motor.config.setProperties({"timestep": 0.02, "ambPressure": 101325, "erosiveModel": "Off"})
        grain = motorlib.grains.EndBurningGrain()
        grain.setProperties({"diameter": 0.075, "length": 0.04})
        motor.grains.append(grain)
        motor.nozzle.setProperties({
            "throat": 0.010, "exit": 0.022, "efficiency": 0.92,
            "divAngle": 12, "convAngle": 35, "throatLength": 0.003,
            "erosionModel": "constantScale", "erosionCoeff": 0.0,
        })
        motor.propellant = motorlib.propellant.Propellant({
            "name": "Baseline", "density": 1680.0,
            "tabs": [{
                "minPressure": 0.0, "maxPressure": 1.4e7,
                "a": 4.2e-5, "n": 0.32, "k": 1.24, "t": 2700.0, "m": 24.1,
            }],
        })
        result = _run(motor)
        pressure = result.channels["pressure"].getData()
        self.assertEqual(len(pressure), 805)
        self.assertAlmostEqual(max(pressure), 345617.17561747064, places=6)
        self.assertEqual(_peak_ratio(result), 1.0)

    def test_both_models_raise_pressure_on_a_small_port(self):
        off = _run(_bates_motor("Off"))
        lenoir = _run(_bates_motor("Lenoir-Robillard"))
        mukunda = _run(_bates_motor("Mukunda-Paul"))
        for result in (off, lenoir, mukunda):
            self.assertTrue(result.success)
        self.assertGreater(max(lenoir.channels["pressure"].getData()), max(off.channels["pressure"].getData()))
        self.assertGreater(max(mukunda.channels["pressure"].getData()), max(off.channels["pressure"].getData()))
        self.assertGreater(_peak_ratio(lenoir), 1.0)
        self.assertGreater(_peak_ratio(mukunda), 1.0)
        self.assertEqual(_peak_ratio(off), 1.0)

    def test_cea_on_still_augments_when_requested(self):
        import motorlib.cea as cea_mod
        if not cea_mod.cea_available():
            self.skipTest("cea package is not installed")
        off = _run(_bates_motor("Off", cea=True))
        burning = _run(_bates_motor("Mukunda-Paul", cea=True))
        self.assertTrue(off.success and burning.success)
        self.assertGreater(max(burning.channels["pressure"].getData()), max(off.channels["pressure"].getData()))
        self.assertGreater(_peak_ratio(burning), 1.0)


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
class TestErosiveConfigEditor(unittest.TestCase):
    def test_selector_shows_coefficients_and_round_trips(self):
        from PyQt6.QtWidgets import QWidget

        from uilib.widgets.motorEditor import MotorEditor

        host = QWidget()
        editor = MotorEditor(host)
        if editor.parent() is not None:
            editor.parent().show()
        host.show()
        config = motorlib.motor.MotorConfig()
        editor.loadObject(config)
        self.assertEqual(editor.propertyEditors["erosiveModel"].getValue(), "Off")
        self.assertFalse(editor.propertyEditors["erosiveBeta"].isVisible())
        editor.propertyEditors["erosiveModel"].editor.setCurrentText("Lenoir-Robillard")
        editor.propertyUpdate()
        self.assertTrue(editor.propertyEditors["erosiveBeta"].isVisible())
        editor.propertyEditors["erosiveBeta"].editor.setValue(60.0)
        stored = editor.getProperties()
        self.assertEqual(stored["erosiveModel"], "Lenoir-Robillard")
        self.assertAlmostEqual(stored["erosiveBeta"], 60.0)
        editor.propertyEditors["erosiveModel"].editor.setCurrentText("Off")
        editor.propertyUpdate()
        self.assertFalse(editor.propertyEditors["erosiveAlpha"].isVisible())
        restored = motorlib.motor.MotorConfig()
        restored.setProperties(stored)
        self.assertEqual(restored.getProperty("erosiveModel"), "Lenoir-Robillard")


if __name__ == "__main__":
    unittest.main()
