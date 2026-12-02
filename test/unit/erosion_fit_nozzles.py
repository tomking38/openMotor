"""Drilled-throat land length from the verified RCS single-throat drawings."""

import math
import os
import unittest

from erosion_fit.catalog import load_catalog, select_motors
from erosion_fit.drawings import exit_for_nozzle
from erosion_fit.nozzles import (
    _VERIFIED_BLANKS,
    NozzleBlank,
    converging_land_growth,
    load_nozzle_library,
    resolve_family,
    verified_blank,
)

_CATALOG = os.path.join(os.path.dirname(__file__), "..", "..", "erosion_fit", "motors.yaml")

# Drawings that do not dimension the cylindrical land.
_UNDIMENSIONED_L0 = ("01000", "01050", "01800", "ISP12-500", "ISP28-601901")


class TestDrilledThroatLength(unittest.TestCase):
    def test_verified_table_has_21_drawings(self):
        self.assertEqual(len(_VERIFIED_BLANKS), 21)
        lib = load_nozzle_library("/no/such/nozzle/cache")
        self.assertEqual(set(lib), set(_VERIFIED_BLANKS))

    def test_called_out_blank_dimensions(self):
        # 01400 blank throat, 01300 blank/exit, 01250 exit.
        self.assertAlmostEqual(verified_blank("01400").blank_throat_in, 0.104)
        n01300 = verified_blank("01300")
        self.assertAlmostEqual(n01300.blank_throat_in, 0.104)
        self.assertAlmostEqual(n01300.exit_in, 0.250)
        self.assertAlmostEqual(verified_blank("01250").exit_in, 0.19)
        for fam in ("01300", "01350", "01550", "01250", "01800"):
            self.assertAlmostEqual(verified_blank(fam).conv_half_deg, 45.0, msg=fam)
        radii = {
            "01500": 0.25,
            "01670": 0.375,
            "01770": 0.563,
            "01780": 0.375,
            "01880": 0.5,
            "018003": 0.25,
        }
        for fam, radius in radii.items():
            self.assertAlmostEqual(verified_blank(fam).inlet_radius_in, radius, msg=fam)
        # 01450 and 01400 are filleted too.
        self.assertAlmostEqual(verified_blank("01450").inlet_radius_in, 0.375)
        self.assertAlmostEqual(verified_blank("01400").inlet_radius_in, 0.5)

    def test_undimensioned_land_returns_none(self):
        for fam in _UNDIMENSIONED_L0:
            blank = verified_blank(fam)
            self.assertIsNone(blank.throat_length_in, fam)
            self.assertIsNone(blank.drilled_throat_length(blank.blank_throat_in + 0.050), fam)

    def test_no_drill_returns_l0(self):
        blank = verified_blank("01770")
        self.assertAlmostEqual(blank.drilled_throat_length(blank.blank_throat_in), blank.throat_length_in)
        self.assertAlmostEqual(blank.drilled_throat_length(blank.blank_throat_in - 0.010), blank.throat_length_in)

    def test_l1520t_k1103x_h220t(self):
        # Fillet still tangent: land grows on both the cone and the arc.
        cases = {
            "01770-5": (0.719, 0.3888),  # L1520T
            "01670-3": (0.615, 0.6551),  # K1103X
            "01500-6": (0.266, 0.3337),  # H220T
        }
        for pn, (throat, length) in cases.items():
            got = verified_blank(pn).drilled_throat_length(throat)
            self.assertAlmostEqual(round(got, 4), length, places=4, msg=pn)
            self.assertGreater(got, verified_blank(pn).throat_length_in)

    def test_sharp_cone_01550(self):
        blank = verified_blank("01550-2")
        self.assertIsNone(blank.inlet_radius_in)
        # Δr = (0.359 - 0.291) / 2 = 0.034; ΔL_div = 0.034/tan(15°); ΔL_conv = 0.034/tan(45°)
        delta_r = (0.359 - 0.291) / 2.0
        expected = 0.063 + delta_r / math.tan(math.radians(15.0)) + delta_r / math.tan(math.radians(45.0))
        self.assertAlmostEqual(blank.drilled_throat_length(0.359), expected, places=6)
        self.assertAlmostEqual(round(blank.drilled_throat_length(0.359), 4), 0.2239)

    def test_fillet_beyond_tangent_point(self):
        # Δr_tan = 0.25 * (1 - cos 60°) = 0.125, so Δr = 0.20 leaves the fillet.
        delta_r = 0.20
        radius = 0.25
        alpha = math.radians(60.0)
        delta_r_tan = radius * (1.0 - math.cos(alpha))
        self.assertLess(delta_r_tan, delta_r)
        expected = radius * math.sin(alpha) + (delta_r - delta_r_tan) / math.tan(alpha)
        self.assertAlmostEqual(converging_land_growth(delta_r, 60.0, radius), expected, places=9)
        # At the tangent point the arc and the cone expressions agree.
        at_tangent = radius * math.sin(alpha)
        self.assertAlmostEqual(converging_land_growth(delta_r_tan, 60.0, radius), at_tangent, places=9)

    def test_synthetic_length_uses_both_sides(self):
        blank = NozzleBlank(
            family="synthetic",
            blank_throat_in=0.200,
            throat_length_in=0.100,
            div_half_deg=15.0,
            conv_half_deg=60.0,
            inlet_radius_in=0.25,
        )
        delta_r = 0.20  # drilled diameter 0.600
        alpha_c = math.radians(60.0)
        delta_r_tan = 0.25 * (1.0 - math.cos(alpha_c))
        delta_l_div = delta_r / math.tan(math.radians(15.0))
        delta_l_conv = 0.25 * math.sin(alpha_c) + (delta_r - delta_r_tan) / math.tan(alpha_c)
        got = blank.drilled_throat_length(0.600)
        self.assertAlmostEqual(got, 0.100 + delta_l_div + delta_l_conv, places=9)

    def test_molded_01800_part_numbers(self):
        self.assertEqual(resolve_family("01800"), "01800")
        self.assertEqual(resolve_family("01800-1"), "01800")
        self.assertEqual(resolve_family("01800-2"), "01800")
        for pn in ("01800-3", "01800-3M", "01800-4(M)", "01800-5(M)", "01800-6(M)", "01800M-1"):
            self.assertEqual(resolve_family(pn), "018003", pn)
        self.assertEqual(resolve_family("01880-2"), "01880")
        self.assertIsNone(verified_blank("01800-1").drilled_throat_length(0.413))
        got = verified_blank("01800-4(M)").drilled_throat_length(0.844)
        self.assertAlmostEqual(round(got, 4), 0.4227)

    def test_exit_lookup_follows_verified_drawings(self):
        self.assertAlmostEqual(exit_for_nozzle("01250"), 0.19)
        self.assertAlmostEqual(exit_for_nozzle("01300-1"), 0.25)
        self.assertAlmostEqual(exit_for_nozzle("01800"), 0.9)
        self.assertAlmostEqual(exit_for_nozzle("01800-3"), 1.75)
        self.assertAlmostEqual(exit_for_nozzle("01880-2"), 2.737)

    def test_catalog_throat_lengths_match_formula(self):
        catalog = load_catalog(_CATALOG)
        motors = catalog["motors"]
        self.assertEqual(len(motors), 144)
        enabled = select_motors(catalog)
        self.assertEqual(len(enabled), 37)
        self.assertEqual(sum(1 for m in motors if not m.get("enabled")), 107)

        examples = {}
        mismatches = []
        for motor in motors:
            nozzle = motor.get("nozzle") or {}
            stored = nozzle.get("throat_length_in")
            throat = nozzle.get("throat_in")
            pn = nozzle.get("part_number")
            blank = verified_blank(pn if isinstance(pn, str) else None)
            if blank is None or throat is None or stored is None:
                continue
            got = blank.drilled_throat_length(float(throat))
            if got is None or round(got, 4) != round(float(stored), 4):
                mismatches.append((motor["designation"], pn, throat, stored, None if got is None else round(got, 4)))
            examples[motor["designation"]] = round(got, 4)

        self.assertEqual(mismatches, [])
        self.assertAlmostEqual(examples["L1520T"], 0.3888)
        self.assertAlmostEqual(examples["K1103X"], 0.6551)
        self.assertAlmostEqual(examples["H220T"], 0.3337)


if __name__ == "__main__":
    unittest.main()
