import unittest

import motorlib.erosion as er
import motorlib.nozzle


class TestErosionModels(unittest.TestCase):
    def setUp(self):
        self.P = 6.895e6  # 1000 psi
        self.Dt = 0.01826  # ~0.719 in

    def test_constant_scale_linear_in_pressure(self):
        k = 1.75e-10
        r1 = er.calc_radial_erosion_rate(
            er.MODEL_CONSTANT, self.P, throat_d=self.Dt, erosion_coeff=k
        )
        r2 = er.calc_radial_erosion_rate(
            er.MODEL_CONSTANT, 2 * self.P, throat_d=self.Dt, erosion_coeff=k
        )
        self.assertAlmostEqual(r1, k * self.P)
        self.assertAlmostEqual(r2, 2 * r1)

    def test_zero_pressure_is_zero(self):
        for model in er.EROSION_MODELS:
            self.assertEqual(
                er.calc_radial_erosion_rate(model, 0.0, throat_d=self.Dt, erosion_coeff=1e-10),
                0.0,
            )

    def test_geisler_positive_and_scales_with_oxidizer(self):
        r_hi = er.calc_radial_erosion_rate(
            er.MODEL_GEISLER, self.P, throat_d=self.Dt, oxidizer_fraction=0.40
        )
        r_lo = er.calc_radial_erosion_rate(
            er.MODEL_GEISLER, self.P, throat_d=self.Dt, oxidizer_fraction=0.20
        )
        self.assertGreater(r_hi, 0.0)
        self.assertAlmostEqual(r_hi / r_lo, 2.0, places=5)

    def test_bartz_depends_on_throat_diameter(self):
        r_small = er.calc_radial_erosion_rate(
            er.MODEL_BARTZ, self.P, throat_d=0.010, cstar=1550.0
        )
        r_large = er.calc_radial_erosion_rate(
            er.MODEL_BARTZ, self.P, throat_d=0.040, cstar=1550.0
        )
        self.assertGreater(r_small, 0.0)
        self.assertGreater(r_large, 0.0)
        # Smaller throat → higher h_g (~ D^{-0.2}) → higher recession
        self.assertGreater(r_small, r_large)

    def test_evans_nonmetal_physical_order(self):
        # Graphite-like rates at ~1000 psi should be O(0.1 mm/s), not m/s.
        r = er.calc_radial_erosion_rate(
            er.MODEL_EVANS_NONMETAL,
            self.P,
            throat_d=self.Dt,
            oxidizer_fraction=0.40,
            oh_fraction=0.02,
            nozzle_density=1900.0,
            cstar=1550.0,
        )
        self.assertGreater(r, 0.02e-3)
        self.assertLess(r, 2.0e-3)

    def test_evans_metal_uses_curvature(self):
        r_sharp = er.calc_radial_erosion_rate(
            er.MODEL_EVANS_METAL,
            self.P,
            throat_d=self.Dt,
            throat_radius_of_curvature=0.3 * self.Dt / 2,
            cstar=1550.0,
        )
        r_blunt = er.calc_radial_erosion_rate(
            er.MODEL_EVANS_METAL,
            self.P,
            throat_d=self.Dt,
            throat_radius_of_curvature=3.0 * self.Dt / 2,
            cstar=1550.0,
        )
        self.assertGreater(r_sharp, r_blunt)

    def test_scale_multiplies_empirical(self):
        r1 = er.calc_radial_erosion_rate(
            er.MODEL_GEISLER, self.P, throat_d=self.Dt, erosion_scale=1.0
        )
        r2 = er.calc_radial_erosion_rate(
            er.MODEL_GEISLER, self.P, throat_d=self.Dt, erosion_scale=2.5
        )
        self.assertAlmostEqual(r2 / r1, 2.5, places=6)

    def test_nozzle_wrapper_constant(self):
        n = motorlib.nozzle.Nozzle()
        n.setProperties(
            {
                "throat": self.Dt,
                "exit": 0.0476,
                "efficiency": 0.9,
                "erosionModel": er.MODEL_CONSTANT,
                "erosionCoeff": 1e-10,
            }
        )
        self.assertAlmostEqual(n.calcThroatRadiusErosionRate(self.P), 1e-10 * self.P)


if __name__ == "__main__":
    unittest.main()
