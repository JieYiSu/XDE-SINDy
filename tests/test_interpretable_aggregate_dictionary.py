import unittest

import numpy as np

from algorithms.xde_sindy.dictionary import PolynomialLibrary


class InterpretableAggregateDictionaryTests(unittest.TestCase):
    def test_aggregate_terms_are_explicit_and_have_expected_values(self):
        library = PolynomialLibrary(
            degree=1,
            bounds=[(-32.768, 32.768), (-32.768, 32.768)],
            include_interactions=False,
            include_aggregate_terms=True,
            aggregate_harmonics=(1,),
        )
        values = np.asarray([[0.0, 0.0], [1.0, 2.0]])
        matrix = library.transform(values)

        self.assertIn("rms(x)", library.names)
        self.assertIn("exp(-0.2*rms(x))", library.names)
        self.assertIn("mean(cos(2*pi*x))", library.names)
        self.assertIn("mean((x_i^2-x_{i+1})^2)", library.names)

        rms_index = library.names.index("rms(x)")
        exp_index = library.names.index("exp(-0.2*rms(x))")
        cosine_index = library.names.index("mean(cos(2*pi*x))")
        chain_index = library.names.index("mean((x_i^2-x_{i+1})^2)")

        expected_rms = np.sqrt(np.mean(values**2, axis=1))
        expected_exp = np.exp(-0.2 * expected_rms)
        expected_cosine = np.mean(np.cos(2.0 * np.pi * values), axis=1)
        expected_chain = np.mean((values[:, :-1] ** 2 - values[:, 1:]) ** 2, axis=1)

        np.testing.assert_allclose(matrix[:, rms_index], expected_rms)
        np.testing.assert_allclose(matrix[:, exp_index], expected_exp)
        np.testing.assert_allclose(matrix[:, cosine_index], expected_cosine)
        np.testing.assert_allclose(matrix[:, chain_index], expected_chain)

    def test_aggregate_dictionary_has_no_unregistered_terms(self):
        library = PolynomialLibrary(
            degree=2,
            bounds=[(-5.0, 10.0)] * 4,
            include_interactions=False,
            include_aggregate_terms=True,
            aggregate_harmonics=(1, 2),
        )
        library.transform(np.zeros((3, 4)))
        self.assertEqual(len(library.names), len(library._specs))
        self.assertGreaterEqual(library.names.count("mean(cos(2*pi*x))"), 1)
        self.assertIn("mean(cos(4*pi*x))", library.names)


if __name__ == "__main__":
    unittest.main()
