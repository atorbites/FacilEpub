"""Pruebas del delay configurable de Google (Ola 0)."""
import unittest

from src import translator


class RateDelayTests(unittest.TestCase):
    def test_set_and_get_google_rate_delay(self):
        original = translator.get_google_rate_delay()
        try:
            translator.set_google_rate_delay(0.8)
            self.assertAlmostEqual(translator.get_google_rate_delay(), 0.8)
        finally:
            translator.set_google_rate_delay(original)

    def test_minimum_delay_is_enforced(self):
        original = translator.get_google_rate_delay()
        try:
            translator.set_google_rate_delay(0.01)
            self.assertAlmostEqual(translator.get_google_rate_delay(), 0.1)
        finally:
            translator.set_google_rate_delay(original)


if __name__ == "__main__":
    unittest.main()
