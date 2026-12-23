import unittest

from main import build_character_columns


class BuildCharacterColumnsTests(unittest.TestCase):
    def test_us_uppercase_and_symbols_are_selected_by_default_values(self):
        columns = build_character_columns("US", "hiragana", "upper", "symbol")
        self.assertEqual(
            columns,
            [
                "colm1_US_number_key",
                "colm2_US_upper_key",
                "colm4_US_symbol_key",
            ],
        )

    def test_us_lowercase_and_prosigns_are_exclusive_alternatives(self):
        columns = build_character_columns("US", "hiragana", "lower", "prosign")
        self.assertEqual(
            columns,
            [
                "colm1_US_number_key",
                "colm3_US_lower_key",
                "colm5_US_prosign_key",
            ],
        )
        self.assertNotIn("colm2_US_upper_key", columns)
        self.assertNotIn("colm4_US_symbol_key", columns)

    def test_jp_keeps_overlap_symbol_and_selects_hiragana(self):
        columns = build_character_columns("JP", "hiragana", "upper", "symbol")
        self.assertEqual(
            columns,
            [
                "colm7_JP_number_key",
                "colm8_JP_upper_key",
                "colm10_JP_overlapsymbol_key",
                "colm11_JP_symbol_key",
                "colm12_JP_hiragana_key",
            ],
        )

    def test_jp_lowercase_prosign_and_katakana_selection(self):
        columns = build_character_columns("JP", "katakana", "lower", "prosign")
        self.assertEqual(
            columns,
            [
                "colm7_JP_number_key",
                "colm9_JP_lower_key",
                "colm10_JP_overlapsymbol_key",
                "colm14_JP_prosign_key",
                "colm13_JP_katakana_key",
            ],
        )
        self.assertNotIn("colm8_JP_upper_key", columns)
        self.assertNotIn("colm11_JP_symbol_key", columns)
        self.assertNotIn("colm12_JP_hiragana_key", columns)

    def test_invalid_language_is_rejected(self):
        with self.assertRaises(ValueError):
            build_character_columns("XX", "hiragana", "upper", "symbol")

    def test_invalid_alphabet_preference_is_rejected(self):
        with self.assertRaises(ValueError):
            build_character_columns("US", "hiragana", "both", "symbol")

    def test_invalid_symbol_preference_is_rejected(self):
        with self.assertRaises(ValueError):
            build_character_columns("US", "hiragana", "upper", "both")


if __name__ == "__main__":
    unittest.main()
