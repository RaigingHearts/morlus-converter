import unittest

import pandas as pd

from main import Application, CodeMapper, build_character_columns


class BuildCharacterColumnsTests(unittest.TestCase):
    def test_us_default_keeps_existing_symbol_only_selection(self):
        columns = build_character_columns("US", "hiragana", "upper")
        self.assertEqual(
            columns,
            ["colm5_US_number_key", "colm9_US_upper_key", "colm11_US_symbol_key"],
        )

    def test_us_symbol_and_prosign_can_both_be_enabled(self):
        columns = build_character_columns("US", "hiragana", "upper", True, True)
        self.assertEqual(
            columns,
            [
                "colm5_US_number_key",
                "colm9_US_upper_key",
                "colm12_US_prosign_key",
                "colm11_US_symbol_key",
            ],
        )

    def test_us_symbol_only_and_prosign_only_selections(self):
        symbol_only = build_character_columns("US", "hiragana", "upper", True, False)
        prosign_only = build_character_columns("US", "hiragana", "upper", False, True)
        neither = build_character_columns("US", "hiragana", "upper", False, False)
        self.assertIn("colm11_US_symbol_key", symbol_only)
        self.assertNotIn("colm12_US_prosign_key", symbol_only)
        self.assertIn("colm12_US_prosign_key", prosign_only)
        self.assertNotIn("colm11_US_symbol_key", prosign_only)
        self.assertNotIn("colm11_US_symbol_key", neither)
        self.assertNotIn("colm12_US_prosign_key", neither)

    def test_jp_keeps_overlap_symbol_and_selects_hiragana(self):
        columns = build_character_columns("JP", "hiragana", "upper")
        self.assertEqual(
            columns,
            [
                "colm6_JP_number_key",
                "colm14_JP_upper_key",
                "colm16_JP_overlapsymbol_key",
                "colm17_JP_symbol_key",
                "colm18_JP_hiragana_key",
            ],
        )

    def test_jp_keycontrol_selection_is_ignored(self):
        columns = build_character_columns(
            "JP", "hiragana", "upper",
            symbol_enabled=True, prosign_enabled=True, keycontrol_enabled=True,
        )
        self.assertNotIn("colm21_JP_keycontrol_key", columns)
        self.assertIn("colm20_JP_prosign_key", columns)

    def test_keycontrol_checkbox_is_disabled_in_jp_and_enabled_in_us(self):
        class FakeLanguageMode:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

        class FakeCheckbutton:
            def __init__(self):
                self.state = None

            def configure(self, **kwargs):
                self.state = kwargs["state"]

        class FakeApplication:
            pass

        app = FakeApplication()
        app.lang_mode = FakeLanguageMode("JP")
        app.keycontrol_checkbutton = FakeCheckbutton()
        Application.update_keycontrol_availability(app)
        self.assertEqual(app.keycontrol_checkbutton.state, "disabled")

        app.lang_mode.value = "US"
        Application.update_keycontrol_availability(app)
        self.assertEqual(app.keycontrol_checkbutton.state, "normal")


    def test_jp_symbol_and_prosign_can_both_be_enabled(self):
        columns = build_character_columns("JP", "katakana", "lower", True, True)
        self.assertEqual(
            columns,
            [
                "colm6_JP_number_key",
                "colm15_JP_lower_key",
                "colm16_JP_overlapsymbol_key",
                "colm20_JP_prosign_key",
                "colm17_JP_symbol_key",
                "colm19_JP_katakana_key",
            ],
        )

    def test_reverse_mapping_keeps_symbol_priority_for_same_row_code(self):
        mapper = CodeMapper.__new__(CodeMapper)
        mapper.df = pd.DataFrame([{
            "colm5_US_number_key": "None",
            "colm9_US_upper_key": "None",
            "colm12_US_prosign_key": "[BT]",
            "colm11_US_symbol_key": "=",
            "colm2_value_v7morlus": "same-code",
        }])
        columns = build_character_columns("US", "hiragana", "upper", True, True)
        self.assertEqual(
            mapper.build_reverse_mapping("US", columns, "colm2_value_v7morlus"),
            {"same-code": "="},
        )

    def test_us_keycontrol_category_is_independently_selectable(self):
        columns = build_character_columns(
            "US", "hiragana", "upper",
            symbol_enabled=False, prosign_enabled=False, keycontrol_enabled=True,
        )
        self.assertEqual(
            columns,
            ["colm5_US_number_key", "colm9_US_upper_key", "colm13_US_keycontrol_key"],
        )

    def test_keycontrol_precedes_prosign_for_reverse_mapping_priority(self):
        mapper = CodeMapper.__new__(CodeMapper)
        mapper.df = pd.DataFrame([{
            "colm5_US_number_key": "None",
            "colm9_US_upper_key": "None",
            "colm12_US_prosign_key": "[VA]",
            "colm13_US_keycontrol_key": "[Esc]",
            "colm11_US_symbol_key": "None",
            "colm2_value_v7morlus": "shared-code",
        }])
        both = build_character_columns(
            "US", "hiragana", "upper",
            symbol_enabled=False, prosign_enabled=True, keycontrol_enabled=True,
        )
        keycontrol_only = build_character_columns(
            "US", "hiragana", "upper",
            symbol_enabled=False, prosign_enabled=False, keycontrol_enabled=True,
        )
        self.assertEqual(
            mapper.build_reverse_mapping("US", both, "colm2_value_v7morlus"),
            {"shared-code": "[VA]"},
        )
        self.assertEqual(
            mapper.build_reverse_mapping("US", keycontrol_only, "colm2_value_v7morlus"),
            {"shared-code": "[Esc]"},
        )

    def test_keycontrol_selection_requires_boolean(self):
        with self.assertRaises(ValueError):
            build_character_columns(
                "US", "hiragana", "upper",
                symbol_enabled=True, prosign_enabled=False, keycontrol_enabled="yes",
            )

    def test_invalid_language_is_rejected(self):
        with self.assertRaises(ValueError):
            build_character_columns("XX", "hiragana", "upper")

    def test_invalid_alphabet_preference_is_rejected(self):
        with self.assertRaises(ValueError):
            build_character_columns("US", "hiragana", "both")

    def test_non_boolean_category_selection_is_rejected(self):
        with self.assertRaises(ValueError):
            build_character_columns("US", "hiragana", "upper", "symbol", False)


if __name__ == "__main__":
    unittest.main()
