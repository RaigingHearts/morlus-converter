import unittest

import pandas as pd

from main import Application, CodeMapper, split_entry_cell


class BracketedProsignTokenTests(unittest.TestCase):
    def setUp(self):
        self.mapping = {
            "B": "B-code",
            "T": "T-code",
            "[BT]": "BT-code",
        }

    def encode(self, text, mapping=None):
        return Application.to_code(None, text, mapping or self.mapping, " | ")

    def test_plain_letters_are_mapped_individually(self):
        self.assertEqual(self.encode("BT"), "B-code | T-code")

    def test_explicit_bracketed_prosign_is_mapped_as_one_token(self):
        self.assertEqual(self.encode("[BT]"), "BT-code")

    def test_bracketed_token_can_be_adjacent_to_plain_text(self):
        self.assertEqual(self.encode("X[BT]Y"), "X | BT-code | Y")

    def test_unregistered_bracketed_text_is_preserved_character_by_character(self):
        self.assertEqual(self.encode("[ZZ]"), "[ | Z | Z | ]")

    def test_token_is_not_recognized_when_not_in_active_mapping(self):
        mapping = {"B": "B-code", "T": "T-code"}
        self.assertEqual(self.encode("[BT]", mapping), "[ | B-code | T-code | ]")


class DatasetEntryLookupTests(unittest.TestCase):
    def make_mapper(self, rows):
        mapper = CodeMapper.__new__(CodeMapper)
        mapper.df = pd.DataFrame(rows)
        return mapper

    def test_composite_prosign_cell_exposes_each_explicit_token(self):
        self.assertEqual(
            split_entry_cell('"[Esc]"/"[VA]"'),
            ["[Esc]", "[VA]"],
        )

    def test_composite_prosign_tokens_resolve_to_their_shared_cell_code(self):
        mapper = self.make_mapper([{
            "colm1_US_number_key": "None",
            "colm2_US_upper_key": "None",
            "colm3_US_lower_key": "None",
            "colm4_US_symbol_key": "None",
            "colm5_US_prosign_key": '"[Esc]"/"[VA]"',
            "colm18_value_v7morlus": "shared-code",
        }])
        self.assertEqual(
            mapper.resolve_entry(
                "[VA]", "US", ["colm5_US_prosign_key"],
                "colm18_value_v7morlus",
            ),
            "shared-code",
        )

    def test_entry_index_preserves_both_tokens_and_their_source_column(self):
        mapper = self.make_mapper([{
            "colm1_US_number_key": "None",
            "colm2_US_upper_key": "None",
            "colm3_US_lower_key": "None",
            "colm4_US_symbol_key": "None",
            "colm5_US_prosign_key": '"[Esc]"/"[VA]"',
            "colm18_value_v7morlus": "shared-code",
        }])
        index = mapper.build_entry_index("US", "colm18_value_v7morlus")
        self.assertEqual(len(index["[Esc]"]), 1)
        self.assertEqual(len(index["[VA]"]), 1)
        self.assertEqual(index["[VA]"][0]["column"], "colm5_US_prosign_key")
        self.assertEqual(index["[VA]"][0]["code"], "shared-code")

    def test_entry_in_non_selected_column_is_rejected(self):
        mapper = self.make_mapper([{
            "colm1_US_number_key": "None",
            "colm2_US_upper_key": "None",
            "colm3_US_lower_key": "None",
            "colm4_US_symbol_key": "None",
            "colm5_US_prosign_key": "[BT]",
            "colm18_value_v7morlus": "bt-code",
        }])
        with self.assertRaisesRegex(ValueError, "non-selected"):
            mapper.resolve_entry(
                "[BT]", "US", ["colm4_US_symbol_key"],
                "colm18_value_v7morlus",
            )

    def test_duplicate_kana_entry_resolves_only_in_selected_kana_column(self):
        mapper = self.make_mapper([{
            "colm7_JP_number_key": "None",
            "colm8_JP_upper_key": "None",
            "colm9_JP_lower_key": "None",
            "colm10_JP_overlapsymbol_key": "None",
            "colm11_JP_symbol_key": "None",
            "colm12_JP_hiragana_key": "ヵ",
            "colm13_JP_katakana_key": "ヵ",
            "colm14_JP_prosign_key": "None",
            "colm18_value_v7morlus": "kana-code",
        }])
        self.assertEqual(
            mapper.resolve_entry(
                "ヵ", "JP", ["colm12_JP_hiragana_key"],
                "colm18_value_v7morlus",
            ),
            "kana-code",
        )

    def test_multiple_active_matches_are_rejected_as_ambiguous(self):
        mapper = self.make_mapper([{
            "colm7_JP_number_key": "None",
            "colm8_JP_upper_key": "None",
            "colm9_JP_lower_key": "None",
            "colm10_JP_overlapsymbol_key": "None",
            "colm11_JP_symbol_key": "None",
            "colm12_JP_hiragana_key": "ヵ",
            "colm13_JP_katakana_key": "ヵ",
            "colm14_JP_prosign_key": "None",
            "colm18_value_v7morlus": "kana-code",
        }])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            mapper.resolve_entry(
                "ヵ", "JP",
                ["colm12_JP_hiragana_key", "colm13_JP_katakana_key"],
                "colm18_value_v7morlus",
            )

    def test_conversion_uses_dataset_resolver_before_mapping_fallback(self):
        mapping = {"B": "B-code", "T": "T-code"}
        resolver = lambda entry: "BT-code" if entry == "[BT]" else None
        self.assertEqual(
            Application.to_code(None, "[BT]BT", mapping, " | ", resolver),
            "BT-code | B-code | T-code",
        )


    def test_us_half_width_space_is_always_active_when_prosigns_are_selected(self):
        mapper = self.make_mapper([{
            "colm1_US_number_key": "None",
            "colm2_US_upper_key": "None",
            "colm3_US_lower_key": "None",
            "colm4_US_symbol_key": " ",
            "colm5_US_prosign_key": "None",
            "colm18_value_v7morlus": "space-code",
        }])
        index = mapper.build_entry_index("US", "colm18_value_v7morlus")
        active_columns = [
            "colm1_US_number_key",
            "colm2_US_upper_key",
            "colm5_US_prosign_key",
            "always_US_whitespace_key",
        ]
        self.assertEqual(
            mapper.resolve_entry(
                " ", "US", active_columns, "colm18_value_v7morlus", index
            ),
            "space-code",
        )
        self.assertEqual(index[" "][0]["column"], "always_US_whitespace_key")
        self.assertEqual(index[" "][0]["source_column"], "colm4_US_symbol_key")

    def test_jp_full_width_space_is_always_active_when_prosigns_are_selected(self):
        mapper = self.make_mapper([{
            "colm7_JP_number_key": "None",
            "colm8_JP_upper_key": "None",
            "colm9_JP_lower_key": "None",
            "colm10_JP_overlapsymbol_key": "None",
            "colm11_JP_symbol_key": "　",
            "colm12_JP_hiragana_key": "None",
            "colm13_JP_katakana_key": "None",
            "colm14_JP_prosign_key": "None",
            "colm18_value_v7morlus": "full-width-space-code",
        }])
        index = mapper.build_entry_index("JP", "colm18_value_v7morlus")
        active_columns = [
            "colm7_JP_number_key",
            "colm8_JP_upper_key",
            "colm10_JP_overlapsymbol_key",
            "colm14_JP_prosign_key",
            "colm12_JP_hiragana_key",
            "always_JP_whitespace_key",
        ]
        self.assertEqual(
            mapper.resolve_entry(
                "　", "JP", active_columns, "colm18_value_v7morlus", index
            ),
            "full-width-space-code",
        )
        self.assertEqual(index["　"][0]["column"], "always_JP_whitespace_key")
        self.assertEqual(index["　"][0]["source_column"], "colm11_JP_symbol_key")

    def test_space_prosign_remains_in_the_prosign_category(self):
        mapper = self.make_mapper([{
            "colm1_US_number_key": "None",
            "colm2_US_upper_key": "None",
            "colm3_US_lower_key": "None",
            "colm4_US_symbol_key": "None",
            "colm5_US_prosign_key": "[Space]",
            "colm18_value_v7morlus": "space-prosign-code",
        }])
        index = mapper.build_entry_index("US", "colm18_value_v7morlus")
        self.assertEqual(index["[Space]"][0]["column"], "colm5_US_prosign_key")
        with self.assertRaisesRegex(ValueError, "non-selected"):
            mapper.resolve_entry(
                "[Space]", "US",
                ["colm1_US_number_key", "colm2_US_upper_key",
                 "colm4_US_symbol_key", "always_US_whitespace_key"],
                "colm18_value_v7morlus", index,
            )

    def test_active_entry_columns_add_only_the_virtual_whitespace_category(self):
        from main import build_active_entry_columns

        selected = ["colm1_US_number_key", "colm5_US_prosign_key"]
        self.assertEqual(
            build_active_entry_columns("US", selected),
            selected + ["always_US_whitespace_key"],
        )
        self.assertEqual(selected, ["colm1_US_number_key", "colm5_US_prosign_key"])


if __name__ == "__main__":
    unittest.main()
