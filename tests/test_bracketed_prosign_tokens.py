import unittest

import pandas as pd

from main import Application, CodeMapper, split_entry_cell, validate_overlap_flags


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
        self.assertEqual(self.encode("BT"), "B-code | T-code | ")

    def test_trailing_line_endings_are_not_encoded_as_keycontrol(self):
        mapping = {
            "A": "letter-code",
            "\r": "carriage-return-code",
            "\n": "return-code",
        }
        self.assertEqual(
            Application.to_code(None, "A\r\n", mapping, " | "),
            "letter-code | ",
        )
        self.assertEqual(
            Application.to_code(None, "\r\n", mapping, " | "),
            "",
        )

    def test_nonempty_conversions_append_separator_after_final_token(self):
        mapping = {
            "A": "letter-code",
            "a": "lowercase-code",
            "1": "number-code",
            "!": "symbol-code",
            "あ": "kana-code",
            "[SOS]": "prosign-code",
            "[Tab]": "keycontrol-code",
            " ": "space-code",
        }
        message = "Aa1!あ[SOS][Tab] "
        expected = (
            "letter-code | lowercase-code | number-code | symbol-code | "
            "kana-code | prosign-code | keycontrol-code | space-code | "
        )
        self.assertEqual(
            Application.to_code(None, message, mapping, " | "), expected
        )
        self.assertEqual(Application.to_code(None, "", mapping, " | "), "")

    def test_explicit_bracketed_prosign_is_mapped_as_one_token(self):
        self.assertEqual(self.encode("[BT]"), "BT-code | ")

    def test_bracketed_token_can_be_adjacent_to_plain_text(self):
        self.assertEqual(self.encode("X[BT]Y"), "X | BT-code | Y | ")

    def test_unregistered_bracketed_text_is_preserved_character_by_character(self):
        self.assertEqual(self.encode("[ZZ]"), "[ | Z | Z | ] | ")

    def test_token_is_not_recognized_when_not_in_active_mapping(self):
        mapping = {"B": "B-code", "T": "T-code"}
        self.assertEqual(self.encode("[BT]", mapping), "[ | B-code | T-code | ] | ")


class DatasetEntryLookupTests(unittest.TestCase):
    def make_mapper(self, rows):
        mapper = CodeMapper.__new__(CodeMapper)
        mapper.df = pd.DataFrame(rows)
        # Keep compact fixtures compatible with the expanded dataset schema.
        for column in (
            "colm13_US_keycontrol_key",
            "colm21_JP_keycontrol_key",
        ):
            if column not in mapper.df.columns:
                mapper.df[column] = "None"
        return mapper

    def test_composite_prosign_cell_exposes_each_explicit_token(self):
        self.assertEqual(
            split_entry_cell('"[Esc]"/"[VA]"'),
            ["[Esc]", "[VA]"],
        )

    def test_composite_prosign_tokens_resolve_to_their_shared_cell_code(self):
        mapper = self.make_mapper([{
            "colm5_US_number_key": "None",
            "colm9_US_upper_key": "None",
            "colm10_US_lower_key": "None",
            "colm11_US_symbol_key": "None",
            "colm12_US_prosign_key": '"[Esc]"/"[VA]"',
            "colm7_US_whitespace_key": "None",
            "colm2_value_v7morlus": "shared-code",
        }])
        self.assertEqual(
            mapper.resolve_entry(
                "[VA]", "US", ["colm12_US_prosign_key"],
                "colm2_value_v7morlus",
            ),
            "shared-code",
        )

    def test_entry_index_preserves_both_tokens_and_their_source_column(self):
        mapper = self.make_mapper([{
            "colm5_US_number_key": "None",
            "colm9_US_upper_key": "None",
            "colm10_US_lower_key": "None",
            "colm11_US_symbol_key": "None",
            "colm12_US_prosign_key": '"[Esc]"/"[VA]"',
            "colm7_US_whitespace_key": "None",
            "colm2_value_v7morlus": "shared-code",
        }])
        index = mapper.build_entry_index("US", "colm2_value_v7morlus")
        self.assertEqual(len(index["[Esc]"]), 1)
        self.assertEqual(len(index["[VA]"]), 1)
        self.assertEqual(index["[VA]"][0]["column"], "colm12_US_prosign_key")
        self.assertEqual(index["[VA]"][0]["code"], "shared-code")

    def test_entry_in_non_selected_column_is_rejected(self):
        mapper = self.make_mapper([{
            "colm5_US_number_key": "None",
            "colm9_US_upper_key": "None",
            "colm10_US_lower_key": "None",
            "colm11_US_symbol_key": "None",
            "colm12_US_prosign_key": "[BT]",
            "colm7_US_whitespace_key": "None",
            "colm2_value_v7morlus": "bt-code",
        }])
        with self.assertRaisesRegex(ValueError, "non-selected"):
            mapper.resolve_entry(
                "[BT]", "US", ["colm11_US_symbol_key"],
                "colm2_value_v7morlus",
            )

    def test_duplicate_kana_entry_resolves_only_in_selected_kana_column(self):
        mapper = self.make_mapper([{
            "colm6_JP_number_key": "None",
            "colm14_JP_upper_key": "None",
            "colm15_JP_lower_key": "None",
            "colm16_JP_overlapsymbol_key": "None",
            "colm17_JP_symbol_key": "None",
            "colm18_JP_hiragana_key": "ヵ",
            "colm19_JP_katakana_key": "ヵ",
            "colm20_JP_prosign_key": "None",
            "colm8_JP_whitespace_key": "None",
            "colm2_value_v7morlus": "kana-code",
        }])
        self.assertEqual(
            mapper.resolve_entry(
                "ヵ", "JP", ["colm18_JP_hiragana_key"],
                "colm2_value_v7morlus",
            ),
            "kana-code",
        )

    def test_multiple_active_matches_are_rejected_as_ambiguous(self):
        mapper = self.make_mapper([{
            "colm6_JP_number_key": "None",
            "colm14_JP_upper_key": "None",
            "colm15_JP_lower_key": "None",
            "colm16_JP_overlapsymbol_key": "None",
            "colm17_JP_symbol_key": "None",
            "colm18_JP_hiragana_key": "ヵ",
            "colm19_JP_katakana_key": "ヵ",
            "colm20_JP_prosign_key": "None",
            "colm8_JP_whitespace_key": "None",
            "colm2_value_v7morlus": "kana-code",
        }])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            mapper.resolve_entry(
                "ヵ", "JP",
                ["colm18_JP_hiragana_key", "colm19_JP_katakana_key"],
                "colm2_value_v7morlus",
            )

    def test_conversion_uses_dataset_resolver_before_mapping_fallback(self):
        mapping = {"B": "B-code", "T": "T-code"}
        resolver = lambda entry: "BT-code" if entry == "[BT]" else None
        self.assertEqual(
            Application.to_code(None, "[BT]BT", mapping, " | ", resolver),
            "BT-code | B-code | T-code | ",
        )


    def test_us_half_width_space_is_always_active_when_prosigns_are_selected(self):
        mapper = self.make_mapper([{
            "colm5_US_number_key": "None",
            "colm9_US_upper_key": "None",
            "colm10_US_lower_key": "None",
            "colm11_US_symbol_key": "None",
            "colm12_US_prosign_key": "None",
            "colm7_US_whitespace_key": " ",
            "colm2_value_v7morlus": "space-code",
        }])
        index = mapper.build_entry_index("US", "colm2_value_v7morlus")
        active_columns = [
            "colm5_US_number_key",
            "colm9_US_upper_key",
            "colm12_US_prosign_key",
            "colm7_US_whitespace_key",
        ]
        self.assertEqual(
            mapper.resolve_entry(
                " ", "US", active_columns, "colm2_value_v7morlus", index
            ),
            "space-code",
        )
        self.assertEqual(index[" "][0]["column"], "colm7_US_whitespace_key")
        self.assertEqual(index[" "][0]["source_column"], "colm7_US_whitespace_key")

    def test_jp_full_width_space_is_always_active_when_prosigns_are_selected(self):
        mapper = self.make_mapper([{
            "colm6_JP_number_key": "None",
            "colm14_JP_upper_key": "None",
            "colm15_JP_lower_key": "None",
            "colm16_JP_overlapsymbol_key": "None",
            "colm17_JP_symbol_key": "None",
            "colm18_JP_hiragana_key": "None",
            "colm19_JP_katakana_key": "None",
            "colm20_JP_prosign_key": "None",
            "colm8_JP_whitespace_key": "　",
            "colm2_value_v7morlus": "full-width-space-code",
        }])
        index = mapper.build_entry_index("JP", "colm2_value_v7morlus")
        active_columns = [
            "colm6_JP_number_key",
            "colm14_JP_upper_key",
            "colm16_JP_overlapsymbol_key",
            "colm20_JP_prosign_key",
            "colm18_JP_hiragana_key",
            "colm8_JP_whitespace_key",
        ]
        self.assertEqual(
            mapper.resolve_entry(
                "　", "JP", active_columns, "colm2_value_v7morlus", index
            ),
            "full-width-space-code",
        )
        self.assertEqual(index["　"][0]["column"], "colm8_JP_whitespace_key")
        self.assertEqual(index["　"][0]["source_column"], "colm8_JP_whitespace_key")

    def test_space_prosign_remains_in_the_prosign_category(self):
        mapper = self.make_mapper([{
            "colm5_US_number_key": "None",
            "colm9_US_upper_key": "None",
            "colm10_US_lower_key": "None",
            "colm11_US_symbol_key": "None",
            "colm12_US_prosign_key": "[Space]",
            "colm7_US_whitespace_key": "None",
            "colm2_value_v7morlus": "space-prosign-code",
        }])
        index = mapper.build_entry_index("US", "colm2_value_v7morlus")
        self.assertEqual(index["[Space]"][0]["column"], "colm12_US_prosign_key")
        with self.assertRaisesRegex(ValueError, "non-selected"):
            mapper.resolve_entry(
                "[Space]", "US",
                ["colm5_US_number_key", "colm9_US_upper_key",
                 "colm11_US_symbol_key", "colm7_US_whitespace_key"],
                "colm2_value_v7morlus", index,
            )

    def test_repository_dataset_uses_dedicated_whitespace_columns(self):
        import os

        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "v7morlus_dataset_TSV.txt",
        )
        mapper = CodeMapper(dataset_path)
        self.assertIn("colm7_US_whitespace_key", mapper.df.columns)
        self.assertIn("colm8_JP_whitespace_key", mapper.df.columns)
        self.assertEqual(mapper.df.iloc[831]["colm7_US_whitespace_key"], " ")
        self.assertEqual(mapper.df.iloc[831]["colm8_JP_whitespace_key"], "　")
        self.assertEqual(mapper.df.iloc[831]["colm11_US_symbol_key"], "None")
        self.assertEqual(mapper.df.iloc[831]["colm17_JP_symbol_key"], "None")

        us_index = mapper.build_entry_index("US", "colm2_value_v7morlus")
        jp_index = mapper.build_entry_index("JP", "colm2_value_v7morlus")
        self.assertEqual(us_index[" "][0]["column"], "colm7_US_whitespace_key")
        self.assertEqual(jp_index["　"][0]["column"], "colm8_JP_whitespace_key")
        self.assertEqual(
            mapper.resolve_entry(
                " ", "US", ["colm7_US_whitespace_key"],
                "colm2_value_v7morlus", us_index,
            ),
            "[　]",
        )
        self.assertEqual(
            mapper.resolve_entry(
                "　", "JP", ["colm8_JP_whitespace_key"],
                "colm2_value_v7morlus", jp_index,
            ),
            "[　]",
        )

        from main import build_active_entry_columns
        us_columns = build_active_entry_columns(
            "US", ["colm5_US_number_key", "colm9_US_upper_key"]
        )
        jp_columns = build_active_entry_columns(
            "JP", ["colm6_JP_number_key", "colm14_JP_upper_key"]
        )
        us_reverse = mapper.build_reverse_mapping(
            "US", us_columns, "colm2_value_v7morlus"
        )
        jp_reverse = mapper.build_reverse_mapping(
            "JP", jp_columns, "colm2_value_v7morlus"
        )
        whitespace_code = mapper.df.iloc[831]["colm2_value_v7morlus"]
        self.assertEqual(us_reverse[whitespace_code], " ")
        self.assertEqual(jp_reverse[whitespace_code], "　")
        self.assertEqual(
            Application.to_text(None, whitespace_code, us_reverse, "！！ "), " "
        )
        self.assertEqual(
            Application.to_text(None, whitespace_code, jp_reverse, "！！ "), "　"
        )

    def test_reverse_mapping_restores_us_half_width_space(self):
        mapper = self.make_mapper([{
            "colm5_US_number_key": "None",
            "colm9_US_upper_key": "None",
            "colm10_US_lower_key": "None",
            "colm11_US_symbol_key": "None",
            "colm12_US_prosign_key": "None",
            "colm7_US_whitespace_key": " ",
            "colm2_value_v7morlus": "space-code",
        }])
        from main import build_active_entry_columns
        reverse_columns = build_active_entry_columns(
            "US", ["colm5_US_number_key", "colm9_US_upper_key"]
        )
        mapping = mapper.build_reverse_mapping(
            "US", reverse_columns, "colm2_value_v7morlus"
        )
        self.assertEqual(mapping["space-code"], " ")
        self.assertEqual(Application.to_text(None, "space-code", mapping, " | "), " ")

    def test_reverse_mapping_restores_jp_full_width_space(self):
        mapper = self.make_mapper([{
            "colm6_JP_number_key": "None",
            "colm14_JP_upper_key": "None",
            "colm15_JP_lower_key": "None",
            "colm16_JP_overlapsymbol_key": "None",
            "colm17_JP_symbol_key": "None",
            "colm18_JP_hiragana_key": "None",
            "colm19_JP_katakana_key": "None",
            "colm20_JP_prosign_key": "None",
            "colm8_JP_whitespace_key": "　",
            "colm2_value_v7morlus": "full-width-space-code",
        }])
        from main import build_active_entry_columns
        reverse_columns = build_active_entry_columns(
            "JP", ["colm6_JP_number_key", "colm14_JP_upper_key"]
        )
        mapping = mapper.build_reverse_mapping(
            "JP", reverse_columns, "colm2_value_v7morlus"
        )
        self.assertEqual(mapping["full-width-space-code"], "　")
        self.assertEqual(
            Application.to_text(None, "full-width-space-code", mapping, " | "), "　"
        )

    def test_whitespace_reverse_mapping_is_independent_of_symbol_and_prosign_selection(self):
        mapper = self.make_mapper([{
            "colm5_US_number_key": "None",
            "colm9_US_upper_key": "None",
            "colm10_US_lower_key": "None",
            "colm11_US_symbol_key": "None",
            "colm12_US_prosign_key": "None",
            "colm7_US_whitespace_key": " ",
            "colm2_value_v7morlus": "space-code",
        }])
        from main import build_active_entry_columns
        for selected in ([], ["colm11_US_symbol_key"], ["colm12_US_prosign_key"],
                         ["colm11_US_symbol_key", "colm12_US_prosign_key"]):
            columns = build_active_entry_columns("US", selected)
            mapping = mapper.build_reverse_mapping(
                "US", columns, "colm2_value_v7morlus"
            )
            self.assertEqual(mapping["space-code"], " ")

    def test_active_entry_columns_add_physical_whitespace_column(self):
        from main import build_active_entry_columns

        selected = ["colm5_US_number_key", "colm12_US_prosign_key"]
        self.assertEqual(
            build_active_entry_columns("US", selected),
            selected + ["colm7_US_whitespace_key"],
        )
        self.assertEqual(
            build_active_entry_columns("JP", ["colm6_JP_number_key", "colm20_JP_prosign_key"]),
            ["colm6_JP_number_key", "colm20_JP_prosign_key", "colm8_JP_whitespace_key"],
        )
        self.assertEqual(selected, ["colm5_US_number_key", "colm12_US_prosign_key"])


    def test_repository_dataset_metadata_rows_match_header_width(self):
        import os

        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "v7morlus_dataset_TSV.txt",
        )
        with open(dataset_path, "r", encoding="utf-8") as dataset_file:
            metadata_rows = [dataset_file.readline().rstrip("\r\n") for _ in range(4)]

        field_counts = [len(row.split("\t")) for row in metadata_rows]
        self.assertEqual(field_counts, [23, 23, 23, 23])

    def test_repository_dataset_separates_keycontrol_tokens_from_prosigns(self):
        import os

        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "v7morlus_dataset_TSV.txt",
        )
        mapper = CodeMapper(dataset_path)
        self.assertIn("colm13_US_keycontrol_key", mapper.df.columns)
        self.assertIn("colm21_JP_keycontrol_key", mapper.df.columns)

        expected = {
            "840": "[Ret]",
            "841": "[Esc]",
            "842": "[BaSp]",
            "843": "[Space]",
            "844": "[IME]",
            "845": "[US-JP]",
            "846": "[Shift]",
            "847": "[→]",
            "848": "[←]",
            "849": "[↑]",
            "850": "[↓]",
            "851": "[Tab]",
        }
        for dataset_index, token in expected.items():
            row = mapper.df[mapper.df["colm0_index"] == dataset_index].iloc[0]
            self.assertEqual(row["colm13_US_keycontrol_key"], token)
            expected_prosign = "[VA]" if dataset_index == "841" else "None"
            self.assertEqual(row["colm12_US_prosign_key"], expected_prosign)

        shared_code_row = mapper.df[mapper.df["colm0_index"] == "841"].iloc[0]
        self.assertEqual(shared_code_row["colm12_US_prosign_key"], "[VA]")
        self.assertEqual(shared_code_row["colm13_US_keycontrol_key"], "[Esc]")
        self.assertEqual(shared_code_row["colm21_JP_keycontrol_key"], "None")

    def test_keycontrol_entry_index_and_selector_enforcement(self):
        import os
        from main import build_active_entry_columns, build_character_columns

        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "v7morlus_dataset_TSV.txt",
        )
        mapper = CodeMapper(dataset_path)
        code_column = "colm1_value_standardmorlus"
        index = mapper.build_entry_index("US", code_column)
        self.assertEqual(index["[Esc]"][0]["column"], "colm13_US_keycontrol_key")
        columns = build_character_columns(
            "US", "hiragana", "upper",
            symbol_enabled=False, prosign_enabled=False, keycontrol_enabled=True,
        )
        active = build_active_entry_columns("US", columns)
        self.assertEqual(
            mapper.resolve_entry("[Esc]", "US", active, code_column, index),
            "...-.-",
        )
        with self.assertRaisesRegex(ValueError, "non-selected"):
            mapper.resolve_entry(
                "[Esc]", "US",
                build_active_entry_columns(
                    "US", build_character_columns(
                        "US", "hiragana", "upper",
                        symbol_enabled=False, prosign_enabled=True,
                    )
                ),
                code_column, index,
            )

    def test_repository_row_105_morse_values_are_separate_tsv_fields(self):
        import os

        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "v7morlus_dataset_TSV.txt",
        )
        with open(dataset_path, "r", encoding="utf-8") as dataset_file:
            data_lines = dataset_file.read().splitlines()[4:]
        row = next(line.split("\t") for line in data_lines if line.split("\t", 1)[0] == "105")

        self.assertEqual(row[1], "-.-../..")
        self.assertEqual(row[2], "んあんあっ／／／あっ")
        self.assertEqual(len(row), 22)


    def test_repository_overlap_flags_match_entry_columns(self):
        import os

        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "v7morlus_dataset_TSV.txt",
        )
        mapper = CodeMapper(dataset_path)
        self.assertEqual(validate_overlap_flags(mapper.df), [])

        # Whitespace columns H/I are included in the overlap-flag groups.
        whitespace_row = mapper.df[mapper.df["colm0_index"] == "832"].iloc[0]
        self.assertEqual(whitespace_row["colm7_US_whitespace_key"], " ")
        self.assertEqual(whitespace_row["colm8_JP_whitespace_key"], "　")

    def test_overlap_flag_validator_reports_missing_stale_and_invalid_columns(self):
        dataframe = pd.DataFrame([{
            "colm0_index": "test-row",
            "colm5_US_number_key": "1",
            "colm7_US_whitespace_key": "None",
            "colm9_US_upper_key": "None",
            "colm10_US_lower_key": "None",
            "colm11_US_symbol_key": "None",
            "colm12_US_prosign_key": "None",
            "colm13_US_keycontrol_key": "None",
            "colm3_US_overlap_flag": "H X",
            "colm6_JP_number_key": "None",
            "colm8_JP_whitespace_key": "None",
            "colm14_JP_upper_key": "None",
            "colm15_JP_lower_key": "None",
            "colm16_JP_overlapsymbol_key": "None",
            "colm17_JP_symbol_key": "None",
            "colm18_JP_hiragana_key": "None",
            "colm19_JP_katakana_key": "None",
            "colm20_JP_prosign_key": "None",
            "colm21_JP_keycontrol_key": "None",
            "colm4_JP_overlap_flag": "- - - - - - - -",
            "colm1_value_standardmorlus": "test-code",
            "colm2_value_v7morlus": "test-v7-code",
        }])

        # The source file's explanatory reference section is not mapping data.
        reference_row = dataframe.iloc[0].copy()
        reference_row["colm0_index"] = "参照元資料"
        reference_row["colm10_US_lower_key"] = "reference text"
        reference_row["colm1_value_standardmorlus"] = "None"
        reference_row["colm2_value_v7morlus"] = "None"
        dataframe.loc[len(dataframe)] = reference_row

        issues = validate_overlap_flags(dataframe)
        us_issue = next(issue for issue in issues if issue["language"] == "US")
        self.assertEqual(us_issue["missing_flags"], ["F"])
        self.assertEqual(us_issue["stale_flags"], ["H", "X"])
        self.assertEqual(us_issue["invalid_flags"], ["X"])
        self.assertEqual(us_issue["dataset_index"], "test-row")


    def test_overlap_flag_validator_handles_nan_pd_na_and_whitespace(self):
        dataframe = pd.DataFrame([{
            "colm0_index": "missing-values-row",
            "colm1_value_standardmorlus": "test-code",
            "colm2_value_v7morlus": "test-v7-code",
            "colm3_US_overlap_flag": "F H",
            "colm4_JP_overlap_flag": pd.NA,
            "colm5_US_number_key": "1",
            "colm6_JP_number_key": pd.NA,
            "colm7_US_whitespace_key": " ",
            "colm8_JP_whitespace_key": pd.NA,
            "colm9_US_upper_key": float("nan"),
            "colm10_US_lower_key": pd.NA,
            "colm11_US_symbol_key": float("nan"),
            "colm12_US_prosign_key": pd.NA,
            "colm13_US_keycontrol_key": float("nan"),
            "colm14_JP_upper_key": pd.NA,
            "colm15_JP_lower_key": float("nan"),
            "colm16_JP_overlapsymbol_key": pd.NA,
            "colm17_JP_symbol_key": float("nan"),
            "colm18_JP_hiragana_key": pd.NA,
            "colm19_JP_katakana_key": float("nan"),
            "colm20_JP_prosign_key": pd.NA,
            "colm21_JP_keycontrol_key": float("nan"),
        }])

        self.assertEqual(validate_overlap_flags(dataframe), [])

    def test_realistic_us_message_resolves_symbols_and_prosigns_together(self):
        import os
        from main import build_active_entry_columns, build_character_columns

        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "v7morlus_dataset_TSV.txt",
        )
        mapper = CodeMapper(dataset_path)
        columns = build_character_columns(
            "US", "hiragana", "upper",
            symbol_enabled=True, prosign_enabled=True,
        )
        active_columns = build_active_entry_columns("US", columns)
        code_column = "colm2_value_v7morlus"
        mapping = mapper.build_mapping("US", columns, code_column)
        entry_index = mapper.build_entry_index("US", code_column)

        def resolve(entry):
            return mapper.resolve_entry(
                entry, "US", active_columns, code_column, entry_index
            )

        message = "[SOS] [SOS] N-126.83.27 W-219.74.83 [BT] PLEASE HELP ME [VA]"
        output = Application.to_code(None, message, mapping, "！！ ", resolve)
        output_units = output.split("！！ ")
        self.assertTrue(output)
        self.assertTrue(output.endswith("！！ "))
        self.assertIn(resolve("[SOS]"), output_units)
        self.assertIn(resolve("[BT]"), output_units)
        self.assertIn(resolve("[VA]"), output_units)
        self.assertIn(resolve("."), output_units)
        self.assertIn(resolve("-"), output_units)


    def test_final_keycontrol_code_roundtrips_with_terminal_separator(self):
        import os
        from main import build_active_entry_columns, build_character_columns

        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "v7morlus_dataset_TSV.txt",
        )
        mapper = CodeMapper(dataset_path)
        code_column = "colm2_value_v7morlus"
        columns = build_character_columns(
            "US", "hiragana", "lower",
            symbol_enabled=True, prosign_enabled=False, keycontrol_enabled=True,
        )
        active_columns = build_active_entry_columns("US", columns)
        forward_mapping = mapper.build_mapping("US", columns, code_column)
        entry_index = mapper.build_entry_index("US", code_column)

        def resolve(entry):
            return mapper.resolve_entry(
                entry, "US", active_columns, code_column, entry_index
            )

        reverse_mapping = mapper.build_reverse_mapping(
            "US", active_columns, code_column
        )
        message = "[Tab][Ret]"
        separator = "！！ "
        encoded = Application.to_code(
            None, message, forward_mapping, separator, resolve
        )

        # Every encoded token, including the final one, has a separator.
        self.assertTrue(encoded.endswith(separator))
        self.assertEqual(
            Application.to_text(None, encoded, reverse_mapping, separator),
            message,
        )
        # Reverse conversion remains compatible with older output lacking it.
        encoded_without_terminal_separator = encoded[:-len(separator)]
        self.assertEqual(
            Application.to_text(
                None, encoded_without_terminal_separator, reverse_mapping, separator
            ),
            message,
        )



if __name__ == "__main__":
    unittest.main()
