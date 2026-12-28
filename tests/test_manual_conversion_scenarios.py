"""End-to-end conversion scenarios based on the manual radio-message checks."""

import os
import unittest

from main import (
    Application,
    CodeMapper,
    build_active_entry_columns,
    build_character_columns,
)


DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "v7morlus_dataset_TSV.txt",
)
SEPARATOR = "！！ "
V7_CODE_COLUMN = "colm2_value_v7morlus"
STANDARD_CODE_COLUMN = "colm1_value_standardmorlus"


class ManualConversionScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapper = CodeMapper(DATASET_PATH)

    def convert_round_trip(
        self,
        message,
        language,
        code_column=V7_CODE_COLUMN,
        kana_preference="katakana",
        symbol_enabled=True,
        prosign_enabled=False,
        keycontrol_enabled=False,
    ):
        """Run the dataset-backed forward/reverse path used by the GUI."""
        character_columns = build_character_columns(
            language,
            kana_preference=kana_preference,
            alphabet_preference="upper",
            symbol_enabled=symbol_enabled,
            prosign_enabled=prosign_enabled,
            keycontrol_enabled=keycontrol_enabled,
        )
        active_columns = build_active_entry_columns(
            language, character_columns
        )
        entry_index = self.mapper.build_entry_index(
            language, code_column
        )
        forward_mapping = self.mapper.build_mapping(
            language, character_columns, code_column
        )

        def resolve_entry(entry):
            return self.mapper.resolve_entry(
                entry,
                language,
                active_columns,
                code_column,
                entry_index,
            )

        encoded = Application.to_code(
            None, message, forward_mapping, SEPARATOR, resolve_entry
        )
        reverse_mapping = self.mapper.build_reverse_mapping(
            language, active_columns, code_column
        )
        decoded = Application.to_text(
            None, encoded, reverse_mapping, SEPARATOR
        )
        return encoded, decoded

    def test_english_radio_message_scenarios_round_trip(self):
        scenarios = {
            "self_cq": "CQ CQ CQ DE JA1ABC JA1ABC K",
            "reply": (
                "JA1ABC DE JH2XYZ UR RST 599 599 "
                "QTH TOKYO TOKYO BK"
            ),
            "english_pangram_and_digits": (
                "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG "
                "1234567890 AR"
            ),
            "numbers_and_symbols": (
                "TEST 01234 56789 BT AB/CD? EF, GH. IJK= AR"
            ),
        }

        for name, message in scenarios.items():
            with self.subTest(scenario=name):
                encoded, decoded = self.convert_round_trip(message, "US")
                self.assertTrue(encoded.endswith(SEPARATOR))
                self.assertEqual(decoded, message)

    def test_japanese_katakana_message_scenarios_round_trip(self):
        scenarios = {
            "ordinary_message": (
                "ホレ ホンジツ ハ セイテン ナリ "
                "チヨウシ ハ イカガ デスカ ラタ"
            ),
            "iroha_pangram": (
                "ホレ イロハニホヘト チリヌルヲ ワカヨタレソ "
                "ツネナラム ウヰノオクヤマ ケフコエテ "
                "アサキユメミシ ヱヒモセスン ラタ"
            ),
        }

        for name, message in scenarios.items():
            with self.subTest(scenario=name):
                encoded, decoded = self.convert_round_trip(message, "JP")
                self.assertTrue(encoded.endswith(SEPARATOR))
                self.assertEqual(decoded, message)

    def test_japanese_parenthesis_collision_is_recorded_explicitly(self):
        # The opening full-width parenthesis and Japanese ル share a code
        # in the current dataset. Reverse lookup therefore emits
        # ル for this code. This is a documented collision scenario, not a
        # claim that the original punctuation can be recovered losslessly.
        message = (
            "ホレ ガギグゲゴ パピプペポ "
            "（１２３４５） ６７８９０ ー 、 。 ラタ"
        )
        expected_decoded = (
            "ホレ ガギグゲゴ パピプペポ "
            "ル１２３４５） ６７８９０ ー 、 。 ラタ"
        )

        encoded, decoded = self.convert_round_trip(message, "JP")

        self.assertTrue(encoded.endswith(SEPARATOR))
        self.assertEqual(decoded, expected_decoded)

    def test_shared_code_collision_priorities_are_explicit(self):
        # The dataset deliberately keeps US/JP symbols in their paired row,
        # while other categories may also use the same code. Forward encoding
        # accepts each selected entry; reverse lookup follows selected-column
        # order and therefore cannot restore every original entry.

        for code_column, expected_code in (
            (V7_CODE_COLUMN, "んあんっあ"),
            (STANDARD_CODE_COLUMN, "-.--."),
        ):
            with self.subTest(code_column=code_column, language="US-prosign"):
                encoded, decoded = self.convert_round_trip(
                    "[KN]",
                    "US",
                    code_column,
                    symbol_enabled=True,
                    prosign_enabled=True,
                )
                self.assertEqual(encoded, expected_code + SEPARATOR)
                self.assertEqual(decoded, "(")

            with self.subTest(code_column=code_column, language="US-symbol"):
                encoded, decoded = self.convert_round_trip(
                    "(",
                    "US",
                    code_column,
                    symbol_enabled=True,
                )
                self.assertEqual(encoded, expected_code + SEPARATOR)
                self.assertEqual(decoded, "(")

            with self.subTest(code_column=code_column, language="JP-hiragana-symbol"):
                encoded, decoded = self.convert_round_trip(
                    "（",
                    "JP",
                    code_column,
                    kana_preference="hiragana",
                )
                self.assertEqual(encoded, expected_code + SEPARATOR)
                self.assertEqual(decoded, "る")

            with self.subTest(code_column=code_column, language="JP-hiragana-kana"):
                encoded, decoded = self.convert_round_trip(
                    "る",
                    "JP",
                    code_column,
                    kana_preference="hiragana",
                    symbol_enabled=False,
                )
                self.assertEqual(encoded, expected_code + SEPARATOR)
                self.assertEqual(decoded, "る")

            with self.subTest(code_column=code_column, language="JP-katakana-symbol"):
                encoded, decoded = self.convert_round_trip(
                    "（",
                    "JP",
                    code_column,
                    kana_preference="katakana",
                )
                self.assertEqual(encoded, expected_code + SEPARATOR)
                self.assertEqual(decoded, "ル")

            with self.subTest(code_column=code_column, language="JP-katakana-kana"):
                encoded, decoded = self.convert_round_trip(
                    "ル",
                    "JP",
                    code_column,
                    kana_preference="katakana",
                    symbol_enabled=False,
                )
                self.assertEqual(encoded, expected_code + SEPARATOR)
                self.assertEqual(decoded, "ル")

    def test_us_prosign_and_keycontrol_collision_priority_is_explicit(self):
        # Dataset index 841 assigns the same code to [VA] (ordinary prosign)
        # and [Esc] (key-control). Both entries encode successfully; when both
        # categories are active, the later prosign column wins reverse lookup.
        for code_column, expected_code in (
            (V7_CODE_COLUMN, "あっ･･･んあん"),
            (STANDARD_CODE_COLUMN, "...-.-"),
        ):
            with self.subTest(code_column=code_column, entry="keycontrol-only"):
                encoded, decoded = self.convert_round_trip(
                    "[Esc]",
                    "US",
                    code_column,
                    symbol_enabled=False,
                    prosign_enabled=False,
                    keycontrol_enabled=True,
                )
                self.assertEqual(encoded, expected_code + SEPARATOR)
                self.assertEqual(decoded, "[Esc]")

            with self.subTest(code_column=code_column, entry="prosign-only"):
                encoded, decoded = self.convert_round_trip(
                    "[VA]",
                    "US",
                    code_column,
                    symbol_enabled=False,
                    prosign_enabled=True,
                    keycontrol_enabled=False,
                )
                self.assertEqual(encoded, expected_code + SEPARATOR)
                self.assertEqual(decoded, "[VA]")

            with self.subTest(code_column=code_column, entry="both-categories"):
                encoded, decoded = self.convert_round_trip(
                    "[Esc]",
                    "US",
                    code_column,
                    symbol_enabled=False,
                    prosign_enabled=True,
                    keycontrol_enabled=True,
                )
                self.assertEqual(encoded, expected_code + SEPARATOR)
                self.assertEqual(decoded, "[VA]")

    def test_japanese_closing_parenthesis_and_double_quote_symbols(self):
        # In the current repository dataset, these two JP symbols occupy
        # separate rows and have no competing JP kana entry on the same row.
        # Verify their actual forward/reverse behavior for both code systems;
        # do not label them as collisions unless the dataset demonstrates one.
        scenarios = {
            "closing_parenthesis": (
                "）",
                {V7_CODE_COLUMN: "んあんっあん", STANDARD_CODE_COLUMN: "-.--.-"},
            ),
            "right_double_quotation_mark": (
                "”",
                {V7_CODE_COLUMN: "あんあっんあ", STANDARD_CODE_COLUMN: ".-..-."},
            ),
        }

        for name, (message, expected_codes) in scenarios.items():
            for code_column, expected_code in expected_codes.items():
                with self.subTest(code_column=code_column, scenario=name):
                    encoded, decoded = self.convert_round_trip(
                        message, "JP", code_column
                    )
                    self.assertEqual(encoded, expected_code + SEPARATOR)
                    self.assertEqual(decoded, message)

    def test_us_closing_parenthesis_and_double_quote_symbols(self):
        # These US symbols share the paired dataset rows with the JP symbols
        # tested above. Verify both sides of each row for standard and V7
        # codes; the US characters should round-trip when symbol lookup is on.
        scenarios = {
            "closing_parenthesis": (
                ")",
                {V7_CODE_COLUMN: "んあんっあん", STANDARD_CODE_COLUMN: "-.--.-"},
            ),
            "double_quote": (
                '"',
                {V7_CODE_COLUMN: "あんあっんあ", STANDARD_CODE_COLUMN: ".-..-."},
            ),
        }

        for name, (message, expected_codes) in scenarios.items():
            for code_column, expected_code in expected_codes.items():
                with self.subTest(code_column=code_column, scenario=name):
                    encoded, decoded = self.convert_round_trip(
                        message, "US", code_column
                    )
                    self.assertEqual(encoded, expected_code + SEPARATOR)
                    self.assertEqual(decoded, message)


if __name__ == "__main__":
    unittest.main()
