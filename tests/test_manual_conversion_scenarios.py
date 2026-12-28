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

    def convert_round_trip(self, message, language, code_column=V7_CODE_COLUMN):
        """Run the same dataset-backed V7 forward/reverse path as the GUI."""
        character_columns = build_character_columns(
            language,
            kana_preference="katakana",
            alphabet_preference="upper",
            symbol_enabled=True,
            prosign_enabled=False,
            keycontrol_enabled=False,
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
        # The opening full-width parenthesis and Japanese ル share a standard
        # Morse code in the current dataset. Reverse lookup therefore emits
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


    def test_japanese_closing_parenthesis_and_double_quote_symbols(self):
        # In the current repository dataset, these two JP symbols occupy
        # separate rows and have no competing JP kana entry on the same row.
        # Verify their actual forward/reverse behavior for both code systems;
        # do not label them as collisions unless the dataset demonstrates one.
        scenarios = {
            "closing_parenthesis": "）",
            "right_double_quotation_mark": "”",
        }

        for code_column in (V7_CODE_COLUMN, STANDARD_CODE_COLUMN):
            for name, message in scenarios.items():
                with self.subTest(code_column=code_column, scenario=name):
                    encoded, decoded = self.convert_round_trip(
                        message, "JP", code_column
                    )
                    self.assertTrue(encoded.endswith(SEPARATOR))
                    self.assertNotEqual(encoded, message + SEPARATOR)
                    self.assertEqual(decoded, message)


if __name__ == "__main__":
    unittest.main()
