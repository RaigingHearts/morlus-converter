import os
import unittest

from main import CodeMapper


class DatasetMorseSymbolAssignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "v7morlus_dataset_TSV.txt",
        )
        cls.mapper = CodeMapper(dataset_path)
        cls.df = cls.mapper.df

    def row(self, dataset_id):
        matches = self.df[self.df["colm0_index"] == str(dataset_id)]
        self.assertEqual(
            len(matches), 1,
            "dataset ID {} must identify exactly one row".format(dataset_id),
        )
        return matches.iloc[0]

    def rows_with_standard_code(self, code):
        return self.df[self.df["colm1_value_standardmorlus"] == code]

    def test_double_quote_is_loaded_as_us_symbol(self):
        row = self.row(824)

        self.assertEqual(row["colm11_US_symbol_key"], '"')
        self.assertEqual(row["colm1_value_standardmorlus"], ".-..-.")


    def test_backslash_uses_scout_mapping_in_us_symbol_column(self):
        row = self.row(855)

        self.assertEqual(row["colm11_US_symbol_key"], "\\")
        self.assertEqual(row["colm1_value_standardmorlus"], "-.----")
        self.assertEqual(row["colm2_value_v7morlus"], "んあんっ･･････")
        self.assertEqual(row["colm18_JP_hiragana_key"], "None")
        self.assertEqual(row["colm19_JP_katakana_key"], "None")

        matches = self.rows_with_standard_code("-.----")
        self.assertEqual(matches["colm0_index"].tolist(), ["855"])

    def test_ko_uses_japanese_morse_mapping_and_not_us_symbol_column(self):
        row = self.row(161)

        self.assertEqual(row["colm11_US_symbol_key"], "None")
        self.assertEqual(row["colm18_JP_hiragana_key"], "こ")
        self.assertEqual(row["colm19_JP_katakana_key"], "コ")
        self.assertEqual(row["colm1_value_standardmorlus"], "----")
        self.assertEqual(row["colm2_value_v7morlus"], "んっ･･････")

        matches = self.rows_with_standard_code("----")
        self.assertEqual(matches["colm0_index"].tolist(), ["161"])

    def test_apostrophe_uses_itu_morse_mapping_in_us_symbol_column(self):
        row = self.row(829)

        self.assertEqual(row["colm11_US_symbol_key"], "'")
        self.assertEqual(row["colm1_value_standardmorlus"], ".----.")
        self.assertEqual(row["colm2_value_v7morlus"], "あんっ･･････あ")

        matches = self.rows_with_standard_code(".----.")
        self.assertEqual(matches["colm0_index"].tolist(), ["829"])

    def test_dependent_composite_kana_rows_use_corrected_ko_prefix(self):
        expected_ids = [str(dataset_id) for dataset_id in range(162, 183)]
        dependent = self.df[
            self.df["colm0_index"].isin(expected_ids)
        ].set_index("colm0_index")

        self.assertEqual(set(dependent.index), set(expected_ids))
        self.assertEqual(len(dependent), 21)

        for dataset_id in expected_ids:
            with self.subTest(dataset_id=dataset_id):
                row = dependent.loc[dataset_id]
                standard_parts = row["colm1_value_standardmorlus"].split("/")
                v7_parts = row["colm2_value_v7morlus"].split("／／／")

                self.assertGreaterEqual(len(standard_parts), 2)
                self.assertGreaterEqual(len(v7_parts), 2)
                self.assertEqual(standard_parts[0], "----")
                self.assertEqual(v7_parts[0], "んっ･･････")


if __name__ == "__main__":
    unittest.main()
