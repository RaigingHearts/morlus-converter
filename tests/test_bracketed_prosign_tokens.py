import unittest

from main import Application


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


if __name__ == "__main__":
    unittest.main()
