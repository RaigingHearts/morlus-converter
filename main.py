# morlus-converter\main.py

import re
import tkinter as tk
from tkinter import filedialog, messagebox

import pandas as pd


def build_character_columns(
    lang_mode, kana_preference, alphabet_preference,
    symbol_enabled=True, prosign_enabled=False, keycontrol_enabled=False,
):
    """Return enabled columns with key-control commands before ordinary prosigns."""
    if alphabet_preference not in ("upper", "lower"):
        raise ValueError("alphabet_preference must be 'upper' or 'lower'")
    if (
        not isinstance(symbol_enabled, bool)
        or not isinstance(prosign_enabled, bool)
        or not isinstance(keycontrol_enabled, bool)
    ):
        raise ValueError(
            "symbol_enabled, prosign_enabled and keycontrol_enabled must be bool values"
        )

    if lang_mode == "JP":
        alphabet_col = (
            "colm14_JP_upper_key" if alphabet_preference == "upper"
            else "colm15_JP_lower_key"
        )
        kana_col = (
            "colm18_JP_hiragana_key" if kana_preference == "hiragana"
            else "colm19_JP_katakana_key"
        )
        columns = [
            "colm6_JP_number_key",
            alphabet_col,
            "colm16_JP_overlapsymbol_key",
        ]
        # Japanese key-control commands are intentionally unsupported.
        # The matching TSV column is retained only for schema correspondence.
        if prosign_enabled:
            columns.append("colm20_JP_prosign_key")
        if symbol_enabled:
            columns.append("colm17_JP_symbol_key")
        columns.append(kana_col)
        return columns

    if lang_mode == "US":
        alphabet_col = (
            "colm9_US_upper_key" if alphabet_preference == "upper"
            else "colm10_US_lower_key"
        )
        columns = ["colm5_US_number_key", alphabet_col]
        # Reverse lookup priority for a shared code is:
        # symbol > ordinary prosign > key-control command.
        if keycontrol_enabled:
            columns.append("colm13_US_keycontrol_key")
        if prosign_enabled:
            columns.append("colm12_US_prosign_key")
        if symbol_enabled:
            columns.append("colm11_US_symbol_key")
        return columns

    raise ValueError("lang_mode must be 'US' or 'JP'")


ENTRY_COLUMNS_BY_LANGUAGE = {
    "US": [
        "colm5_US_number_key",
        "colm9_US_upper_key",
        "colm10_US_lower_key",
        "colm11_US_symbol_key",
        "colm12_US_prosign_key",
        "colm13_US_keycontrol_key",
        "colm7_US_whitespace_key",
    ],
    "JP": [
        "colm6_JP_number_key",
        "colm14_JP_upper_key",
        "colm15_JP_lower_key",
        "colm16_JP_overlapsymbol_key",
        "colm17_JP_symbol_key",
        "colm18_JP_hiragana_key",
        "colm19_JP_katakana_key",
        "colm20_JP_prosign_key",
        "colm21_JP_keycontrol_key",
        "colm8_JP_whitespace_key",
    ],
}

WHITESPACE_COLUMNS_BY_LANGUAGE = {
    "US": "colm7_US_whitespace_key",
    "JP": "colm8_JP_whitespace_key",
}



OVERLAP_FLAG_COLUMNS = {
    "US": {
        "colm5_US_number_key": "F",
        "colm7_US_whitespace_key": "H",
        "colm9_US_upper_key": "J",
        "colm10_US_lower_key": "K",
        "colm11_US_symbol_key": "L",
        "colm12_US_prosign_key": "M",
        "colm13_US_keycontrol_key": "N",
    },
    "JP": {
        "colm6_JP_number_key": "G",
        "colm8_JP_whitespace_key": "I",
        "colm14_JP_upper_key": "O",
        "colm15_JP_lower_key": "P",
        "colm16_JP_overlapsymbol_key": "Q",
        "colm17_JP_symbol_key": "R",
        "colm18_JP_hiragana_key": "S",
        "colm19_JP_katakana_key": "T",
        "colm20_JP_prosign_key": "U",
        "colm21_JP_keycontrol_key": "V",
    },
}


def validate_overlap_flags(dataframe):
    """Return rows where overlap flags disagree with occupied mapped-entry columns.

    The canonical Excel flag groups include whitespace and key-control columns:
    US F,H,J,K,L,M,N and JP G,I,O,P,Q,R,S,T,U,V.
    """
    issues = []
    flag_columns = {
        "US": "colm3_US_overlap_flag",
        "JP": "colm4_JP_overlap_flag",
    }

    for row_index, row in dataframe.iterrows():
        # The TSV also contains a reference/instructions section after the
        # numbered mapping records. Those rows have no standard or V7 code,
        # so they are not eligible for entry-column/overlap-flag validation.
        code_columns = (
            "colm1_value_standardmorlus",
            "colm2_value_v7morlus",
        )
        if all(column in dataframe.columns for column in code_columns):
            if all(row[column] in (None, "", "None") for column in code_columns):
                continue

        for language, entry_columns in OVERLAP_FLAG_COLUMNS.items():
            flag_column = flag_columns[language]
            raw_flag = row[flag_column]
            flag_tokens = (
                [] if raw_flag is None or raw_flag == "None"
                else str(raw_flag).split()
            )
            flagged = {token for token in flag_tokens if token != "-"}
            actual = {
                excel_column
                for dataset_column, excel_column in entry_columns.items()
                if row[dataset_column] not in (None, "", "None")
            }
            valid_flag_columns = set(entry_columns.values())
            invalid = flagged - valid_flag_columns
            missing = actual - flagged
            stale = flagged - actual

            if missing or stale or invalid:
                issues.append({
                    "row_index": row_index,
                    "dataset_index": row.get("colm0_index"),
                    "language": language,
                    "flag_column": flag_column,
                    "actual_columns": sorted(actual),
                    "flagged_columns": sorted(flagged),
                    "missing_flags": sorted(missing),
                    "stale_flags": sorted(stale),
                    "invalid_flags": sorted(invalid),
                })

    return issues


def build_active_entry_columns(lang_mode, character_columns):
    """Add the language's always-enabled literal-whitespace category."""
    if lang_mode not in WHITESPACE_COLUMNS_BY_LANGUAGE:
        raise ValueError("lang_mode must be 'US' or 'JP'")
    return list(character_columns) + [WHITESPACE_COLUMNS_BY_LANGUAGE[lang_mode]]


def split_entry_cell(value):
    """Return searchable entries represented by one dataset cell."""
    if value is None or value == "None":
        return []

    quoted_tokens = re.findall(r'"(\[[^"]+\])"', value)
    if quoted_tokens:
        reconstructed = "/".join('"{}"'.format(token) for token in quoted_tokens)
        if reconstructed == value:
            return quoted_tokens

    return [value]


class CodeMapper:
    def __init__(self, filepath, use_header_line4=True):
        self.filepath = filepath
        self.use_header_line4 = use_header_line4
        self.df = self.load_dataset()

    def load_dataset(self):
        df = pd.read_csv(self.filepath, sep="\t", header=None, dtype=str).fillna("None")
        if self.use_header_line4:
            header = df.iloc[3].tolist()
            df = df[4:].copy()
            df.columns = header
        else:
            df.columns = ["COL_" + str(i) for i in range(df.shape[1])]
            df = df[4:].copy()
        return df

    def build_entry_index(self, lang_mode, code_column_name):
        """Build a searchable index for every entry in the selected language."""
        if lang_mode not in ENTRY_COLUMNS_BY_LANGUAGE:
            raise ValueError("lang_mode must be 'US' or 'JP'")

        index = {}
        for row_index, row in self.df.iterrows():
            code = row[code_column_name]
            if code == "None":
                continue

            for column in ENTRY_COLUMNS_BY_LANGUAGE[lang_mode]:
                for entry in split_entry_cell(row[column]):
                    index.setdefault(entry, []).append({
                        "entry": entry,
                        "row_index": row_index,
                        "column": column,
                        "source_column": column,
                        "code": code,
                    })

        return index

    def find_entry_candidates(self, entry, lang_mode, code_column_name):
        """Find an entry in every key column for the selected language."""
        return self.build_entry_index(lang_mode, code_column_name).get(entry, [])

    def resolve_entry(
        self, entry, lang_mode, active_columns, code_column_name, entry_index=None
    ):
        """Resolve one entry, rejecting entries excluded by current selectors."""
        if entry_index is None:
            candidates = self.find_entry_candidates(
                entry, lang_mode, code_column_name
            )
        else:
            candidates = entry_index.get(entry, [])
        if not candidates:
            return None

        active_candidates = [
            candidate for candidate in candidates
            if candidate["column"] in active_columns
        ]
        if len(active_candidates) == 1:
            return active_candidates[0]["code"]
        if not active_candidates:
            columns = ", ".join(sorted(set(
                candidate["column"] for candidate in candidates
            )))
            raise ValueError(
                "Entry {!r} exists only in non-selected column(s): {}".format(
                    entry, columns
                )
            )

        columns = ", ".join(sorted(set(
            candidate["column"] for candidate in active_candidates
        )))
        raise ValueError(
            "Entry {!r} is ambiguous in selected column(s): {}".format(
                entry, columns
            )
        )

    def build_mapping(self, lang_mode, char_types, code_column_name):
        mappings = {}
        filtered_df = self.df.copy()

        for _, row in filtered_df.iterrows():
            for col in char_types:
                char = row[col]
                code = row[code_column_name]
                if char != "None" and code != "None":
                    mappings[char] = code
        return mappings

    def build_reverse_mapping(self, lang_mode, char_types, code_column_name):
        mappings = {}
        filtered_df = self.df.copy()

        for _, row in filtered_df.iterrows():
            for col in char_types:
                char = row[col]
                code = row[code_column_name]
                if char != "None" and code != "None":
                    mappings[code] = char
        return mappings


class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("符丁 ⇄ 符号 変換ツール")
        self.geometry("700x600+0+0") # ウィンドウ出現位置を画面左上に固定

        self.mapper = None
        self.kana_preference = tk.StringVar(value="hiragana")  # ひらがな／カタカナ選択
        self.alphabet_preference = tk.StringVar(value="upper")
        self.symbol_enabled = tk.BooleanVar(value=True)
        self.prosign_enabled = tk.BooleanVar(value=False)
        self.keycontrol_enabled = tk.BooleanVar(value=False)
        self.setup_widgets()

    def setup_widgets(self):
        self.file_button = tk.Button(self, text="データセット選択", command=self.load_file)
        self.file_button.pack()

        # 変換設定
        self.convert_settings_labelframe = tk.LabelFrame(self, text="変換の設定")
        
        # 一段目の配置フレーム
        self.row1_frame = tk.Frame(self.convert_settings_labelframe)

        # 文章言語の選択
        self.lang_mode = tk.StringVar(value="JP")
        self.lang_mode_labelframe = tk.LabelFrame(self.row1_frame, text="符丁文章の入力言語")
        tk.Radiobutton(self.lang_mode_labelframe, text="和文", variable=self.lang_mode, value="JP").pack(side=tk.LEFT)
        tk.Radiobutton(self.lang_mode_labelframe, text="欧文", variable=self.lang_mode, value="US").pack(side=tk.LEFT)
        self.lang_mode_labelframe.pack(side='left', padx=5)

        # 変換する符号種別の選択
        self.code_type = tk.StringVar(value="V7")
        self.code_type_labelframe = tk.LabelFrame(self.row1_frame, text="符丁文章を変換する符号の種別")
        tk.Radiobutton(self.code_type_labelframe, text="V7符号", variable=self.code_type, value="V7").pack(side=tk.LEFT)
        tk.Radiobutton(self.code_type_labelframe, text="標準モールス", variable=self.code_type, value="morse").pack(side=tk.LEFT)
        self.code_type_labelframe.pack(side='left', padx=5)

        # 変換方向の選択
        self.convert_mode = tk.StringVar(value="to_code")
        self.convert_mode_labelframe = tk.LabelFrame(self.row1_frame, text="文章文字列の変換方向")
        tk.Radiobutton(self.convert_mode_labelframe, text="符丁→符号", variable=self.convert_mode, value="to_code").pack(side=tk.LEFT)
        tk.Radiobutton(self.convert_mode_labelframe, text="符号→符丁", variable=self.convert_mode, value="to_text").pack(side=tk.LEFT)
        self.convert_mode_labelframe.pack(side='left', padx=5)

        # 一段目の配置フレームレイアウトマネージャー
        self.row1_frame.pack(padx=5)

        # 二段目の配置フレーム
        self.row2_frame = tk.Frame(self.convert_settings_labelframe)

        # 符号文章内での符号文字列の区切りに利用する任意の文字列（デフォルトでは"全角感嘆符2文字+半角空白記号"）
        # 和文逆引きでのひらがな／カタカナ選択
        self.kana_frame = tk.LabelFrame(self.row2_frame, text="和文の逆引き対象文字種")
        tk.Radiobutton(self.kana_frame, text="ひらがな優先", variable=self.kana_preference, value="hiragana").pack(side=tk.LEFT)
        tk.Radiobutton(self.kana_frame, text="カタカナ優先", variable=self.kana_preference, value="katakana").pack(side=tk.LEFT)
        self.kana_frame.pack(side='left', padx=5)

        self.separator_entry_labelframe = tk.LabelFrame(self.row2_frame, text="符号文章内で符号を区切る任意の文字列")
        self.separator_entry = tk.Entry(self.separator_entry_labelframe)
        self.separator_entry.insert(0, "！！ ")
        self.separator_entry.pack(side=tk.LEFT)
        self.separator_entry_labelframe.pack(side='left', padx=5)

        # 二段目の配置フレームレイアウトマネージャー
        self.row2_frame.pack(pady=5)

        # エントリー項目の列区分選択
        self.row3_frame = tk.Frame(self.convert_settings_labelframe)

        self.alphabet_frame = tk.LabelFrame(self.row3_frame, text="アルファベットの入力対象")
        tk.Radiobutton(
            self.alphabet_frame, text="大文字", variable=self.alphabet_preference, value="upper"
        ).pack(side=tk.LEFT)
        tk.Radiobutton(
            self.alphabet_frame, text="小文字", variable=self.alphabet_preference, value="lower"
        ).pack(side=tk.LEFT)
        self.alphabet_frame.pack(side="left", padx=5)

        self.symbol_frame = tk.LabelFrame(self.row3_frame, text="記号・プロサイン・キー制御符丁の入力対象")
        tk.Checkbutton(
            self.symbol_frame, text="記号", variable=self.symbol_enabled
        ).pack(side=tk.LEFT)
        tk.Checkbutton(
            self.symbol_frame, text="プロサイン符丁", variable=self.prosign_enabled
        ).pack(side=tk.LEFT)
        self.keycontrol_checkbutton = tk.Checkbutton(
            self.symbol_frame, text="キー制御符丁（欧文専用）",
            variable=self.keycontrol_enabled,
        )
        self.keycontrol_checkbutton.pack(side=tk.LEFT)
        self.symbol_frame.pack(side="left", padx=5)

        # Key-control commands are available only in US mode.
        self.lang_mode.trace_add("write", self.update_keycontrol_availability)
        self.update_keycontrol_availability()

        self.row3_frame.pack(pady=5)

        # 変換設定ラベルフレームのレイアウトマネージャー
        self.convert_settings_labelframe.pack(pady=5)

        # 変換の入力と出力
        self.convert_widget_labelframe = tk.LabelFrame(self, text="文章の入力と変換後の出力")
        self.input_frame = tk.Frame(self.convert_widget_labelframe)
        tk.Label(self.input_frame, text="文章の入力").pack()
        self.input_text = tk.Text(self.input_frame, height=10)
        self.input_text.pack()
        self.input_frame.pack()

        self.convert_button = tk.Button(self.convert_widget_labelframe, text="変換実行", command=self.convert)
        self.convert_button.pack()

        self.output_frame = tk.Frame(self.convert_widget_labelframe)
        tk.Label(self.output_frame, text="変換後の出力").pack()
        self.output_text = tk.Text(self.output_frame, height=10)
        self.output_text.pack()
        self.output_frame.pack()
        self.convert_widget_labelframe.pack(pady=5)

    def update_keycontrol_availability(self, *_):
        state = tk.NORMAL if self.lang_mode.get() == "US" else tk.DISABLED
        self.keycontrol_checkbutton.configure(state=state)

    def load_file(self):
        path = filedialog.askopenfilename()
        if path:
            self.mapper = CodeMapper(path)
            messagebox.showinfo("読み込み完了", f"ファイルを読み込みました：{path}")

    def convert(self):
        if not self.mapper:
            messagebox.showwarning("未読み込み", "データセットファイルを読み込んでください")
            return

        # Exclude Tkinter's implicit final newline without trimming user-entered spaces.
        input_str = self.input_text.get("1.0", "end-1c")
        sep = self.separator_entry.get()
        lang = self.lang_mode.get()
        code_type = self.code_type.get()
        direction = self.convert_mode.get()

        char_cols = build_character_columns(
            lang,
            self.kana_preference.get(),
            self.alphabet_preference.get(),
            self.symbol_enabled.get(),
            self.prosign_enabled.get(),
            self.keycontrol_enabled.get(),
        )

        code_col = "colm2_value_v7morlus" if code_type == "V7" else "colm1_value_standardmorlus"

        try:
            if direction == "to_code":
                mapping = self.mapper.build_mapping(lang, char_cols, code_col)
                entry_index = self.mapper.build_entry_index(lang, code_col)
                active_entry_columns = build_active_entry_columns(lang, char_cols)
                entry_resolver = lambda entry: self.mapper.resolve_entry(
                    entry, lang, active_entry_columns, code_col, entry_index
                )
                output = self.to_code(input_str, mapping, sep, entry_resolver)
            else:
                # Whitespace is an always-enabled category in both directions.
                reverse_columns = build_active_entry_columns(lang, char_cols)
                mapping = self.mapper.build_reverse_mapping(lang, reverse_columns, code_col)
                output = self.to_text(input_str, mapping, sep)
        except ValueError as error:
            messagebox.showerror("変換エラー", str(error))
            return

        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, output)

    def to_code(self, text, mapping, sep, entry_resolver=None):
        # Ignore line endings at the end of pasted input. Tk's end-1c removes
        # its own implicit newline, but a newline included in pasted text remains.
        # A physical line ending is not the explicit [Ret] key-control token.
        text = text.rstrip("\r\n")
        result = []
        index = 0
        while index < len(text):
            token = None
            if text[index] == "[":
                token_end = text.find("]", index + 1)
                if token_end != -1:
                    token = text[index:token_end + 1]

            if token is not None:
                code = entry_resolver(token) if entry_resolver else mapping.get(token)
                if code is not None:
                    result.append(code)
                    index += len(token)
                    continue

            char = text[index]
            code = entry_resolver(char) if entry_resolver else None
            if code is None:
                code = mapping.get(char, char)
            result.append(code)
            index += 1

        # Separate every encoded token, including the final token. Empty input
        # remains empty rather than producing a separator by itself.
        return sep.join(result) + sep if result else ""

    def to_text(self, text, mapping, sep):
        parts = text.split(sep)
        result = []
        for p in parts:
            if p in mapping:
                result.append(mapping[p])
            else:
                result.append(p)
        return "".join(result)


if __name__ == "__main__":
    app = Application()
    app.mainloop()

