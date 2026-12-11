"""アップロードされたファイルを pandas DataFrame に読み込む。"""

from __future__ import annotations

import io
import keyword
import re
from pathlib import Path

import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet", ".json", ".jsonl")

# 日本語環境のCSVは Shift_JIS(cp932) で保存されていることが多いので順に試す
_CSV_ENCODINGS = ("utf-8-sig", "utf-8", "cp932", "euc-jp")


def to_identifier(name: str, existing: set[str] | None = None) -> str:
    """ファイル名などを Python の変数名として使える英数字の名前に変換する。"""
    stem = Path(name).stem
    ident = re.sub(r"\W+", "_", stem, flags=re.ASCII).strip("_").lower()
    if not ident:
        ident = "data"
    if ident[0].isdigit():
        ident = f"df_{ident}"
    if keyword.iskeyword(ident) or ident in {"pd", "np", "px", "go", "dfs", "result", "fig"}:
        ident = f"{ident}_df"
    existing = existing or set()
    base, i = ident, 2
    while ident in existing:
        ident = f"{base}_{i}"
        i += 1
    return ident


def _read_text_table(data: bytes, sep: str | None) -> pd.DataFrame:
    last_err: Exception | None = None
    for enc in _CSV_ENCODINGS:
        try:
            return pd.read_csv(
                io.BytesIO(data),
                sep=sep,
                encoding=enc,
                engine="python" if sep is None else "c",
            )
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"文字コードを判定できませんでした: {last_err}")


def load_file(filename: str, data: bytes) -> dict[str, pd.DataFrame]:
    """1ファイルを読み込み、{表示名: DataFrame} を返す。Excel はシートごとに分ける。"""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"未対応のファイル形式です: {ext}（対応形式: {', '.join(SUPPORTED_EXTENSIONS)}）"
        )

    if ext == ".csv":
        return {filename: _read_text_table(data, sep=",")}
    if ext == ".tsv":
        return {filename: _read_text_table(data, sep="\t")}
    if ext == ".txt":
        return {filename: _read_text_table(data, sep=None)}  # 区切り文字を自動判定
    if ext in (".xlsx", ".xls"):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        if len(sheets) == 1:
            return {filename: next(iter(sheets.values()))}
        return {f"{filename} [{sheet}]": df for sheet, df in sheets.items()}
    if ext == ".parquet":
        return {filename: pd.read_parquet(io.BytesIO(data))}
    if ext == ".jsonl":
        return {filename: pd.read_json(io.BytesIO(data), lines=True)}
    # .json: 配列 or レコード形式。失敗したら JSON Lines として再挑戦
    try:
        return {filename: pd.read_json(io.BytesIO(data))}
    except ValueError:
        return {filename: pd.read_json(io.BytesIO(data), lines=True)}
