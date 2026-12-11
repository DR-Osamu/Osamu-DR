"""読み込んだデータセットの管理と、LLMに渡すスキーマ要約の生成。"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .loader import to_identifier

MAX_COLUMNS_IN_SUMMARY = 80
SAMPLE_ROWS = 5


@dataclass
class Dataset:
    name: str  # コード中で使う変数名（英数字）
    label: str  # 表示名（元ファイル名など）
    df: pd.DataFrame
    origin: str = "upload"  # "upload" or "derived"
    note: str = ""  # 派生データの場合、どの問い合わせで作られたか


@dataclass
class DatasetStore:
    items: dict[str, Dataset] = field(default_factory=dict)

    def add(self, label: str, df: pd.DataFrame, origin: str = "upload", note: str = "",
            name: str | None = None) -> Dataset:
        ident = to_identifier(name or label, existing=set(self.items))
        ds = Dataset(name=ident, label=label, df=df, origin=origin, note=note)
        self.items[ident] = ds
        return ds

    def remove(self, name: str) -> None:
        self.items.pop(name, None)

    def frames(self) -> dict[str, pd.DataFrame]:
        return {name: ds.df for name, ds in self.items.items()}

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items.values())


def _sample_values(s: pd.Series, n: int = 5) -> str:
    vals = s.dropna().unique()[:n]
    out = []
    for v in vals:
        text = str(v)
        out.append(text if len(text) <= 40 else text[:37] + "...")
    return ", ".join(out)


def describe_dataset(ds: Dataset) -> str:
    """1つのデータセットを、LLMがコードを書くのに十分な情報量のテキストに要約する。"""
    df = ds.df
    lines = [
        f"### dfs[{ds.name!r}]  （変数名 `{ds.name}` でも参照可）",
        f"- 元: {ds.label}" + (f"（派生: {ds.note}）" if ds.origin == "derived" else ""),
        f"- 形状: {df.shape[0]:,} 行 × {df.shape[1]:,} 列",
        "- 列（列名 | dtype | 欠損数 | ユニーク数 | 値の例）:",
    ]
    for col in list(df.columns)[:MAX_COLUMNS_IN_SUMMARY]:
        s = df[col]
        try:
            nunique = s.nunique(dropna=True)
        except TypeError:  # list/dict などハッシュ不可の値
            nunique = "?"
        lines.append(
            f"  - {col!r} | {s.dtype} | {int(s.isna().sum())} | {nunique} | {_sample_values(s)}"
        )
    if df.shape[1] > MAX_COLUMNS_IN_SUMMARY:
        lines.append(f"  - ...他 {df.shape[1] - MAX_COLUMNS_IN_SUMMARY} 列")
    head = df.head(SAMPLE_ROWS).iloc[:, :MAX_COLUMNS_IN_SUMMARY]
    lines.append("- 先頭行（CSV）:")
    lines.append("```")
    lines.append(head.to_csv(index=False).strip())
    lines.append("```")
    return "\n".join(lines)


def describe_store(store: DatasetStore) -> str:
    if not len(store):
        return "（データセットはまだありません）"
    return "\n\n".join(describe_dataset(ds) for ds in store)
