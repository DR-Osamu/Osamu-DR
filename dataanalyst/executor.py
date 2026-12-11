"""LLM が生成した pandas / Plotly コードを制限付きで実行する。

注意: これは「うっかり危険な操作をしない」ための静的チェック＋組み込み関数の制限であり、
悪意あるコードに対する完全なサンドボックスではありません。ローカル・社内利用を前提にしています。
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import io
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_ALLOWED_BUILTINS = {
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float",
    "format", "frozenset", "int", "isinstance", "issubclass", "len", "list", "map",
    "max", "min", "next", "print", "range", "repr", "reversed", "round", "set",
    "slice", "sorted", "str", "sum", "tuple", "zip", "hasattr", "iter", "callable",
    "ValueError", "TypeError", "KeyError", "IndexError", "Exception", "ZeroDivisionError",
    "True", "False", "None",
}

_FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help",
    "memoryview", "type", "object", "super", "classmethod", "staticmethod", "property",
}

# ファイル・ネットワーク・外部プロセスに触れる pandas/numpy のメソッド
_FORBIDDEN_ATTRS = {
    "to_csv", "to_excel", "to_parquet", "to_pickle", "to_json", "to_sql", "to_hdf",
    "to_feather", "to_stata", "to_html", "to_latex", "to_xml", "to_clipboard", "to_orc",
    "read_csv", "read_excel", "read_parquet", "read_pickle", "read_json", "read_sql",
    "read_sql_query", "read_sql_table", "read_html", "read_hdf", "read_feather",
    "read_table", "read_fwf", "read_clipboard", "read_xml", "read_orc", "read_sas",
    "read_spss", "read_stata", "load", "save", "savez", "savetxt", "loadtxt", "fromfile",
    "tofile", "genfromtxt", "write_html", "write_image", "write_json", "show",
    "system", "popen",
}


class UnsafeCodeError(ValueError):
    pass


def validate_code(code: str) -> ast.Module:
    """危険な構文を含んでいないか静的にチェックする。問題があれば UnsafeCodeError。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCodeError(f"構文エラー: {e}") from e

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCodeError("import 文は使えません（pd, np, px, go は利用可能です）")
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await,
                             ast.ClassDef)):
            raise UnsafeCodeError(f"{type(node).__name__} は使えません")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            raise UnsafeCodeError(f"`{node.id}` は使えません")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise UnsafeCodeError(f"アンダースコアで始まる属性 `{node.attr}` は使えません")
            if node.attr in _FORBIDDEN_ATTRS:
                raise UnsafeCodeError(f"ファイル/外部入出力を伴う `{node.attr}` は使えません")
    return tree


@dataclass
class ExecutionResult:
    ok: bool
    result: Any = None
    fig: Any = None
    stdout: str = ""
    error: str | None = None


def _safe_builtins() -> dict[str, Any]:
    return {name: getattr(builtins, name) for name in _ALLOWED_BUILTINS if hasattr(builtins, name)}


def run_code(code: str, frames: dict[str, pd.DataFrame]) -> ExecutionResult:
    """コードを実行し、`result` / `fig` 変数と標準出力を回収する。

    利用可能な名前: dfs（名前→DataFrameの辞書）, 各データセット名の変数, pd, np, px, go。
    元データを壊さないよう、渡すのはコピー。
    """
    try:
        tree = validate_code(code)
    except UnsafeCodeError as e:
        return ExecutionResult(ok=False, error=str(e))

    dfs = {name: df.copy() for name, df in frames.items()}
    env: dict[str, Any] = {
        "__builtins__": _safe_builtins(),
        "pd": pd,
        "np": np,
        "px": px,
        "go": go,
        "dfs": dfs,
        **dfs,
    }

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(tree, "<analysis>", "exec"), env)  # noqa: S102 - 検証済みコード
    except Exception:
        tb = traceback.format_exc(limit=3)
        # 内部フレームを除き、生成コード側の情報だけ残す
        return ExecutionResult(ok=False, stdout=buf.getvalue(), error=tb[-3000:])

    result = env.get("result")
    fig = env.get("fig")
    if fig is not None and not isinstance(fig, go.Figure):
        return ExecutionResult(
            ok=False, stdout=buf.getvalue(),
            error=f"`fig` は plotly の Figure である必要があります（実際: {type(fig).__name__}）",
        )
    if result is None and fig is None and not buf.getvalue():
        return ExecutionResult(
            ok=False, error="`result` または `fig` に結果を代入してください（何も出力されていません）"
        )
    if isinstance(result, pd.Series):
        result = result.to_frame(name=result.name if result.name is not None else "value")

    return ExecutionResult(ok=True, result=result, fig=fig, stdout=buf.getvalue())


def summarize_result(res: ExecutionResult, max_rows: int = 40) -> str:
    """実行結果を、LLM への説明・考察依頼用のテキストにする。"""
    parts: list[str] = []
    r = res.result
    if isinstance(r, pd.DataFrame):
        parts.append(f"result: DataFrame {r.shape[0]:,} 行 × {r.shape[1]:,} 列")
        parts.append("```")
        parts.append(r.head(max_rows).to_csv(index=not isinstance(r.index, pd.RangeIndex)).strip())
        parts.append("```")
        if len(r) > max_rows:
            parts.append(f"（先頭 {max_rows} 行のみ表示）")
            num = r.select_dtypes("number")
            if not num.empty:
                parts.append("数値列の要約統計:")
                parts.append("```")
                parts.append(num.describe().round(4).to_csv().strip())
                parts.append("```")
    elif r is not None:
        text = repr(r)
        parts.append(f"result ({type(r).__name__}): {text[:3000]}")
    if res.fig is not None:
        title = res.fig.layout.title.text if res.fig.layout.title else None
        kinds = sorted({t.type for t in res.fig.data})
        parts.append(f"fig: Plotly グラフ（種類: {', '.join(kinds) or '不明'}, タイトル: {title or 'なし'}）")
    if res.stdout:
        parts.append("標準出力:\n```\n" + res.stdout[-3000:] + "\n```")
    return "\n".join(parts) if parts else "(出力なし)"
