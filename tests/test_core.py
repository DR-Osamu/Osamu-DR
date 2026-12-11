from pathlib import Path

import pandas as pd
import plotly.express as px
import pytest

from dataanalyst.analyst import analyze
from dataanalyst.datasets import DatasetStore, describe_store
from dataanalyst.executor import run_code, validate_code, UnsafeCodeError
from dataanalyst.llm import CodePlan
from dataanalyst.loader import load_file, to_identifier

SAMPLE = Path(__file__).parent.parent / "sample_data" / "sales.csv"


# ---------- loader ----------
def test_to_identifier():
    assert to_identifier("売上 2025.csv") == "df_2025"
    assert to_identifier("Sales Data.xlsx") == "sales_data"
    assert to_identifier("sales.csv", existing={"sales"}) == "sales_2"
    assert to_identifier("日本語.csv") == "data"
    assert to_identifier("pd.csv") == "pd_df"


def test_load_cp932_csv():
    df = pd.DataFrame({"地域": ["関東", "近畿"], "売上": [100, 200]})
    data = df.to_csv(index=False).encode("cp932")
    out = load_file("売上.csv", data)
    assert list(out["売上.csv"].columns) == ["地域", "売上"]


def test_load_excel_multi_sheet(tmp_path):
    p = tmp_path / "book.xlsx"
    with pd.ExcelWriter(p) as w:
        pd.DataFrame({"a": [1]}).to_excel(w, sheet_name="s1", index=False)
        pd.DataFrame({"b": [2]}).to_excel(w, sheet_name="s2", index=False)
    out = load_file("book.xlsx", p.read_bytes())
    assert set(out) == {"book.xlsx [s1]", "book.xlsx [s2]"}


def test_unsupported_extension():
    with pytest.raises(ValueError):
        load_file("x.pdf", b"")


# ---------- executor ----------
@pytest.mark.parametrize("code", [
    "import os",
    "open('x')",
    "df.to_csv('x.csv')",
    "pd.read_csv('/etc/passwd')",
    "().__class__.__bases__",
    "getattr(pd, 'read_csv')",
    "__import__('os')",
])
def test_validate_rejects_unsafe(code):
    with pytest.raises(UnsafeCodeError):
        validate_code(code)


def test_run_code_dataframe_and_fig():
    frames = {"sales": pd.DataFrame({"r": ["a", "b", "a"], "v": [1, 2, 3]})}
    res = run_code(
        "result = sales.groupby('r', as_index=False)['v'].sum()\n"
        "fig = px.bar(result, x='r', y='v')",
        frames,
    )
    assert res.ok, res.error
    assert res.result["v"].tolist() == [4, 2]
    assert res.fig is not None
    # 元データは変更されない
    assert len(frames["sales"]) == 3


def test_run_code_does_not_mutate_input():
    frames = {"d": pd.DataFrame({"x": [1, 2]})}
    res = run_code("d['y'] = 1\nresult = d", frames)
    assert res.ok
    assert "y" not in frames["d"].columns


def test_run_code_error_and_no_output():
    frames = {"d": pd.DataFrame({"x": [1]})}
    assert not run_code("result = d['missing']", frames).ok
    assert not run_code("x = 1", frames).ok
    assert not run_code("fig = 1", frames).ok


def test_series_becomes_frame():
    res = run_code("result = dfs['d']['x']", {"d": pd.DataFrame({"x": [1, 2]})})
    assert isinstance(res.result, pd.DataFrame)


# ---------- schema ----------
def test_describe_store_contains_columns():
    store = DatasetStore()
    store.add("sales.csv", pd.read_csv(SAMPLE))
    text = describe_store(store)
    assert "dfs['sales']" in text and "'売上'" in text and "1,200 行" in text


# ---------- pipeline (LLM はモック) ----------
class FakeLLM:
    def __init__(self, plans):
        self.plans = list(plans)
        self.calls = []

    def generate_code(self, messages):
        self.calls.append(messages)
        return self.plans.pop(0), [{"type": "text", "text": "{}"}]

    def write_insight(self, content):
        assert "実行結果" in content
        return "関東が最大です。"


def _store():
    s = DatasetStore()
    s.add("sales.csv", pd.read_csv(SAMPLE))
    return s


def test_analyze_retries_then_succeeds():
    llm = FakeLLM([
        CodePlan(plan="地域別合計", code="result = sales.groupby('存在しない列')['売上'].sum()", save_as=""),
        CodePlan(plan="地域別合計", code=(
            "result = sales.groupby('地域', as_index=False)['売上'].sum().sort_values('売上', ascending=False)\n"
            "fig = px.bar(result, x='地域', y='売上', title='地域別売上')"), save_as=""),
    ])
    turn = analyze("地域別の売上は？", _store(), llm)
    assert turn.ok, turn.error
    assert turn.attempts == 2
    assert turn.result.iloc[0]["地域"] == "関東"
    assert turn.insight == "関東が最大です。"
    # リトライ時は会話を追記している（user, assistant, user）
    assert [m["role"] for m in llm.calls[1]] == ["user", "assistant", "user"]


def test_analyze_saves_derived_dataset_and_uses_history():
    store = _store()
    llm = FakeLLM([
        CodePlan(plan="利益率追加", code=(
            "d = sales.copy()\nd['利益率'] = (d['売上'] - d['原価']) / d['売上']\nresult = d"),
            save_as="Sales Margin"),
        CodePlan(plan="平均", code="result = sales_margin['利益率'].mean()", save_as=""),
    ])
    t1 = analyze("利益率を追加して", store, llm, with_insight=False)
    assert t1.saved_as == "sales_margin"
    assert "sales_margin" in store.items
    t2 = analyze("平均利益率は？", store, llm, history=[t1], with_insight=False)
    assert t2.ok and 0 < t2.result < 1
    assert "これまでのやり取り" in llm.calls[1][0]["content"]


def test_analyze_gives_up_after_max_attempts():
    bad = CodePlan(plan="x", code="import os", save_as="")
    turn = analyze("q", _store(), FakeLLM([bad, bad, bad]), with_insight=False)
    assert not turn.ok and turn.attempts == 3


def test_analyze_without_data():
    turn = analyze("q", DatasetStore(), FakeLLM([]))
    assert not turn.ok
