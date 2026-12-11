"""問い合わせ → コード生成 → 実行（失敗時は自動修正）→ 考察 のパイプライン。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from .datasets import DatasetStore, describe_store
from .executor import ExecutionResult, run_code, summarize_result
from .llm import AnalystLLM, LLMError
from .prompts import build_code_request, build_insight_request, build_retry_request

MAX_ATTEMPTS = 3
HISTORY_TURNS = 6


@dataclass
class AnalysisTurn:
    question: str
    plan: str = ""
    code: str = ""
    result: Any = None
    fig: Any = None
    stdout: str = ""
    insight: str = ""
    error: str | None = None
    saved_as: str | None = None
    attempts: int = 0
    attempt_errors: list[str] = field(default_factory=list)
    summary: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None


def _clean_name(name: str) -> str:
    return re.sub(r"[^a-z0-9_]", "_", name.strip().lower()).strip("_")


def analyze(
    question: str,
    store: DatasetStore,
    llm: AnalystLLM,
    history: list[AnalysisTurn] | None = None,
    with_insight: bool = True,
    on_status: Callable[[str], None] | None = None,
) -> AnalysisTurn:
    status = on_status or (lambda _msg: None)
    turn = AnalysisTurn(question=question)

    if not len(store):
        turn.error = "先にデータをアップロードしてください。"
        return turn

    past = [
        {"question": h.question, "code": h.code, "summary": h.summary}
        for h in (history or [])[-HISTORY_TURNS:]
        if h.ok
    ]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": build_code_request(question, describe_store(store), past)}
    ]

    exec_res: ExecutionResult | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        turn.attempts = attempt
        status("コードを生成しています…" if attempt == 1 else f"エラーを修正しています…（{attempt}回目）")
        try:
            plan, assistant_content = llm.generate_code(messages)
        except LLMError as e:
            turn.error = str(e)
            return turn
        turn.plan, turn.code = plan.plan, plan.code

        status("コードを実行しています…")
        exec_res = run_code(plan.code, store.frames())
        if exec_res.ok:
            break
        turn.attempt_errors.append(exec_res.error or "")
        # 会話は追記のみ（過去の応答を書き換えない）
        messages.append({"role": "assistant", "content": assistant_content})
        messages.append({"role": "user", "content": build_retry_request(plan.code, exec_res.error or "")})

    assert exec_res is not None
    if not exec_res.ok:
        turn.error = f"{MAX_ATTEMPTS}回試しましたがコードの実行に失敗しました。\n\n{exec_res.error}"
        return turn

    turn.result, turn.fig, turn.stdout = exec_res.result, exec_res.fig, exec_res.stdout
    turn.summary = summarize_result(exec_res, max_rows=15)

    save_as = _clean_name(plan.save_as or "")
    if save_as and isinstance(exec_res.result, pd.DataFrame):
        ds = store.add(label=f"加工データ: {save_as}", df=exec_res.result, origin="derived",
                       note=question, name=save_as)
        turn.saved_as = ds.name

    if with_insight:
        status("結果を考察しています…")
        try:
            turn.insight = llm.write_insight(
                build_insight_request(question, turn.plan, summarize_result(exec_res))
            )
        except LLMError as e:
            turn.insight = f"（考察の生成に失敗しました: {e}）"
    return turn
