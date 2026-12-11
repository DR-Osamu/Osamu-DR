"""Claude API の呼び出し。"""

from __future__ import annotations

import os
from typing import Any, Protocol

import anthropic
from pydantic import BaseModel, Field

from .prompts import CODE_SYSTEM_PROMPT, INSIGHT_SYSTEM_PROMPT

DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5")
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class CodePlan(BaseModel):
    plan: str = Field(description="分析方針（日本語で1〜3文）")
    code: str = Field(description="実行する Python コード")
    save_as: str = Field(description="加工結果を保存するデータセット名。保存しない場合は空文字")


class LLMError(RuntimeError):
    pass


class AnalystLLM(Protocol):
    """パイプラインが必要とする LLM の機能（テストではモックに差し替える）。"""

    def generate_code(self, messages: list[dict[str, Any]]) -> tuple[CodePlan, Any]: ...

    def write_insight(self, content: str) -> str: ...


class ClaudeAnalyst:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium",
                 client: anthropic.Anthropic | None = None, use_fallbacks: bool | None = None):
        # 認証情報は ANTHROPIC_API_KEY または `ant auth login` のプロファイルから自動取得
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
        if use_fallbacks is None:
            use_fallbacks = os.environ.get("DATAANALYST_FALLBACKS", "1") != "0"
        self.use_fallbacks = use_fallbacks

    def _fallback_kwargs(self) -> dict[str, Any]:
        # 安全分類器による拒否時に、API側で自動的に別モデルで再実行する
        if not self.use_fallbacks:
            return {}
        return {"betas": [FALLBACK_BETA], "fallbacks": "default"}

    @staticmethod
    def _check_stop(response: Any) -> None:
        if response.stop_reason == "refusal":
            detail = getattr(response.stop_details, "explanation", None) if response.stop_details else None
            raise LLMError(f"この問い合わせには回答できませんでした。{detail or ''}")
        if response.stop_reason == "max_tokens":
            raise LLMError("応答が長すぎて途中で切れました。問い合わせを分割してください。")

    def generate_code(self, messages: list[dict[str, Any]]) -> tuple[CodePlan, Any]:
        """コードを生成する。返り値の2つ目は、会話履歴にそのまま追加する assistant の content。"""
        try:
            response = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=16000,
                system=CODE_SYSTEM_PROMPT,
                messages=messages,
                output_config={"effort": self.effort},
                output_format=CodePlan,
                **self._fallback_kwargs(),
            )
        except anthropic.APIError as e:
            raise LLMError(_describe_api_error(e)) from e
        self._check_stop(response)
        plan = response.parsed_output
        if plan is None:
            raise LLMError("コード生成の応答を解釈できませんでした。")
        return plan, response.content

    def write_insight(self, content: str) -> str:
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=8000,
                system=INSIGHT_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": content}],
                output_config={"effort": "low"},
                **self._fallback_kwargs(),
            )
        except anthropic.APIError as e:
            raise LLMError(_describe_api_error(e)) from e
        self._check_stop(response)
        return "".join(b.text for b in response.content if b.type == "text").strip()


def _describe_api_error(e: anthropic.APIError) -> str:
    if isinstance(e, anthropic.AuthenticationError):
        return "Claude API の認証に失敗しました。ANTHROPIC_API_KEY を確認してください。"
    if isinstance(e, anthropic.PermissionDeniedError):
        return "この API キーではモデルを利用する権限がありません。"
    if isinstance(e, anthropic.NotFoundError):
        return "指定したモデルが見つかりません。モデル名を確認してください。"
    if isinstance(e, anthropic.RateLimitError):
        return "レート制限に達しました。少し待ってから再実行してください。"
    if isinstance(e, anthropic.BadRequestError):
        return f"リクエストが不正です: {e.message}"
    if isinstance(e, anthropic.APIStatusError):
        return f"Claude API エラー ({e.status_code}): {e.message}"
    if isinstance(e, anthropic.APIConnectionError):
        return "Claude API に接続できません。ネットワークを確認してください。"
    return f"Claude API エラー: {e}"
