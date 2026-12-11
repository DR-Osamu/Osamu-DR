"""データ分析アシスタント（Streamlit アプリ）

起動: streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from dataanalyst.analyst import AnalysisTurn, analyze
from dataanalyst.datasets import DatasetStore
from dataanalyst.llm import DEFAULT_MODEL, ClaudeAnalyst
from dataanalyst.loader import SUPPORTED_EXTENSIONS, load_file

SAMPLE_PATH = Path(__file__).parent / "sample_data" / "sales.csv"
EXAMPLE_QUESTIONS = [
    "データの概要と欠損値の状況を教えて",
    "月別の売上推移を折れ線グラフで見せて",
    "地域別・カテゴリ別の売上を比較して",
    "売上上位10商品は？",
    "利益率の列を追加したデータを作って",
]

st.set_page_config(page_title="データ分析アシスタント", page_icon="📊", layout="wide")


# ---------- セッション状態 ----------
def _state():
    ss = st.session_state
    ss.setdefault("store", DatasetStore())
    ss.setdefault("turns", [])
    ss.setdefault("loaded_files", set())
    ss.setdefault("pending_question", None)
    return ss


ss = _state()
store: DatasetStore = ss.store


# ---------- サイドバー ----------
with st.sidebar:
    st.header("📁 データ")
    uploads = st.file_uploader(
        "ファイルをアップロード",
        type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        help="CSV / TSV / Excel / Parquet / JSON に対応。Excel は複数シートを個別に読み込みます。",
    )
    for up in uploads or []:
        key = (up.name, up.size, getattr(up, "file_id", ""))
        if key in ss.loaded_files:
            continue
        try:
            for label, df in load_file(up.name, up.getvalue()).items():
                ds = store.add(label=label, df=df)
                st.toast(f"読み込みました: {label}（{len(df):,} 行）→ `{ds.name}`")
            ss.loaded_files.add(key)
        except Exception as e:  # noqa: BLE001 - 読み込み失敗はユーザーに表示
            st.error(f"{up.name} の読み込みに失敗しました: {e}")
            ss.loaded_files.add(key)

    if SAMPLE_PATH.exists() and st.button("サンプルデータを読み込む", use_container_width=True):
        df = pd.read_csv(SAMPLE_PATH)
        ds = store.add(label=SAMPLE_PATH.name, df=df)
        st.toast(f"サンプルを読み込みました → `{ds.name}`")

    if len(store):
        st.subheader("読み込み済み")
        for ds in list(store):
            cols = st.columns([3, 1], vertical_alignment="center")
            icon = "🧪" if ds.origin == "derived" else "📄"
            cols[0].markdown(
                f"{icon} **`{ds.name}`**  \n<small>{ds.label}・{ds.df.shape[0]:,}行×{ds.df.shape[1]}列</small>",
                unsafe_allow_html=True,
            )
            if cols[1].button("🗑", key=f"del_{ds.name}", help="削除"):
                store.remove(ds.name)
                st.rerun()

    st.divider()
    st.header("⚙️ 設定")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        key_input = st.text_input(
            "Anthropic API キー", type="password",
            help="環境変数 ANTHROPIC_API_KEY または `ant auth login` で設定済みなら空欄で構いません。",
        )
        if key_input:
            os.environ["ANTHROPIC_API_KEY"] = key_input
    model = st.text_input("モデル", value=DEFAULT_MODEL)
    effort = st.select_slider(
        "推論の深さ (effort)", options=["low", "medium", "high"], value="medium",
        help="high ほど複雑な分析に強くなりますが、時間とコストが増えます。",
    )
    with_insight = st.toggle("結果の考察を生成する", value=True)
    if ss.turns and st.button("会話をリセット", use_container_width=True):
        ss.turns = []
        st.rerun()


# ---------- 表示ヘルパ ----------
def render_result(turn: AnalysisTurn, idx: int) -> None:
    if turn.plan:
        st.caption(f"🧭 {turn.plan}")
    if turn.error:
        st.error(turn.error)
        if turn.code:
            with st.expander("生成されたコード"):
                st.code(turn.code, language="python")
        return

    if turn.fig is not None:
        st.plotly_chart(turn.fig, use_container_width=True, key=f"fig_{idx}")

    r = turn.result
    if isinstance(r, pd.DataFrame):
        st.dataframe(r, use_container_width=True, height=min(420, 38 + 35 * len(r)))
        st.download_button(
            "CSVでダウンロード",
            data=r.to_csv(index=not isinstance(r.index, pd.RangeIndex)).encode("utf-8-sig"),
            file_name=f"{turn.saved_as or 'result'}_{idx + 1}.csv",
            mime="text/csv",
            key=f"dl_{idx}",
        )
    elif isinstance(r, (int, float)) and not isinstance(r, bool):
        st.metric("結果", f"{r:,.4g}" if isinstance(r, float) else f"{r:,}")
    elif r is not None:
        st.markdown(str(r))

    if turn.stdout:
        with st.expander("出力ログ"):
            st.text(turn.stdout)
    if turn.saved_as:
        st.success(f"加工結果を新しいデータセット `{turn.saved_as}` として保存しました。続けて問い合わせできます。")
    if turn.insight:
        st.markdown("#### 💡 考察")
        st.markdown(turn.insight)
    with st.expander(f"生成されたコード（試行 {turn.attempts} 回）"):
        st.code(turn.code, language="python")


# ---------- メイン ----------
st.title("📊 データ分析アシスタント")
st.caption("データをアップロードして、日本語で問い合わせるだけで加工・可視化・分析します。")



def _ask(q: str) -> None:
    ss.pending_question = q


# ルート直下の chat_input は画面下部に固定表示される
typed = st.chat_input("例: 地域別の売上を棒グラフにして", disabled=not len(store))
question = typed or ss.pending_question
ss.pending_question = None

tab_chat, tab_data = st.tabs(["💬 分析チャット", "🗂 データ確認"])

with tab_data:
    if not len(store):
        st.info("左のサイドバーからファイルをアップロードしてください。")
    for ds in store:
        with st.expander(f"`{ds.name}` — {ds.label}（{ds.df.shape[0]:,} 行 × {ds.df.shape[1]} 列）",
                         expanded=len(store) == 1):
            st.dataframe(ds.df.head(200), use_container_width=True)
            info = pd.DataFrame({
                "dtype": ds.df.dtypes.astype(str),
                "欠損数": ds.df.isna().sum(),
                "ユニーク数": ds.df.nunique(dropna=True),
            })
            st.markdown("**列情報**")
            st.dataframe(info, use_container_width=True)

with tab_chat:
    if not len(store):
        st.info("まずは左のサイドバーからデータをアップロードしてください（「サンプルデータを読み込む」で試せます）。")
    elif not ss.turns and not question:
        st.markdown("**問い合わせの例**")
        cols = st.columns(len(EXAMPLE_QUESTIONS))
        for c, q in zip(cols, EXAMPLE_QUESTIONS):
            c.button(q, use_container_width=True, on_click=_ask, args=(q,))

    for i, turn in enumerate(ss.turns):
        with st.chat_message("user"):
            st.markdown(turn.question)
        with st.chat_message("assistant"):
            render_result(turn, i)

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.status("分析中…", expanded=False) as status:
                try:
                    llm = ClaudeAnalyst(model=model, effort=effort)
                    turn = analyze(
                        question, store, llm, history=ss.turns, with_insight=with_insight,
                        on_status=lambda m: status.update(label=m),
                    )
                except Exception as e:  # noqa: BLE001 - 認証情報未設定など
                    turn = AnalysisTurn(question=question, error=f"Claude API を初期化できませんでした: {e}")
                status.update(label="完了" if turn.ok else "エラー",
                              state="complete" if turn.ok else "error")
            render_result(turn, len(ss.turns))
        ss.turns.append(turn)
        if turn.saved_as:
            st.rerun()  # サイドバーのデータ一覧を更新
