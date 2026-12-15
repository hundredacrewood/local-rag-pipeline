import ollama
import streamlit as st

from rag import build_index, retrieve_top_k

st.set_page_config(page_title="Local SLM & Naive RAG", page_icon="💬", layout="centered")
st.title("💬 Local SLM & Naive RAG (Ollama)")


def get_models() -> tuple[list[str], list[str]]:
    """Return (chat_models, embed_models) registered in Ollama."""
    try:
        res = ollama.list()
        names = [m.model for m in res.models]
        embed_models = [n for n in names if "bge-m3" in n or "embed" in n]
        chat_models = [n for n in names if n not in embed_models]
        return chat_models or names, embed_models or names
    except Exception as e:
        st.error(f"Ollama に接続できません: {e}")
        return [], []


def stream_response(model: str, messages: list[dict[str, str]]):
    stream = ollama.chat(model=model, messages=messages, stream=True)
    for chunk in stream:
        yield chunk["message"]["content"]


if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_index" not in st.session_state:
    st.session_state.rag_index = []

with st.sidebar:
    st.header("⚙️ モデル設定")
    chat_models, embed_models = get_models()
    if not chat_models:
        st.warning("利用可能なモデルがありません。`ollama list` を確認してください。")
        st.stop()

    selected_model = st.selectbox("チャットモデル", chat_models, index=0)
    system_prompt = st.text_area(
        "システムプロンプト（任意）",
        value="あなたは親切で正確なAIアシスタントです。日本語で簡潔に回答してください。",
        height=90,
    )

    st.divider()
    st.header("📚 Naive RAG (bge-m3)")
    use_rag = st.toggle("RAG を有効にする", value=True)
    selected_embed_model = st.selectbox("埋め込みモデル", embed_models, index=0)
    top_k = st.slider("取得チャンク数 (Top-K)", min_value=1, max_value=5, value=3)

    uploaded_files = st.file_uploader(
        "ドキュメントを追加 (TXT / MD / PDF / CSV)",
        type=["txt", "md", "pdf", "csv"],
        accept_multiple_files=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("📥 インデックス作成", use_container_width=True):
            if not uploaded_files:
                st.warning("ファイルを先に選択してください。")
            else:
                with st.spinner("bge-m3 でベクトル化中..."):
                    file_items = [(f.name, f.getvalue()) for f in uploaded_files]
                    st.session_state.rag_index = build_index(
                        file_items, embed_model=selected_embed_model
                    )
                st.success(f"{len(st.session_state.rag_index)} チャンク登録完了")
    with col2:
        if st.button("🧹 インデックス消去", use_container_width=True):
            st.session_state.rag_index = []
            st.rerun()

    if st.session_state.rag_index:
        sources = sorted({r["source"] for r in st.session_state.rag_index})
        st.caption(f"登録済み: {len(st.session_state.rag_index)} チャンク ({', '.join(sources)})")

    st.divider()
    if st.button("🗑️ 会話履歴をクリア", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("🔍 参照チャンク (bge-m3 検索結果)"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['source']}** (Chunk #{src['chunk_id']} / Score: `{src['score']:.3f}`)\n\n"
                        f"{src['text']}"
                    )

if prompt := st.chat_input("メッセージを入力してください..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    retrieved: list[dict] = []
    if use_rag and st.session_state.rag_index:
        retrieved = retrieve_top_k(
            prompt,
            st.session_state.rag_index,
            top_k=top_k,
            embed_model=selected_embed_model,
        )

    api_messages = []
    if system_prompt.strip():
        api_messages.append({"role": "system", "content": system_prompt.strip()})

    # 過去の会話履歴（現在のユーザー入力を除く）
    api_messages.extend(
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    )

    if retrieved:
        context_block = "\n\n".join(
            f"[{r['source']} #{r['chunk_id']}]\n{r['text']}" for r in retrieved
        )
        augmented_prompt = (
            "以下の参考資料を根拠にして質問に回答してください。"
            "資料に記載がない事項は推測せず「資料に記載がありません」と答えてください。\n\n"
            f"### 参考資料\n{context_block}\n\n"
            f"### 質問\n{prompt}"
        )
        api_messages.append({"role": "user", "content": augmented_prompt})
    else:
        api_messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        reply = st.write_stream(stream_response(selected_model, api_messages))
        if retrieved:
            with st.expander("🔍 参照チャンク (bge-m3 検索結果)"):
                for src in retrieved:
                    st.markdown(
                        f"**{src['source']}** (Chunk #{src['chunk_id']} / Score: `{src['score']:.3f}`)\n\n"
                        f"{src['text']}"
                    )

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": retrieved}
    )
