import ollama
import streamlit as st

st.set_page_config(page_title="Local SLM Chat", page_icon="💬", layout="centered")
st.title("💬 Local SLM Chat (Ollama)")


def get_chat_models() -> list[str]:
    """Ollama に登録済みのモデル一覧を取得（埋め込み専用モデルは末尾へ）"""
    try:
        res = ollama.list()
        names = [m.model for m in res.models]
        chat_first = [n for n in names if "bge-m3" not in n and "embed" not in n]
        others = [n for n in names if n not in chat_first]
        return chat_first + others
    except Exception as e:
        st.error(f"Ollama に接続できません: {e}")
        return []


def stream_response(model: str, messages: list[dict[str, str]]):
    stream = ollama.chat(model=model, messages=messages, stream=True)
    for chunk in stream:
        yield chunk["message"]["content"]


with st.sidebar:
    st.header("⚙️ 設定")
    models = get_chat_models()
    if not models:
        st.warning("利用可能なモデルがありません。`ollama list` を確認してください。")
        st.stop()

    selected_model = st.selectbox("使用モデル", models, index=0)
    system_prompt = st.text_area(
        "システムプロンプト（任意）",
        value="あなたは親切で正確なAIアシスタントです。日本語で簡潔に回答してください。",
        height=100,
    )
    if st.button("🗑️ 会話履歴をクリア", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("メッセージを入力してください..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    api_messages = []
    if system_prompt.strip():
        api_messages.append({"role": "system", "content": system_prompt.strip()})
    api_messages.extend(st.session_state.messages)

    with st.chat_message("assistant"):
        reply = st.write_stream(stream_response(selected_model, api_messages))

    st.session_state.messages.append({"role": "assistant", "content": reply})
