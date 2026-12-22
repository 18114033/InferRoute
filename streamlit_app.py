import streamlit as st

from inferroute.adapters import OpenAIChatBackend
from inferroute.core import OfflineBackend, route_decision


st.set_page_config(page_title="InferRoute", page_icon="⚡")
st.title("InferRoute")
st.caption("Explainable LLM routing with offline and optional OpenAI execution")

prompt = st.text_area("Prompt", "What is a vector database?", height=140)
fast_model = st.sidebar.text_input("Fast OpenAI model", "gpt-4.1-mini")
capable_model = st.sidebar.text_input("Capable OpenAI model", "gpt-4.1")
use_openai = st.sidebar.checkbox("Use OpenAI API", value=False)

if st.button("Route prompt", type="primary") and prompt.strip():
    decision = route_decision(prompt)
    st.subheader("Routing decision")
    st.json(decision)

    if use_openai:
        try:
            model = fast_model if decision["backend"] == "fast" else capable_model
            api_key = ""
            try:
                api_key = st.secrets.get("OPENAI_API_KEY", "")
            except Exception:
                pass
            result = OpenAIChatBackend(model, api_key=api_key).generate(prompt, max_tokens=256)
            st.subheader("Response")
            st.write(result.text)
            st.caption("Model: %s | TTFT: %.1f ms | Latency: %.1f ms | Output tokens: %d" % (model, result.ttft_ms, result.latency_ms, result.output_tokens))
        except Exception as error:
            st.error("OpenAI execution failed: %s" % error)
            st.info("Add OPENAI_API_KEY to Streamlit Secrets or uncheck Use OpenAI API.")
    else:
        backend = OfflineBackend(decision["backend"], decision["backend"])
        result = backend.generate(prompt, max_tokens=64)
        st.subheader("Offline demo response")
        st.write(result.text)
        st.caption("The offline backend demonstrates routing only; it is not a real language model.")
