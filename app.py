import html

import streamlit as st

from src.config import MIN_SCORE, ROOT, TOP_K
from src.pipeline import answer
from src.retriever import retrieve

MAX_CHARS = 500
CSS_PATH = ROOT / "style.css"
EXAMPLES = [
    "Does aspirin reduce the risk of heart disease?",
    "What are the side effects of ibuprofen?",
    "What are the symptoms of migraine?",
]
SOURCES = {
    "PubMedQA": "src_pubmed",
    "MedicationQA": "src_med",
    "MedQuAD": "src_medquad",
}

LOGO = (
    '<svg viewBox="0 0 64 64" fill="none" stroke="#1d6fe0" stroke-width="3" '
    'stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M32 56C10 40 4 26 12 16C18 9 28 11 32 19C36 11 46 9 52 16C60 26 54 40 32 56Z"/>'
    '<polyline points="14,33 24,33 28,25 34,43 38,33 50,33"/></svg>'
)
HERO = (
    '<div class="hero"><h1>Ask <span>HealthIA</span></h1>'
    '<p>Get accurate and reliable answers to your medical questions ♥</p></div>'
)

st.set_page_config(page_title="HealthIA", page_icon="🩺", layout="centered")


def load_css():
    try:
        css = CSS_PATH.read_text(encoding="utf-8")
    except OSError:
        return  # sans style.css, la page s'affiche avec l'habillage par défaut
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def esc(text):
    """Échappe le HTML (et le signe $, que Streamlit lirait comme des maths)."""
    return html.escape(str(text)).replace("$", "&#36;")


def safe_url(url):
    return url if str(url).startswith(("http://", "https://")) else ""


def chip(s):
    label = f'<b>{s["n"]}</b>{esc(s["source"])}'
    url = safe_url(s["url"])
    if url:
        return (f'<a class="chip" href="{html.escape(url, quote=True)}" target="_blank" '
                f'rel="noopener noreferrer">{label} ↗</a>')
    return f'<span class="chip">{label}</span>'


def passage_html(p, sources_by_n):
    if p["score"] < MIN_SCORE:
        state, cls = "discarded (score too low)", "psg dropped"
    else:
        cited = sources_by_n.get(p["rank"], {}).get("cited", False)
        state = "used and cited" if cited else "used, not cited"
        cls = "psg"
    url = safe_url(p["url"])
    link = (f' · <a href="{html.escape(url, quote=True)}" target="_blank" '
            f'rel="noopener noreferrer">source ↗</a>') if url else ""
    return (
        f'<div class="{cls}"><div class="h">#{p["rank"]} · {esc(p["source"])} '
        f'· score {p["score"]:.3f} · {state}{link}</div>{esc(p["text"])}</div>'
    )


@st.cache_resource(show_spinner="Loading the search model...")
def warmup():
    """Charge le modèle et l'index une seule fois, au démarrage."""
    retrieve("warmup")
    return True


def set_pending(text):
    st.session_state["pending"] = text


def clear_chat():
    st.session_state["history"] = []


def render_result(result):
    if result["used_llm"]:
        st.markdown(result["answer"])
    else:
        st.info(result["answer"])

    cited = [s for s in result["sources"] if s["cited"]]
    if cited:
        chips = "".join(chip(s) for s in cited)
        st.markdown(f'<div class="chips"><span class="lbl">Sources:</span>{chips}</div>',
                    unsafe_allow_html=True)
    st.caption(result["disclaimer"])

    if result.get("safety"):
        return  # message d'urgence ou de détresse : pas de détail de recherche

    sources_by_n = {s["n"]: s for s in result["sources"]}
    n_used = len(result["sources"])
    with st.expander("How this answer was built"):
        st.caption(
            f"The question is compared to the whole corpus and the {TOP_K} closest "
            f"passages are retrieved. {n_used} reached the minimum score ({MIN_SCORE}) "
            "and were sent to the language model."
            + ("" if n_used else " None was relevant enough: the language model was not called.")
        )
        st.markdown("".join(passage_html(p, sources_by_n) for p in result["retrieved"]),
                    unsafe_allow_html=True)


# ---------- Page ----------

load_css()
warmup()
st.session_state.setdefault("history", [])

with st.sidebar:
    st.markdown(
        f'<div class="brand">{LOGO}<div class="name">Health<span>IA</span></div>'
        '<div class="tag">Your intelligent healthcare assistant</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("**Trusted sources**")
    selected = [name for name, key in SOURCES.items() if st.checkbox(name, value=True, key=key)]
    st.caption("HealthSearchQA contains questions only, so it is used to test the "
               "system, not as a source.")
    st.markdown("**About**")
    st.markdown(
        "HealthIA answers **from retrieved medical documents** (RAG), not from the "
        "language model's memory alone. If the sources do not contain the answer, "
        "it says so instead of guessing. Ask your questions in **English**."
    )
    st.info("This assistant is for informational purposes only and does not "
            "replace professional medical advice.")

top_l, top_r = st.columns([5, 1.3])
top_l.markdown(HERO, unsafe_allow_html=True)
top_r.button("Clear chat", key="clear", on_click=clear_chat, use_container_width=True)

prompt = st.chat_input("Type your medical question...", max_chars=MAX_CHARS)
question = (prompt or st.session_state.pop("pending", None) or "").strip()

for turn in st.session_state["history"]:
    with st.chat_message("user"):
        st.markdown(esc(turn["q"]))
    with st.chat_message("assistant", avatar="🩺"):
        render_result(turn["result"])

if not st.session_state["history"] and not question:
    st.caption("Try asking:")
    cols = st.columns(len(EXAMPLES))
    for i, (col, ex) in enumerate(zip(cols, EXAMPLES)):
        col.button(ex, key=f"ex{i}", on_click=set_pending, args=(ex,),
                   use_container_width=True)

if question:
    with st.chat_message("user"):
        st.markdown(esc(question))
    with st.chat_message("assistant", avatar="🩺"):
        if len(question) < 5:
            st.info("Please write a complete question.")
        elif not selected:
            st.info("Select at least one source in the sidebar.")
        else:
            try:
                with st.spinner("Searching the documents and writing the answer..."):
                    result = answer(question, sources=selected)
                render_result(result)
                st.session_state["history"].append({"q": question, "result": result})
            except Exception as e:
                st.error("An error occurred (service quota or connection). "
                         "Please try again in a minute.")
                st.caption(f"Technical detail: {type(e).__name__}")