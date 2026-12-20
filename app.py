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
NOTICE = (
    "Information éducative : elle ne remplace pas l'avis d'un professionnel de "
    "santé. Posez vos questions en anglais."
)

st.set_page_config(page_title="HealthIA", page_icon="🩺", layout="centered")


def load_css():
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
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
        state, cls = "écarté (score trop bas)", "psg dropped"
    else:
        cited = sources_by_n.get(p["rank"], {}).get("cited", False)
        state = "utilisé et cité" if cited else "utilisé, non cité"
        cls = "psg"
    url = safe_url(p["url"])
    link = (f' · <a href="{html.escape(url, quote=True)}" target="_blank" '
            f'rel="noopener noreferrer">source ↗</a>') if url else ""
    return (
        f'<div class="{cls}"><div class="h">#{p["rank"]} · {esc(p["source"])} '
        f'· score {p["score"]:.3f} · {state}{link}</div>{esc(p["text"])}</div>'
    )


@st.cache_resource(show_spinner="Chargement du modèle de recherche...")
def warmup():
    """Charge le modèle et l'index une seule fois, au démarrage."""
    retrieve("warmup")
    return True


def trigger():
    st.session_state["go"] = True


def set_question(text):
    st.session_state["question"] = text


def render(result):
    st.markdown(
        f'<div class="asked">Réponse à : <i>{esc(st.session_state["asked"])}</i></div>',
        unsafe_allow_html=True,
    )

    with st.container(key="answer_card"):
        if result["used_llm"]:
            st.markdown(result["answer"])
        else:
            st.info(result["answer"])
        cited = [s for s in result["sources"] if s["cited"]]
        if cited:
            chips = "".join(chip(s) for s in cited)
            st.markdown(
                f'<div class="chips"><span class="lbl">Sources</span>{chips}</div>',
                unsafe_allow_html=True,
            )
        st.caption(result["disclaimer"])

    sources_by_n = {s["n"]: s for s in result["sources"]}
    n_used = len(result["sources"])
    with st.expander("Comment cette réponse a été construite"):
        st.caption(
            f"Le système compare la question à tout le corpus et retrouve les {TOP_K} "
            f"passages les plus proches. {n_used} ont atteint le score minimum "
            f"({MIN_SCORE}) et ont été transmis au modèle de langage."
            + ("" if n_used else " Aucun n'était assez pertinent : le modèle n'a pas été sollicité.")
        )
        st.markdown(
            "".join(passage_html(p, sources_by_n) for p in result["retrieved"]),
            unsafe_allow_html=True,
        )


# ---------- Page ----------

load_css()
warmup()

st.title("HealthIA")
st.markdown(
    '<p class="sub">Des réponses de santé fondées sur des documents médicaux.</p>',
    unsafe_allow_html=True,
)

col_q, col_b = st.columns([5, 1.4])
col_q.text_input(
    "Votre question", key="question", max_chars=MAX_CHARS,
    placeholder="Posez votre question, par exemple : Does aspirin reduce heart disease risk?",
    label_visibility="collapsed", on_change=trigger,
)
col_b.button("Demander", type="primary", key="ask", on_click=trigger,
             use_container_width=True)
st.warning(NOTICE)

if "result" not in st.session_state:
    st.caption("Essayez :")
    cols = st.columns(len(EXAMPLES))
    for i, (col, ex) in enumerate(zip(cols, EXAMPLES)):
        col.button(ex, key=f"ex{i}", on_click=set_question, args=(ex,),
                   use_container_width=True)

if st.session_state.pop("go", False):
    q = st.session_state.get("question", "").strip()
    if len(q) < 5:
        st.info("Écrivez une question complète (au moins quelques mots).")
    else:
        try:
            with st.spinner("Recherche des passages et génération de la réponse..."):
                st.session_state["result"] = answer(q)
                st.session_state["asked"] = q
        except Exception as e:
            st.session_state.pop("result", None)
            st.error("Une erreur est survenue (quota du service ou connexion). "
                     "Réessayez dans une minute.")
            st.caption(f"Détail technique : {type(e).__name__}")

if "result" in st.session_state:
    render(st.session_state["result"])

with st.expander("À propos"):
    st.markdown(
        "HealthIA répond **à partir de documents médicaux retrouvés** (architecture RAG), "
        "et non de la seule mémoire du modèle. **Corpus** : résumés d'articles PubMed "
        "(PubMedQA) et fiches sur les médicaments (MedicationQA). Si les sources ne "
        "contiennent pas la réponse, le système le dit au lieu d'inventer."
    )
    st.caption("Sentence Transformers · FAISS · Gemini")