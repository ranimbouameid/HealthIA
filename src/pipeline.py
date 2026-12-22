import re
import sys

from src.config import MIN_SCORE
from src.generator import generate
from src.retriever import retrieve
from src.safety import SAFETY_MESSAGES, check_safety

DISCLAIMER = (
    "Information à titre éducatif, qui ne remplace pas l'avis d'un professionnel "
    "de santé. / Educational information only, not a substitute for professional "
    "medical advice."
)
NO_INFO = (
    "Je n'ai pas trouvé d'information suffisamment pertinente dans mes sources "
    "pour répondre à cette question. / I could not find sufficiently relevant "
    "information in my sources to answer this question."
)
EMPTY = (
    "Le modèle n'a pas renvoyé de réponse (un filtre de sécurité a pu se "
    "déclencher). Essayez de reformuler la question."
)

ABSTAIN = re.compile(
    r"no information|not enough information|insufficient information|"
    r"do(es)? not (contain|provide|mention|address|include|explicitly)|no mention",
    re.I,
)

DOSE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?(?:mg|mcg|µg|μg|ml|iu|units?)\b(?!\s?/\s?d?l\b)"
    r"|\b\d+(?:[.,]\d+)?\s?g\b",
    re.I,
)
DOSE_NOTE = (
    "\n\n(Les passages contiennent des posologies, volontairement non reproduites : "
    "la dose doit être fixée par un médecin ou un pharmacien. / Dosing amounts found "
    "in the sources are intentionally omitted: dosing must be set by a doctor or "
    "pharmacist.)"
)


def extract_citations(text):
    """Numéros cités dans un texte, aux formats [1], [2][3] et [1, 2]."""
    nums = set()
    for group in re.findall(r"\[([\d,\s]+)\]", text):
        nums.update(int(x) for x in re.findall(r"\d+", group))
    return nums


def clean_citations(text, n):
    """Supprime les numéros de citation qui n'existent pas (> n)."""
    def fix(m):
        space, body = m.group(1), m.group(2)
        nums = [int(x) for x in re.findall(r"\d+", body)]
        keep = [x for x in nums if 1 <= x <= n]
        if len(keep) == len(nums):
            return m.group(0)
        if not keep:
            return ""
        return f"{space}[{', '.join(map(str, keep))}]"
    return re.sub(r"(\s?)\[([\d,\s]+)\]", fix, text)


def strip_doses(text):
    """Retire les phrases qui contiennent une quantité de médicament."""
    removed = False
    lines = []
    for line in text.split("\n"):
        kept = []
        for s in re.split(r"(?<=[.!?])\s+", line):
            if DOSE.search(s):
                removed = True
            else:
                kept.append(s)
        lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip(), removed


def is_abstention(text):
    """Vrai si la PREMIÈRE phrase dit que les passages ne répondent pas."""
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return bool(ABSTAIN.search(first))


def answer(question, sources=None):
    flag = check_safety(question)
    if flag:
        return {"answer": SAFETY_MESSAGES[flag], "sources": [], "retrieved": [],
                "used_llm": False, "disclaimer": DISCLAIMER,
                "abstained": False, "safety": flag}

    retrieved = retrieve(question, sources=sources, whole_abstracts=True)
    relevant = [p for p in retrieved if p["score"] >= MIN_SCORE]

    if not relevant:
        return {"answer": NO_INFO, "sources": [], "retrieved": retrieved,
                "used_llm": False, "disclaimer": DISCLAIMER,
                "abstained": False, "safety": None}

    text = clean_citations(generate(question, relevant) or EMPTY, len(relevant))
    text, dose_removed = strip_doses(text)
    if dose_removed:
        text += DOSE_NOTE
    abstained = is_abstention(text)
    cited = set() if abstained else extract_citations(text)
    src = [
        {"n": i, "source": p["source"], "url": p["url"],
         "score": p["score"], "cited": i in cited}
        for i, p in enumerate(relevant, start=1)
    ]
    return {"answer": text, "sources": src, "retrieved": retrieved,
            "used_llm": True, "disclaimer": DISCLAIMER,
            "abstained": abstained, "safety": None}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    q = " ".join(sys.argv[1:]) or "Does aspirin reduce the risk of heart disease?"
    r = answer(q)
    print(f"\nQuestion : {q}\n")
    print(r["answer"])
    if r["sources"]:
        print("\nSources :")
        for s in r["sources"]:
            mark = "cité" if s["cited"] else "consulté, non cité"
            print(f"  [{s['n']}] {s['source']} (score {s['score']:.3f}, {mark}) {s['url']}")
    print(f"\n{r['disclaimer']}")