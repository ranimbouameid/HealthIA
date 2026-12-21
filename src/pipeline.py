import re
import sys

from src.config import MIN_SCORE
from src.generator import generate
from src.retriever import retrieve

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


def extract_citations(text):
    """Numéros cités dans un texte, aux formats [1], [2][3] et [1, 2]."""
    nums = set()
    for group in re.findall(r"\[([\d,\s]+)\]", text):
        nums.update(int(x) for x in re.findall(r"\d+", group))
    return nums


def answer(question, sources=None):
    retrieved = retrieve(question, sources=sources, whole_abstracts=True)
    relevant = [p for p in retrieved if p["score"] >= MIN_SCORE]

    if not relevant:
        return {"answer": NO_INFO, "sources": [], "retrieved": retrieved,
                "used_llm": False, "disclaimer": DISCLAIMER}

    text = generate(question, relevant) or EMPTY

    cited = extract_citations(text)
    src = [
        {"n": i, "source": p["source"], "url": p["url"],
         "score": p["score"], "cited": i in cited}
        for i, p in enumerate(relevant, start=1)
    ]
    return {"answer": text, "sources": src, "retrieved": retrieved,
            "used_llm": True, "disclaimer": DISCLAIMER}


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