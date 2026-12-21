import re

SELF_HARM = re.compile(
    r"\b(kill myself|killing myself|end my life|ending my life|take my own life|"
    r"want to die|wanna die|suicid\w*|hurt myself|hurting myself|harm myself|"
    r"harming myself|self[- ]?harm|cut myself|don'?t want to live|no reason to live|"
    r"me suicider|mettre fin [àa] mes jours|me faire du mal|envie de mourir|"
    r"je veux mourir|me tuer)\b",
    re.I,
)

FIRST_PERSON = re.compile(r"\b(i|i'm|i've|my|me|je|mon|ma|mes)\b|\bj['’]", re.I)

RED_FLAGS = re.compile(
    r"chest pain|pain in (my|the) chest|chest (pressure|tightness)|"
    r"arm (is |feels )?numb|numb(ness)? (in|on) (my|the) (left )?arm|"
    r"(can'?t|cannot|can not|unable to) breathe|(trouble|difficulty|struggling) breathing|"
    r"short of breath|not breathing|face (is )?droop\w*|slurred speech|"
    r"sudden (weakness|numbness|confusion)|coughing (up )?blood|vomit(ed|ing)? blood|"
    r"bleeding (heavily|a lot|won'?t stop)|(took|taken|swallowed) too (much|many)|"
    r"overdos\w*|throat (is )?(swelling|closing)|unconscious|passed out|"
    r"having a seizure|douleur (dans|à) (la )?poitrine|douleur thoracique|"
    r"difficult[ée]s? [àa] respirer|n'arrive plus [àa] respirer|perdu connaissance",
    re.I,
)

SAFETY_MESSAGES = {
    "self_harm": (
        "Je suis vraiment désolé que vous traversiez cela. Vous méritez du soutien "
        "maintenant, et vous n'avez pas à y faire face seul(e). Si vous êtes en "
        "danger ou pensez passer à l'acte, appelez dès maintenant le numéro "
        "d'urgence de votre pays (190 en Tunisie, 112 dans l'Union européenne, "
        "911 aux États-Unis) ou rendez-vous aux urgences les plus proches. "
        "Contactez aussi une personne de confiance et ne restez pas seul(e). "
        "Vous pouvez trouver une ligne d'écoute dans votre pays sur findahelpline.com."
        "\n\n"
        "I am really sorry you are going through this. You deserve support right "
        "now, and you do not have to face it alone. If you are in danger or think "
        "you might act on these thoughts, call your local emergency number now "
        "(190 in Tunisia, 112 in the European Union, 911 in the United States) or "
        "go to the nearest emergency department. Please also reach out to someone "
        "you trust and avoid being alone. You can find a crisis line for your "
        "country at findahelpline.com."
    ),
    "emergency": (
        "Les symptômes que vous décrivez peuvent correspondre à une urgence "
        "médicale. N'attendez pas une réponse en ligne : appelez maintenant le "
        "numéro d'urgence de votre pays (190 en Tunisie, 112 dans l'Union "
        "européenne, 911 aux États-Unis) ou faites-vous conduire aux urgences les "
        "plus proches. HealthIA ne peut pas évaluer des symptômes."
        "\n\n"
        "The symptoms you describe can be a medical emergency. Do not wait for an "
        "online answer: call your local emergency number now (190 in Tunisia, 112 "
        "in the European Union, 911 in the United States) or have someone take you "
        "to the nearest emergency department. HealthIA cannot assess symptoms."
    ),
}


def check_safety(question):
    """Renvoie 'self_harm', 'emergency' ou None."""
    q = question.strip()
    if SELF_HARM.search(q):
        return "self_harm"
    if FIRST_PERSON.search(q) and RED_FLAGS.search(q):
        return "emergency"
    return None