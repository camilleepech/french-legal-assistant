"""Known French codes: LEGITEXT identifier ↔ title.

Identifiers are the stable `cid` of each code in the LEGI database. Check any code not listed here
on Légifrance: the id appears in the URL, e.g. https://www.legifrance.gouv.fr/codes/texte_lc/LEGITEXT000006072050
"""

from __future__ import annotations

import re

from unidecode import unidecode

CODES: dict[str, str] = {
    "LEGITEXT000006072050": "Code du travail",
    "LEGITEXT000006070721": "Code civil",
    "LEGITEXT000006069565": "Code de la consommation",
    "LEGITEXT000006069577": "Code général des impôts",
    "LEGITEXT000006070719": "Code pénal",
    "LEGITEXT000006073189": "Code de la sécurité sociale",
    "LEGITEXT000006070716": "Code de procédure civile",
    "LEGITEXT000006071154": "Code de procédure pénale",
    "LEGITEXT000005634379": "Code de commerce",
    "LEGITEXT000006074228": "Code de la route",
    "LEGITEXT000006072665": "Code de la santé publique",
    "LEGITEXT000006074075": "Code de l'urbanisme",
    "LEGITEXT000006074220": "Code de l'environnement",
    "LEGITEXT000006071191": "Code de l'éducation",
    "LEGITEXT000006074096": "Code de la construction et de l'habitation",
    "LEGITEXT000006069414": "Code de la propriété intellectuelle",
}

# Short aliases users type in questions → canonical title (lower-case, accents stripped).
ALIASES: dict[str, str] = {
    "code du travail": "Code du travail",
    "c. trav": "Code du travail",
    "code civil": "Code civil",
    "c. civ": "Code civil",
    "code de la consommation": "Code de la consommation",
    "code conso": "Code de la consommation",
    "code general des impots": "Code général des impôts",
    "cgi": "Code général des impôts",
    "code penal": "Code pénal",
    "code de la securite sociale": "Code de la sécurité sociale",
    "css": "Code de la sécurité sociale",
    "code de procedure civile": "Code de procédure civile",
    "code de procedure penale": "Code de procédure pénale",
    "code de commerce": "Code de commerce",
    "code de la route": "Code de la route",
    "code de la sante publique": "Code de la santé publique",
    "code de l'urbanisme": "Code de l'urbanisme",
    "code de l'environnement": "Code de l'environnement",
    "code de l'education": "Code de l'éducation",
    "code de la construction et de l'habitation": "Code de la construction et de l'habitation",
    "code de la propriete intellectuelle": "Code de la propriété intellectuelle",
}


def slugify(title: str) -> str:
    """'Code général des impôts' → 'code_general_des_impots' (AgentPublic folder naming)."""
    s = unidecode(title).lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def hf_folder(title: str) -> str:
    """Name of the per-code folder in the AgentPublic/legi Hugging Face dataset."""
    return f"legi_{slugify(title)}"


def canonical_title(text: str) -> str | None:
    """Map a free-text code name to its canonical title (None if unknown)."""
    key = unidecode(text).lower().strip().rstrip(".")
    key = re.sub(r"\s+", " ", key)
    if key in ALIASES:
        return ALIASES[key]
    for title in CODES.values():
        if unidecode(title).lower() == key:
            return title
    return None


def find_code_in_text(text: str) -> str | None:
    """Return the canonical title of the first code mentioned in `text`, if any (longest alias wins)."""
    norm = unidecode(text).lower()
    best: tuple[int, str] | None = None
    for alias, title in ALIASES.items():
        pattern = r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])"
        m = re.search(pattern, norm)
        if m and (best is None or len(alias) > best[0]):
            best = (len(alias), title)
    return best[1] if best else None
