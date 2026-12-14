import pytest

from legal_assistant.codes import canonical_title, find_code_in_text, hf_folder
from legal_assistant.generation.citations import extract_citations
from legal_assistant.text import extract_article_mentions, normalize_article_number, tokenize_fr


@pytest.mark.parametrize(
    "raw,expected",
    [("L. 1221-19", "L1221-19"), ("l1234-9", "L1234-9"), ("1240", "1240"), ("4 b", "4 B"),
     ("Article L 3121-27", "L3121-27"), ("9 BIS", "9 bis"), ("R. 4624-10", "R4624-10")],
)
def test_normalize(raw, expected):
    assert normalize_article_number(raw) == expected


def test_mentions():
    assert extract_article_mentions("Que dit l'article L. 1152-1 du code du travail ?") == ["L1152-1"]
    assert extract_article_mentions("l'article 1240 a été modifié") == ["1240"]
    assert extract_article_mentions("Comment calculer mes congés ?") == []


def test_tokenizer_keeps_article_numbers():
    toks = tokenize_fr("Le préavis prévu à l'article L. 1234-1 du Code du travail")
    assert "l1234-1" in toks
    assert "le" not in toks


def test_codes():
    assert canonical_title("CGI") == "Code général des impôts"
    assert find_code_in_text("selon le code civil, art 1240") == "Code civil"
    assert find_code_in_text("Code de la sécurité sociale") == "Code de la sécurité sociale"
    assert hf_folder("Code général des impôts") == "legi_code_general_des_impots"
    assert hf_folder("Code de l'urbanisme") == "legi_code_de_l_urbanisme"


def test_extract_citations():
    ans = (
        "Le préavis est d'un mois [Code du travail, art. L1234-1]. Voir aussi l'article 1240 du Code civil "
        "et [Code civil, article 144]. Rappel : article L1234-1."
    )
    cites = {str(c) for c in extract_citations(ans)}
    assert cites == {"Code du travail, art. L1234-1", "Code civil, art. 1240", "Code civil, art. 144"}
