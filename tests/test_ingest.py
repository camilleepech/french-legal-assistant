import tarfile

from legal_assistant.ingest.chunking import chunk_article
from legal_assistant.ingest.legi_parser import is_applicable, iter_articles, parse_article_xml
from legal_assistant.models import Article

from .conftest import FIXTURES


def _all():
    return {a.article_id: a for a in iter_articles(FIXTURES)}


def test_parse_article_fields():
    arts = _all()
    a = arts["LEGIARTI900000000001"]
    assert a.number == "L1234-1"
    assert a.code_title == "Code du travail"
    assert a.text_id == "LEGITEXT000006072050"
    assert a.status == "VIGUEUR"
    assert a.breadcrumb[0] == "Partie législative"
    assert len(a.breadcrumb) == 5
    assert "préavis d'un mois" in a.text
    assert "\n" in a.text  # paragraphs preserved
    assert a.url.endswith("/codes/article_lc/LEGIARTI900000000001")


def test_number_normalised_and_nota():
    arts = _all()
    assert arts["LEGIARTI900000000003"].number == "L1221-19"  # "L. 1221-19" in the XML
    assert "1er octobre 2016" in arts["LEGIARTI900000000010"].nota


def test_applicability_filters_old_versions():
    arts = _all()
    assert is_applicable(arts["LEGIARTI900000000001"])
    assert not is_applicable(arts["LEGIARTI900000000002"])  # MODIFIE
    assert not is_applicable(arts["LEGIARTI900000000012"])  # ABROGE


def test_code_filter():
    civil = list(iter_articles(FIXTURES, ["LEGITEXT000006070721"]))
    assert civil and all(a.code_title == "Code civil" for a in civil)


def test_tar_streaming(tmp_path):
    archive = tmp_path / "LEGI_20260101-000000.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(FIXTURES, arcname="20260101-000000/legi")
    arts = list(iter_articles(archive, ["LEGITEXT000006072050"]))
    assert {a.number for a in arts} == {"L1234-1", "L1221-19", "L3121-27"}


def test_non_article_xml_ignored():
    assert parse_article_xml(b"<TEXTELR><META/></TEXTELR>") is None


def test_chunking_short_and_long():
    a = _all()["LEGIARTI900000000010"]
    chunks = chunk_article(a)
    assert len(chunks) == 1
    assert chunks[0].chunk_text.startswith("Code civil - Article 1240\n")
    assert "NOTA" in chunks[0].text

    long = Article("LEGIARTI1", "LEGITEXT000006069577", "Code général des impôts", "197", "VIGUEUR",
                   "2025-01-01", "2999-01-01", ["Livre premier"], "\n".join(["Paragraphe " + "x" * 400] * 20))
    parts = chunk_article(long, max_chars=1000)
    assert len(parts) > 1
    assert all(len(p.text) <= 1000 for p in parts)
    assert len({p.point_id for p in parts}) == len(parts)
    assert "(partie 1/" in parts[0].chunk_text
