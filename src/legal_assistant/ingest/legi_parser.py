"""Parse LEGI XML (DILA open data) into `Article` records.

A LEGI archive (`Freemium_legi_global_*.tar.gz` or a daily `LEGI_*.tar.gz`) contains one XML file per
*version* of each article, e.g.

    legi/global/code_et_TNC_en_vigueur/code_en_vigueur/LEGI/TEXT/00/00/06/07/20/LEGITEXT000006072050/
        article/LEGI/ARTI/00/00/06/90/07/LEGIARTI000006900785.xml

We stream the tar (no full extraction: the global dump is several GB) and keep only article files that
belong to the selected codes. Simplified structure of an article file:

    <ARTICLE>
      <META>
        <META_COMMUN><ID>LEGIARTI…</ID><NATURE>Article</NATURE>…</META_COMMUN>
        <META_SPEC><META_ARTICLE>
            <NUM>L1221-19</NUM><ETAT>VIGUEUR</ETAT>
            <DATE_DEBUT>2008-06-27</DATE_DEBUT><DATE_FIN>2999-01-01</DATE_FIN>
        </META_ARTICLE></META_SPEC>
      </META>
      <CONTEXTE>
        <TEXTE cid="LEGITEXT…" nature="CODE">
          <TITRE_TXT c_titre_court="Code du travail" …>Code du travail</TITRE_TXT>
          <TM><TITRE_TM …>Partie législative</TITRE_TM><TM><TITRE_TM>Livre II …</TITRE_TM>…</TM></TM>
        </TEXTE>
      </CONTEXTE>
      <NOTA><CONTENU>…</CONTENU></NOTA>
      <BLOC_TEXTUEL><CONTENU><p>…</p></CONTENU></BLOC_TEXTUEL>
    </ARTICLE>
"""

from __future__ import annotations

import io
import logging
import re
import tarfile
from collections.abc import Iterable, Iterator
from pathlib import Path

from lxml import etree

from ..codes import CODES
from ..models import Article
from ..text import element_text, normalize_article_number

log = logging.getLogger(__name__)

# Versions that are applicable today (ABROGE_DIFF = still in force, repeal scheduled later).
IN_FORCE = {"VIGUEUR", "ABROGE_DIFF"}
FUTURE = {"VIGUEUR_DIFF"}  # in force at a later date

_ARTICLE_PATH_RE = re.compile(r"/article/.*(LEGIARTI\d{12})\.xml$")
_TEXT_ID_RE = re.compile(r"/(LEGITEXT\d{12}|JORFTEXT\d{12})/")
OPEN_END = "2999-01-01"


def _pick_current(elements: list) -> object | None:
    """Among several dated titles (debut/fin attributes), prefer the open-ended one, else the last."""
    if not elements:
        return None
    for el in elements:
        if el.get("fin", OPEN_END) == OPEN_END:
            return el
    return elements[-1]


def parse_article_xml(data: bytes) -> Article | None:
    """Parse one LEGI article XML document. Returns None if it is not an article."""
    root = etree.fromstring(data, parser=etree.XMLParser(recover=True, resolve_entities=False, no_network=True))
    if root is None or root.tag != "ARTICLE":
        return None

    def txt(path: str) -> str:
        el = root.find(path)
        return (el.text or "").strip() if el is not None else ""

    article_id = txt("META/META_COMMUN/ID")
    meta = "META/META_SPEC/META_ARTICLE/"
    number = normalize_article_number(txt(meta + "NUM"))
    status = txt(meta + "ETAT") or "UNKNOWN"
    start = txt(meta + "DATE_DEBUT")
    end = txt(meta + "DATE_FIN") or OPEN_END

    texte = root.find("CONTEXTE/TEXTE")
    text_id = texte.get("cid", "") if texte is not None else ""
    nature = (texte.get("nature", "") if texte is not None else "") or "CODE"
    code_title = ""
    breadcrumb: list[str] = []
    if texte is not None:
        t = _pick_current(texte.findall("TITRE_TXT"))
        if t is not None:
            code_title = (t.get("c_titre_court") or t.text or "").strip()
        tm = texte.find("TM")
        while tm is not None:
            title = _pick_current(tm.findall("TITRE_TM"))
            if title is not None and (title.text or "").strip():
                breadcrumb.append(re.sub(r"\s+", " ", title.text).strip())
            tm = tm.find("TM")
    code_title = code_title or CODES.get(text_id, text_id)

    body = element_text(root.find("BLOC_TEXTUEL/CONTENU"))
    nota = element_text(root.find("NOTA/CONTENU"))

    return Article(
        article_id=article_id,
        text_id=text_id,
        code_title=code_title,
        number=number,
        status=status,
        start_date=start,
        end_date=end,
        breadcrumb=breadcrumb,
        text=body,
        nota=nota,
        nature=nature,
    )


def _wanted(member_name: str, codes: set[str] | None) -> bool:
    if not _ARTICLE_PATH_RE.search(member_name):
        return False
    if codes is None:
        return True
    m = _TEXT_ID_RE.search(member_name)
    return bool(m and m.group(1) in codes)


def iter_articles_from_tar(path: str | Path, codes: Iterable[str] | None = None) -> Iterator[Article]:
    """Stream-parse article versions from a LEGI .tar.gz, filtered by LEGITEXT ids (None = all)."""
    code_set = set(codes) if codes else None
    with tarfile.open(path, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or not _wanted(member.name, code_set):
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            try:
                art = parse_article_xml(f.read())
            except etree.XMLSyntaxError as e:  # pragma: no cover
                log.warning("Bad XML %s: %s", member.name, e)
                continue
            if art:
                yield art


def iter_articles_from_dir(root: str | Path, codes: Iterable[str] | None = None) -> Iterator[Article]:
    """Same as `iter_articles_from_tar` but on an already-extracted directory (or test fixtures)."""
    code_set = set(codes) if codes else None
    for p in sorted(Path(root).rglob("LEGIARTI*.xml")):
        posix = "/" + p.as_posix()
        if code_set is not None:
            m = _TEXT_ID_RE.search(posix)
            if m and m.group(1) not in code_set:
                continue
        art = parse_article_xml(p.read_bytes())
        if art and (code_set is None or art.text_id in code_set):
            yield art


def iter_articles(source: str | Path, codes: Iterable[str] | None = None) -> Iterator[Article]:
    source = Path(source)
    if source.is_dir():
        yield from iter_articles_from_dir(source, codes)
    else:
        yield from iter_articles_from_tar(source, codes)


def read_deletions_from_tar(path: str | Path) -> list[str]:
    """Ids listed in `liste_suppression_legi.dat` of a daily archive (documents removed from LEGI)."""
    ids: list[str] = []
    with tarfile.open(path, mode="r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(".dat") and "suppression" in member.name:
                f = tar.extractfile(member)
                if f:
                    for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                        m = re.search(r"(LEGIARTI\d{12})", line)
                        if m:
                            ids.append(m.group(1))
    return ids


def is_applicable(article: Article, include_future: bool = True) -> bool:
    return article.status in IN_FORCE or (include_future and article.status in FUTURE)
