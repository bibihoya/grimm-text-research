"""Assemble the fifteen matched tales offline from the recorded source archive.

No source is relabelled merely because the translation is attributed to the
same person. The archive retains the library text, Aria-Art HTML and user input.
Run with --package-inputs once to package the downloaded inputs in .cache;
ordinary runs need only source_audit/added_sources.zip and existing Facetia files.
"""

import argparse
import csv
import difflib
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup, Tag

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
ARCHIVE = BASE / "source_audit/added_sources.zip"
BOOK = "https://avtor.karelia.ru/elbibl/sborniki/grimm/index.html"
ARIA = "https://aria-art.ru/0/B/Brat%27ja%20Grimm.%20Tri%20prjahi%20%28O.%20Kondakova%29/1.html"
WOLF = "https://literator.info/volk-i-semero-kozlyat-wppost-26250/"
SIX = "https://literator.info/vshesterom-vsyu-zemlyu-obojdem-wppost-26394/"
VERSIONS = {"polevoy", "petnikov", "vvedensky"}
ADDED = {"5": "Волк и семеро козлят", "14": "Три пряхи", "24": "Госпожа Метелица",
         "32": "Смышлёный Ганс", "71": "Вшестером, целый свет обойдём"}
BOOK_RANGES = {"32": (49, 60), "34": (114, 119), "71": (147, 155), "119": (249, 254)}
WORD = re.compile(r"[^\W\d_]+(?:[-\u2011][^\W\d_]+)*", re.UNICODE)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader), reader.fieldnames


def csv_bytes(rows, fields):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue().encode("utf-8-sig")


def normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ").lstrip("\ufeff")


def canonical(text):
    return re.sub(r"\s+", "", normalize(text)).lower().replace("ё", "е")


def project_whitespace(old, book):
    """Use book characters, retaining earlier transcription's spacing on matches.

    This is recorded as layout reconstruction, never as native PDF paragraphs.
    The non-whitespace character stream is checked against the library source.
    """
    old_chars = [(i, c) for i, c in enumerate(old) if not c.isspace()]
    new_chars = [(i, c) for i, c in enumerate(book) if not c.isspace()]
    left = "".join(c.lower().replace("ё", "е") for _, c in old_chars)
    right = "".join(c.lower().replace("ё", "е") for _, c in new_chars)
    matcher = difflib.SequenceMatcher(None, left, right, autojunk=False)
    if matcher.ratio() < .98:
        raise ValueError("Earlier transcription differs too much to project its layout")
    gaps = {}
    for a, b, count in matcher.get_matching_blocks():
        for offset in range(1, count):
            oi = a + offset
            old_gap = old[old_chars[oi - 1][0] + 1:old_chars[oi][0]]
            gaps[b + offset] = old_gap
    result = []
    for index, (position, char) in enumerate(new_chars):
        if index:
            fallback = book[new_chars[index - 1][0] + 1:position]
            result.append(gaps.get(index, fallback))
        result.append(char)
    result = "".join(result).strip() + "\n"
    assert re.sub(r"\s+", "", result) == re.sub(r"\s+", "", book)
    return result, matcher.ratio()


def package_inputs():
    cache = ROOT / ".cache"
    entries = {
        "karelia/index.html": cache / "karelia_index.html",
        "karelia/workspace.js": cache / "karelia_asset_workspace.js",
        "karelia/searchtext.js": cache / "karelia_searchtext.js",
        "aria/tri_pryahi.html": cache / "aria_tripryahi.html",
        "user/gospozha_metelitsa.docx": Path(r"C:\Users\1\Downloads\Госпожа метелица.docx"),
        "user/volk_i_semero_kozlyat.txt": Path(r"C:\Users\1\.codex\attachments\0c6943ca-be8e-4648-80f9-eccf566663cc\Pasted text.txt"),
        # Keep the original transcriptions for an auditable change of source.
        "previous/khm034_vvedensky.txt": BASE / "texts_draft/khm034_vvedensky.txt",
        "previous/khm119_vvedensky.txt": BASE / "texts_draft/khm119_vvedensky.txt",
    }
    if ARCHIVE.exists():
        raise FileExistsError("Source archive already exists; ordinary runs do not repackage it")
    sources = {name: path.read_bytes() for name, path in entries.items()}
    metadata = {
        "sources": {"karelia": BOOK, "aria": ARIA, "user_wolf_url": WOLF, "user_six_url": SIX},
        "sha256": {name: sha(data) for name, data in sources.items()},
        "note": "Public source snapshots and user-supplied transcriptions; no access to the Literator body was available (HTTP 429).",
    }
    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sources.items():
            archive.writestr(name, data)
        archive.writestr("sources.json", json.dumps(metadata, ensure_ascii=False, indent=2))


def book_texts(archive):
    config = json.loads(archive.read("karelia/workspace.js").decode("utf-8-sig"))
    items = json.loads(archive.read("karelia/searchtext.js").decode("utf-8-sig"))["pages"]["page"]
    pages = {int(item["@ID"]): normalize(item.get("#text", "")) for item in items}
    if len(pages) != len(items) or len(pages) != 278:
        raise ValueError("Library page map is incomplete or duplicated")
    result = {}
    for khm, (start, stop) in BOOK_RANGES.items():
        title = next(item["title"].strip() for item in config["toc"]["children"] if item["page"] == start)
        segments = [pages[i].strip() for i in range(start, stop + 1)]
        heading_pattern = r"\s+".join("".join("[ЕЁ]" if char in "ЕЁ" else re.escape(char) for char in word) for word in title.split())
        heading = re.match(heading_pattern, segments[0], re.IGNORECASE)
        if not heading:
            raise ValueError(f"Missing Russian chapter heading: KHM {khm}")
        segments[0] = segments[0][heading.end():].strip()
        body = "\n\n".join(part for part in segments if part).strip() + "\n"
        latin = re.findall(r"[A-Za-zÄäÖöŠšŽž]", body)
        if latin:
            raise ValueError(f"Foreign-language content in Russian chapter {khm}: {latin[:10]}")
        result[khm] = body, title.capitalize(), start, stop
    return result


def polevoy_texts():
    soup = BeautifulSoup((BASE / "source_audit/facetia_4039.html").read_bytes(), "html.parser")
    result = {}
    for heading in soup.find_all("h2"):
        match = re.fullmatch(r"(\d+)\.\s+(.+)", heading.get_text(" ", strip=True))
        if not match or match[1] not in ADDED or match[1] in result:
            continue
        paragraphs = []
        for node in heading.next_siblings:
            if isinstance(node, Tag) and node.name == "h2":
                break
            if not isinstance(node, Tag):
                continue
            for ref in node.select(".footnoteref, sup"):
                ref.decompose()
            for br in node.find_all("br"):
                br.replace_with("\n")
            text = node.get_text("", strip=False).strip()
            if text:
                paragraphs.append(text)
        # Alternative titles belong to metadata, not to the linguistic sample.
        while paragraphs and paragraphs[0].startswith("Другие названия:"):
            paragraphs.pop(0)
        result[match[1]] = "\n\n".join(paragraphs).strip() + "\n", match[2]
    if set(result) != set(ADDED):
        raise ValueError("Polevoy collection does not cover the chosen five tales")
    return result


def user_metelitsa(data):
    with zipfile.ZipFile(io.BytesIO(data)) as docx:
        root = ET.fromstring(docx.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs = ["".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
                  for p in root.findall(".//w:p", ns)]
    start = next(i for i, p in enumerate(paragraphs) if p.startswith("Была у одной вдовы дочь"))
    body = "\n\n".join(p for p in paragraphs[start:] if p).strip() + "\n"
    if not body.rstrip().endswith("осталась у неё на коже на всю жизнь."):
        raise ValueError("Metelitsa transcription ending changed")
    return body


def assemble():
    old_rows, old_fields = read_csv(BASE / "source_manifest.csv")
    for row in old_rows:
        if sha((BASE / row["local_text"]).read_bytes()) != row["sha256"]:
            raise ValueError(f"Refusing to overwrite modified corpus file {row['local_text']}")
    fields = old_fields + [name for name in ["source_snapshot", "source_sha256", "source_pages", "layout_status", "verification_sources"] if name not in old_fields]
    rows = {(r["khm"], r["version"]): {f: r.get(f, "") for f in fields} for r in old_rows}
    staged = {}
    petnikov, pet_fields = read_csv(BASE / "petnikov/index.csv")
    petnikov = {r["khm"]: r for r in petnikov}
    polevoy = polevoy_texts()
    with zipfile.ZipFile(ARCHIVE) as archive:
        metadata = json.loads(archive.read("sources.json"))
        for name, digest in metadata["sha256"].items():
            if sha(archive.read(name)) != digest:
                raise ValueError(f"Source snapshot changed: {name}")
        book = book_texts(archive)
        book_intro = BeautifulSoup(archive.read("karelia/index.html"), "html.parser").get_text(" ")
        if "Введенского" not in book_intro or "1992" not in book_intro:
            raise ValueError("Missing library attribution")
        # Use the library's character stream, not an unverified source relabelling.
        for khm in ["34", "119"]:
            previous = archive.read(f"previous/khm{khm.zfill(3)}_vvedensky.txt").decode("utf-8-sig")
            body, title, start, stop = book[khm]
            projected, ratio = project_whitespace(previous, body)
            row = rows[khm, "vvedensky"]
            staged[BASE / row["local_text"]] = projected.encode("utf-8")
            row.update(source_url=BOOK, source_edition="НБ Республики Карелия, электронное издание 2026; русский текст по переизданию Лицей, 1992 (по вводной заметке)",
                       sha256=sha(projected.encode("utf-8")), source_snapshot="source_audit/added_sources.zip!karelia/searchtext.js",
                       source_sha256=sha(archive.read("karelia/searchtext.js")), source_pages=f"physical {start}-{stop}",
                       layout_status="whitespace_projected_from_previous_transcription",
                       verification_sources="Previous transcription: " + ("https://knigi.app/chitat/grimm-umnaya-elza/" if khm == "34" else "https://knigi.app/chitat/grimm-semero-hrabretsov/"),
                       processing_note=f"Library character stream checked exactly excluding whitespace. Earlier transcription layout projected at similarity {ratio:.6f}; letter ё follows library. Previous input retained in added_sources.zip. Paragraphs need verification against page layout.")
        wolf_input = normalize(archive.read("user/volk_i_semero_kozlyat.txt").decode("utf-8-sig"))
        wolf_body, wolf_edition = wolf_input.rsplit("Братья Гримм. Сказки.", 1)
        wolf_body = wolf_body.strip() + "\n"
        aria = BeautifulSoup(archive.read("aria/tri_pryahi.html"), "html.parser")
        paragraphs = [p.get_text("", strip=False).strip() for p in aria.find_all("p")]
        start = next(i for i, p in enumerate(paragraphs) if p.startswith("Жила на свете девушка"))
        stop = next(i for i, p in enumerate(paragraphs[start:], start) if p.startswith("Так девушка и избавилась навсегда"))
        spinners = "\n\n".join(p for p in paragraphs[start:stop + 1] if p).strip() + "\n"
        vvedensky = {
            "5": (wolf_body, "Волк и семеро козлят", WOLF, "Братья Гримм. Сказки." + wolf_edition.strip(), "user/volk_i_semero_kozlyat.txt", "user_paragraphs", "User-provided text; final bibliography removed from analytical text; website body not downloaded (429).", ""),
            "14": (spinners, "Три пряхи", ARIA, "М.: Детская литература, 1979; ил. О. Кондаковой; атрибуция Введенскому подтверждена каталогом издания", "aria/tri_pryahi.html", "html_paragraphs", "HTML headings, navigation and illustrations excluded; paragraphs retained.", "https://fantlab.ru/edition45776"),
            "24": (user_metelitsa(archive.read("user/gospozha_metelitsa.docx")), "Госпожа Метелица", "", "Год и издательство не указаны в предоставленном DOCX; подпись: пересказ А. Введенского под редакцией С. Маршака", "user/gospozha_metelitsa.docx", "docx_paragraphs", "User-provided DOCX; title, authors and translator credit excluded; complete body retained.", ""),
        }
        for khm in ["32", "71"]:
            body, title, start, stop = book[khm]
            vvedensky[khm] = (body, "Глупый Ганс" if khm == "32" else "Вшестером всю землю обойдём", BOOK,
                              "НБ Республики Карелия, электронное издание 2026; русский текст по переизданию Лицей, 1992 (по вводной заметке)",
                              "karelia/searchtext.js", "page_boundaries_only",
                              f"Russian pages {start}-{stop} extracted in order; header and Karelian text excluded. Page breaks retained; original paragraph and dialogue line breaks not available in search layer, require verification.",
                              SIX if khm == "71" else "")
        for khm, reference in ADDED.items():
            text, title = polevoy[khm]
            for version, body, title, url, edition, snapshot, layout, note, verify in [
                ("polevoy", text, title, "https://facetia.ru/node/4039", "1895 (по атрибуции Facetia)", "source_audit/facetia_4039.html", "html_paragraphs", "Extracted the first matching KHM heading before the legends; title/alternative titles excluded.", ""),
                ("vvedensky", *vvedensky[khm]),
            ]:
                path = BASE / f"texts_draft/khm{int(khm):03}_{version}.txt"
                data = body.encode("utf-8")
                staged[path] = data
                row = {f: "" for f in fields}
                is_library = url == BOOK
                row.update(khm=khm, reference_title=reference, version=version, title=title,
                           source_access="user_provided_docx" if khm == "24" and version == "vvedensky" else "user_provided_web_transcription" if khm == "5" and version == "vvedensky" else "public_web_text",
                           edition_verified_against_scan="no", source_url=url, source_edition=edition,
                           audience_status="child_retelling; individual_edition_provenance_needs_verification" if version == "vvedensky" else "full_translation; adult_addressing_not_established_for_this_edition",
                           local_text=path.relative_to(BASE).as_posix(), text_status="draft_extracted; proofreading_pending",
                           sha256=sha(data), processing_note=note, layout_status=layout, verification_sources=verify,
                           source_snapshot="source_audit/added_sources.zip!" + snapshot if version == "vvedensky" else snapshot,
                           source_sha256=sha(archive.read(snapshot)) if version == "vvedensky" else sha((BASE / snapshot).read_bytes()),
                           source_pages=f"physical {book[khm][2]}-{book[khm][3]}" if is_library else "")
                rows[khm, version] = row
            rec = petnikov[khm]
            if sha((BASE / rec["local_text"]).read_bytes()) != rec["sha256"]:
                raise ValueError(f"Petnikov source modified: {khm}")
            row = {f: "" for f in fields}
            row.update(khm=khm, reference_title=reference, version="petnikov", title=rec["title"],
                       source_access="public_web_text", edition_verified_against_scan="no",
                       source_url=rec["source_url"], source_edition=rec["edition"],
                       audience_status="translation_label; adult_addressing_not_assumed",
                       local_text=rec["local_text"], text_status="draft_extracted; proofreading_pending",
                       sha256=rec["sha256"], processing_note=rec["notes"], layout_status="html_paragraphs",
                       source_snapshot=rec["source_snapshot"], source_sha256=rec["source_sha256"])
            rows[khm, "petnikov"] = row
    ordered = [rows[key] for key in sorted(rows, key=lambda x: (int(x[0]), ["polevoy", "petnikov", "vvedensky"].index(x[1])))]
    groups = {r["khm"] for r in ordered}
    assert len(ordered) == 45 and len(groups) == 15
    assert all({r["version"] for r in ordered if r["khm"] == khm} == VERSIONS for khm in groups)
    for row in ordered:
        path = BASE / row["local_text"]
        data = staged.get(path, path.read_bytes() if path.exists() else b"")
        text = data.decode("utf-8-sig")
        if sha(data) != row["sha256"] or len(WORD.findall(text)) < 30 or "\ufffd" in text:
            raise ValueError(f"Invalid or incomplete text: {row['khm']}/{row['version']}")
    staged[BASE / "source_manifest.csv"] = csv_bytes(ordered, fields)
    matched = [petnikov[khm] for khm in sorted(groups, key=int)]
    staged[BASE / "petnikov/matched_sample.csv"] = csv_bytes(matched, pet_fields)
    previous = {path: path.read_bytes() if path.exists() else None for path in staged}
    try:
        for path, data in staged.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    except Exception:
        for path, data in previous.items():
            if data is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(data)
        raise
    print("Corpus verified: 15 matched tales, 45 records and 45 existing text paths.")
    print("Counts:", {v: sum(r["version"] == v for r in ordered) for v in VERSIONS})
    print("Added KHM:", ", ".join(sorted(ADDED, key=int)))
    print("Book-origin layout requiring verification:", [r["khm"] for r in ordered if r["layout_status"] in {"page_boundaries_only", "whitespace_projected_from_previous_transcription"}])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-inputs", action="store_true", help="Package downloaded source inputs once")
    args = parser.parse_args()
    if args.package_inputs:
        package_inputs()
    assemble()
