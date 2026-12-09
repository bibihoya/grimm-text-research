"""Collect the Petnikov texts published by Facetia and index their provenance.

Run without arguments to extract from cached HTML only. Pass --download to
download missing source pages, respecting the site's 10-second crawl delay.
Only the existing paired sample is added to source_manifest.csv; the full
Petnikov collection is indexed separately in petnikov/index.csv.
"""

import argparse
import copy
import csv
import hashlib
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup, Tag


BASE = Path(__file__).resolve().parent
CACHE = BASE / "source_audit"
OUTPUT = BASE / "petnikov"
SITE = "https://facetia.ru"
INDEX_NODE = 4063
VOLUME_NODES = (4077, 4102)
USER_AGENT = "PhilologyCourseResearch/0.1 (noncommercial text research)"
HEADING = re.compile(r"^([0-9]{1,3})([a\u0430]?)\.?\s+(.+)$")
WORDS = re.compile(r"[^\W\d_]+(?:[-\u2011][^\W\d_]+)*", re.UNICODE)
EDITION = "М.: Художественная литература, 1978 (атрибуция Facetia; скан не сверен)"
last_request = 0.0
robots = None


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def parse_heading(text):
    match = HEADING.fullmatch(text.strip())
    if not match or len(text) > 160:
        return None
    number, suffix, title = match.groups()
    return number + ("a" if suffix else ""), title.strip()


def source_page(node):
    return CACHE / f"facetia_{node}.html"


def load_body(node):
    path = source_page(node)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}; run with --download")
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    body = soup.select_one(".field-name-body .field-item")
    if body is None:
        raise ValueError(f"Source body not found: {path.name}")
    return soup, body


def download(node, enabled):
    global last_request
    dest = source_page(node)
    if dest.exists():
        return
    if not enabled:
        raise FileNotFoundError(f"Missing {dest.name}; run with --download")
    url = f"{SITE}/node/{node}"
    if not robots.can_fetch(USER_AGENT, url):
        raise PermissionError(f"robots.txt does not allow fetching {url}")
    pause = 10.2 - (time.monotonic() - last_request)
    if pause > 0:
        time.sleep(pause)
    last_request = time.monotonic()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {url}")
        data = response.read()
    # Check that a successful response is an actual article, not an error page.
    check = BeautifulSoup(data, "html.parser")
    if check.select_one(".field-name-body .field-item") is None:
        raise ValueError(f"Downloaded page has no article body: {url}")
    temporary = dest.with_suffix(".html.part")
    temporary.write_bytes(data)
    temporary.replace(dest)
    print(f"Downloaded {node}: {len(data):,} bytes", flush=True)


def load_robots(enabled):
    global robots, last_request
    path = CACHE / "facetia_robots.txt"
    if not path.exists():
        if not enabled:
            raise FileNotFoundError("Missing cached robots.txt")
        url = SITE + "/robots.txt"
        last_request = time.monotonic()
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": USER_AGENT}),
            timeout=30,
        ) as response:
            path.write_bytes(response.read())
    robots = RobotFileParser()
    robots.set_url(SITE + "/robots.txt")
    robots.parse(path.read_text(encoding="utf-8").splitlines())


def normalized_title(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def clean_paragraph(element):
    element = copy.deepcopy(element)
    references = element.select(".see-footnote, .footnote-label, .footnote-backref")
    count = len(references)
    for ref in references:
        ref.decompose()
    for ref in element.select('a[href^="#footnote"]'):
        ref.decompose()
    for br in element.find_all("br"):
        br.replace_with("\n")
    text = element.get_text("", strip=False).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line), count


def read_volume(node, catalogue):
    _, body = load_body(node)
    results = []
    active = None
    for element in body.children:
        if not isinstance(element, Tag):
            continue
        if element.name == "ul" and "footnotes" in element.get("class", []):
            continue
        plain = element.get_text(" ", strip=True)
        candidate = parse_heading(plain) if element.name in ("p", "div") else None
        if candidate:
            number, title = candidate
            if number not in catalogue:
                raise ValueError(f"Unexpected heading {plain!r} in node {node}")
            if normalized_title(title) != normalized_title(catalogue[number]):
                raise ValueError(f"Title differs from catalogue: {number} {title}")
            if active is not None:
                results.append(active)
            active = {"khm": number, "title": title, "node": node,
                      "paragraphs": [], "footnotes_removed": 0}
            continue
        if active is None:
            if plain:
                raise ValueError(f"Unexpected text before first heading in {node}")
            continue
        if element.name not in ("p", "div", "blockquote"):
            raise ValueError(f"Unexpected tag {element.name!r} in node {node}")
        text, removed = clean_paragraph(element)
        if text:
            active["paragraphs"].append(text)
        active["footnotes_removed"] += removed
    if active is not None:
        results.append(active)
    return results


def read_individual(node, number, title):
    _, body = load_body(node)
    record = {"khm": number, "title": title, "node": node,
              "paragraphs": [], "footnotes_removed": 0}
    for element in body.children:
        if not isinstance(element, Tag):
            continue
        if element.name == "ul" and "footnotes" in element.get("class", []):
            continue
        plain = element.get_text(" ", strip=True)
        if not plain:
            continue
        heading = parse_heading(plain)
        if heading == (number, title) or normalized_title(plain) == normalized_title(title):
            continue
        if element.name not in ("p", "div", "blockquote"):
            raise ValueError(f"Unexpected tag {element.name!r} in node {node}")
        text, removed = clean_paragraph(element)
        if text:
            record["paragraphs"].append(text)
        record["footnotes_removed"] += removed
    return record


def write_csv(path, rows, fields):
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def update_paired_manifest(records):
    manifest = BASE / "source_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    if len({(row["khm"], row["version"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate version/story rows in source_manifest.csv")
    groups = {version: {row["khm"] for row in rows if row["version"] == version}
              for version in ("polevoy", "vvedensky")}
    paired = groups["polevoy"] & groups["vvedensky"]
    references = {row["khm"]: row["reference_title"] for row in rows
                  if row["version"] == "polevoy"}
    existing_petnikov = {row["khm"]: row for row in rows if row["version"] == "petnikov"}
    added = 0
    for number in sorted(paired, key=int):
        if number not in records:
            raise ValueError(f"Petnikov is missing paired story {number}")
        rec = records[number]
        if number in existing_petnikov:
            if existing_petnikov[number]["sha256"] != rec["sha256"]:
                raise ValueError(f"Existing manifest text differs for KHM {number}")
            continue
        rows.append({
            "khm": number,
            "reference_title": references[number],
            "source_access": "public_web_text",
            "edition_verified_against_scan": "no",
            "version": "petnikov",
            "title": rec["title"],
            "source_url": rec["source_url"],
            "source_edition": EDITION,
            "audience_status": "translation_label; adult_addressing_not_assumed",
            "local_text": rec["local_text"],
            "text_status": "draft_extracted; proofreading_pending",
            "sha256": rec["sha256"],
            "processing_note": "Title and web footnote references excluded; "
                               "source paragraphs/verse line breaks retained. "
                               f"Facetia source heading: {rec['source_number']}. {rec['notes']}",
        })
        added += 1
    if added:
        write_csv(manifest, rows, fields)
    print(f"Paired manifest: {len(paired)} stories, {len(rows)} records; added {added}")
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download missing pages")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    load_robots(args.download)
    download(INDEX_NODE, args.download)
    soup, body = load_body(INDEX_NODE)
    catalogue = {}
    for element in body.find_all("div", recursive=False):
        parsed = parse_heading(element.get_text(" ", strip=True))
        if parsed:
            number, title = parsed
            if number in catalogue:
                raise ValueError(f"Duplicate catalogue number {number}")
            catalogue[number] = title
    if len(catalogue) < 190:
        raise ValueError("Catalogue is unexpectedly short")
    individual = []
    for anchor in soup.select(".book-navigation a"):
        parsed = parse_heading(anchor.get_text(" ", strip=True))
        href = urljoin(SITE, anchor.get("href", ""))
        match = re.fullmatch(r"https://facetia\.ru/node/(\d+)", href)
        if parsed and match:
            number, title = parsed
            if number in catalogue and int(match.group(1)) not in {x[0] for x in individual}:
                individual.append((int(match.group(1)), number, title))
    for node in VOLUME_NODES:
        download(node, args.download)
    # Fetch the two tales needed for the pilot first, then the remaining early tales.
    individual.sort(key=lambda item: (item[1] not in {"7", "18"}, int(re.match(r"\d+", item[1])[0])))
    for node, _, _ in individual:
        download(node, args.download)
    raw_records = []
    for node in VOLUME_NODES:
        raw_records.extend(read_volume(node, catalogue))
    for node, number, title in individual:
        raw_records.append(read_individual(node, number, title))
    count = Counter(record["khm"] for record in raw_records)
    if any(n != 1 for n in count.values()):
        raise ValueError(f"Duplicate extracted story numbers: {count}")
    if set(count) != set(catalogue):
        raise ValueError(f"Catalogue mismatch; missing={set(catalogue)-set(count)}, "
                         f"extra={set(count)-set(catalogue)}")
    records = {}
    text_dir = OUTPUT / "texts"
    text_dir.mkdir(parents=True, exist_ok=True)
    for rec in raw_records:
        number = rec["khm"]
        text = "\n\n".join(rec["paragraphs"]).strip() + "\n"
        n_words = len(WORDS.findall(text))
        if n_words < 30:
            raise ValueError(f"Story {number} is unexpectedly short: {n_words} words")
        if "<html" in text.lower() or "\ufffd" in text:
            raise ValueError(f"Unexpected HTML or decoding error in story {number}")
        if re.search(r"footnoteref|Crawl-delay|Перевод с немецкого Г\. Петникова", text):
            raise ValueError(f"Source metadata in story {number}")
        numeric = re.match(r"\d+", number)[0]
        suffix = "a" if number.endswith("a") else ""
        filename = f"khm{int(numeric):03}{suffix}_petnikov.txt"
        path = text_dir / filename
        data = text.encode("utf-8")
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite modified text {path.name}")
        if not path.exists():
            path.write_bytes(data)
        notes = []
        if suffix:
            notes.append("Historical supplementary number retained; canonical mapping not verified.")
        if re.search(r"\b[\w]+\.\w{2,}\b", text):
            notes.append("Possible missing space after punctuation; manual review required.")
        records[number] = {
            "khm": number,
            "source_number": numeric + ("а" if suffix else ""),
            "title": rec["title"],
            "version": "petnikov",
            "source_url": f"{SITE}/node/{rec['node']}",
            "edition": EDITION,
            "source_label": "Перевод с немецкого Г. Петникова",
            "edition_verified_against_scan": "no",
            "n_words": n_words,
            "n_chars": len(text),
            "n_paragraphs": len(rec["paragraphs"]),
            "footnote_references_removed": rec["footnotes_removed"],
            "sha256": sha256(data),
            "local_text": path.relative_to(BASE).as_posix(),
            "source_snapshot": source_page(rec["node"]).relative_to(BASE).as_posix(),
            "source_sha256": sha256(source_page(rec["node"]).read_bytes()),
            "notes": " ".join(notes),
        }
    def sort_key(number):
        return int(re.match(r"\d+", number)[0]), number.endswith("a")
    ordered = [records[number] for number in sorted(records, key=sort_key)]
    write_csv(OUTPUT / "index.csv", ordered, list(ordered[0]))
    paired = update_paired_manifest(records)
    matched_rows = [rec for rec in ordered if rec["khm"] in paired]
    write_csv(OUTPUT / "matched_sample.csv", matched_rows, list(ordered[0]))
    lines = [
        "ПЕТНИКОВ: ИСТОЧНИКИ И СОСТОЯНИЕ МАТЕРИАЛА",
        "",
        "Издание по атрибуции Facetia: Братья Гримм. Сказки. Перевод с немецкого",
        "Г. Петникова. М.: Художественная литература, 1978. Со сканом не сверено.",
        f"Извлечено {len(records)} текстов: весь перечень оглавления Facetia.",
        "Это не утверждение о наличии всех канонических сказок Гримм в издании.",
        "Второстепенные номера с буквой a сохранены без переатрибуции.",
        f"Существующая сравнительная выборка дополнена {len(paired)} версиями Петникова.",
        "",
        "ФАЙЛЫ",
        "index.csv — все извлечённые тексты, источники, объёмы и контрольные суммы.",
        "matched_sample.csv — версии для уже имеющихся пар Полевой/Введенский.",
        "texts/ — тексты без заголовков и веб-сносок; абзацы и стихотворные строки сохранены.",
        "../source_manifest.csv — общий реестр сравнительной выборки.",
        "../source_audit/ — исходные страницы для проверки и повторного извлечения.",
        "",
        "ВОСПРОИЗВЕДЕНИЕ",
        "python collect_petnikov.py — извлечение из сохранённых HTML, без сети.",
        "python collect_petnikov.py --download — скачивание отсутствующих страниц",
        "с паузой не менее 10 секунд, затем извлечение. Нужен beautifulsoup4.",
        "",
        "ОЧИСТКА И ОГРАНИЧЕНИЯ",
        "Исключены заголовки сказок, списки сносок и цифровые ссылки на них.",
        "Неразрывные пробелы заменены обычными; орфография и пунктуация не исправлялись.",
        "Автоматическая проверка подтверждает состав и границы по оглавлению сайта,",
        "но не заменяет сверку с печатным изданием и вычитку текста.",
        "Для классификации удалять метаданные и названия; группировать все версии",
        "одной сказки вместе при делении на обучение и проверку.",
        "Наличие открытой веб-страницы не определяет условия дальнейшей публикации текста.",
        "",
        "ПРОВЕРКА НУМЕРАЦИИ",
        "В вводной заметке Facetia упомянут номер 104а, тогда как в оглавлении",
        "«Верные звери» обозначены 194а. Эта неоднозначность сохранена в метаданных;",
        "в десять текущих сравнительных сказок она не входит.",
        "",
        "Основной источник: https://facetia.ru/node/4063",
        "Блоки текстов: https://facetia.ru/node/4077 и https://facetia.ru/node/4102",
        "",
        "БИБЛИОГРАФИЧЕСКОЕ ПОДТВЕРЖДЕНИЕ",
        "Каталог библиотеки УрГАХУ подтверждает издание: Гримм Я., Гримм В.",
        "Сказки / пер. с нем. Г. Петникова; ил. Н. Цейтлина. М.: Художественная",
        "литература, 1978. 509 с. Это подтверждает описание издания, но не тождество",
        "каждой веб-транскрипции печатному тексту.",
        "https://irbis.usaaa.ru/Isapi/irbis64r_15/cgiirbis_64.exe?C21COM=F&I21DBN=BOOK_PRINT&LNG=en&P21DBN=BOOK&S21FMT=infow_wh_print&Z21MFN=18524",
    ]
    (OUTPUT / "SOURCE_NOTES.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print(f"Extracted {len(records)} texts; {sum(r['n_words'] for r in ordered):,} words")
    print(f"Matched sample: {sum(r['n_words'] for r in matched_rows):,} words")
    print("Index:", OUTPUT / "index.csv")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
