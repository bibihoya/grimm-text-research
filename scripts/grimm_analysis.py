"""Сложная разметка речи и монотонное сопоставление предложений.

load_corpus обеспечивает совместимость с лексическим ноутбуком; расчёты находятся в ноутбуках.
"""
from collections import defaultdict
from pathlib import Path
import json
import math
import re
import numpy as np
import pandas as pd
from pymorphy3 import MorphAnalyzer
from razdel import tokenize


VERSIONS = ["polevoy", "petnikov", "vvedensky"]
LABELS = {"polevoy": "Полевой", "petnikov": "Петников", "vvedensky": "Введенский"}

WORD = re.compile(r"[^\W\d_]+(?:[-\u2011][^\W\d_]+)*", re.UNICODE)

REPORTING = set("сказать говорить ответить отвечать спросить спрашивать воскликнуть "
                "восклицать крикнуть кричать прошептать шептать подумать думать "
                "прошептывать промолвить молвить заметить добавлять добавить "
                "проговорить проговаривать произнести поинтересоваться возразить "
                "возражать продолжать продолжить приказать приказывать звать "
                "позвать отозваться повторить повторять объяснить объяснять "
                "закричать заговорить вскричать вскрикнуть засмеяться рассмеяться "
                "удивиться заявить предложить ".split())

MORPH = MorphAnalyzer()


ANNOTATIONS = json.loads((Path(__file__).resolve().parents[1] /
    "research/grimm_materials/annotations.json").read_text(encoding="utf-8"))


DISCOURSE_TYPES = ["повествование", "речь", "мысль", "надпись"]

STRUCTURAL_DASH = r"(?<!\w)[—–-]"

ALIGN_STEPS = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2)]

ALIGN_CONFIG = dict(min_cosine=.16, gap=.50, merge=.09, length=.04)

def load_corpus(root):
    """Загрузка корпуса."""
    base = Path(root) / "research/grimm_materials"
    corpus = pd.read_csv(base / "source_manifest.csv", dtype=str, keep_default_na=False)
    corpus["text_id"] = "khm" + corpus.khm.str.zfill(3) + "_" + corpus.version
    headers = ["Перевод с немецкого А. Введенского под редакцией С. Маршака",
               "Другие названия: «Выгодный оборот»"]
    texts, removed = [], []
    for row in corpus.itertuples():
        text = (base / row.local_text).read_text(encoding="utf-8-sig").replace("\u00a0", " ")
        for header in headers:
            removed.extend([row.text_id] * text.count(header))
            text = text.replace(header, " " * len(header))
        texts.append(text)
    corpus["text"] = texts
    return corpus, pd.DataFrame({"text_id": removed}), 0


def quote_spans(text):
    """Находим парные кавычки, незакрытые не растягиваем до конца текста."""
    stack, spans, straight_start = [], [], None
    pairs = {"«": {"»"}, "“": {"”"}, "„": {"“", "”"}}
    for i, char in enumerate(text):
        if char == '"':
            if straight_start is None:
                straight_start = i
            else:
                spans.append((straight_start, i + 1))
                straight_start = None
        elif char == "\n" and straight_start is not None:
            straight_start = None
        elif stack and char in stack[-1][1]:
            start, _ = stack.pop()
            spans.append((start, i + 1))
        elif char in pairs:
            stack.append((i, pairs[char]))
    return spans


def is_reporter(fragment):
    """Распознаём слова повествователя по глаголу речи и его форме."""
    words = [x.text for x in tokenize(fragment) if WORD.fullmatch(x.text)][:5]
    if not words or words[0].lower() in {"я", "ты", "мы", "вы", "что", "как", "если", "чтобы", "когда",
                                       "чего", "почему", "где", "кто", "зачем", "разве", "неужели"}:
        return False
    for word in words:
        parse = MORPH.parse(word.lower())[0]
        if (parse.normal_form in REPORTING and str(parse.tag.POS) == "VERB"
                and "impr" not in parse.tag and str(parse.tag.person) not in {"1per", "2per"}):
            return True
    return False


def mark_speech(text):
    """Выделяем речь по кавычкам и тире, исключаем слова повествователя."""
    quoted = quote_spans(text)
    spans = list(quoted)
    offset, previous = 0, ""
    for line in text.splitlines(keepends=True):
        continuation = (bool(re.search(r'[»”"]\s*[.!?]?\s*$', previous))
                        and bool(re.match(r"^\s*[—–-]\s+[а-яё]", line)))
        if re.match(r"^\s*[—–-]\s*\S", line) and not continuation:
            spans.append((offset, offset + len(line.rstrip("\n"))))
        for intro in re.finditer(r":\s*[—–-]\s+", line):
            prefix = re.split(r"[.!?:]", line[:intro.start()])[-1]
            prefix_words = [t.text for t in tokenize(prefix) if WORD.fullmatch(t.text)]
            if is_reporter(" ".join(prefix_words[-5:])):
                dash = re.search(r"[—–-]", intro.group())
                spans.append((offset + intro.start() + dash.start(), offset + len(line.rstrip("\n"))))
        if line.strip():
            previous = line.strip()
        offset += len(line)
    merged = []
    for start, stop in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    labels = ["повествование"] * len(text)
    inserts = []
    for start, stop in merged:
        labels[start:stop] = ["речь"] * (stop - start)
        fragment = text[start:stop]
        dashes = [m.start() for m in re.finditer(STRUCTURAL_DASH, fragment)]
        for j, left in enumerate(dashes):
            if not fragment[:left].strip():
                continue
            right = dashes[j + 1] if j + 1 < len(dashes) else len(fragment)
            tail = fragment[left + 1:right]
            tail_words = [t.text for t in tokenize(tail) if WORD.fullmatch(t.text)]
            narrative_tail = False
            if tail_words and fragment[:left].rstrip().endswith((".", "!", "?")):
                first = MORPH.parse(tail_words[0].lower())[0]
                narrative_tail = (str(first.tag.POS) == "VERB" and "past" in first.tag
                                  and any(w.lower() in {"он", "она", "они", "оно"} for w in tail_words[1:3]))
            if is_reporter(tail) or narrative_tail:
                end = right
                resumed = re.search(r"[.!?]\s+(?=(?:Разве|Неужели|Почему|Зачем|Кто|Где)\b)", tail)
                if resumed:
                    end = left + 1 + resumed.end()
                labels[start + left:start + end] = ["повествование"] * (end - left)
                inserts.append((start + left, start + end))
    for q_start, q_stop in quoted:
        if any(a <= q_start and q_stop <= b for a, b in inserts):
            labels[q_start:q_stop] = ["речь"] * (q_stop - q_start)
    return labels, inserts


def discourse_labels(text, text_id=None):
    """Разделяем повествование, речь, мысли и надписи с учётом контекста."""
    labels, inserts = mark_speech(text)
    narrator_positions = []
    for start, stop in inserts:
        for position in range(start, stop):
            if labels[position] == "повествование":
                narrator_positions.append(position)
    thinking = {"думать", "подумать", "решить", "размышлять"}
    writing = {"вышить", "написать", "начертать", "прочитать", "прочесть"}
    quotes = quote_spans(text)
    for start, stop in sorted(quotes, key=lambda span: (span[0], -span[1])):
        prefix = text[max(0, start - 130):start]
        clause = re.split(r"[.!?\n]", prefix)[-1]
        words = [MORPH.parse(t.text.lower())[0].normal_form for t in tokenize(clause) if WORD.fullmatch(t.text)][-7:]
        inside = text[start:min(stop, start + 100)]
        introducers = [word for word in words if word in REPORTING or word in thinking or word in writing]
        closest = introducers[-1] if introducers else None
        kind = None
        if closest in writing or (closest is None and "букв" in clause and "пояс" in clause):
            kind = "надпись"
        elif closest in thinking or re.search(r"[—–-]\s*(?:думает|подумал|думал)\b", inside, re.I):
            kind = "мысль"
        if kind:
            for position in range(start, stop):
                if labels[position] != "повествование":
                    labels[position] = kind
    pattern = r"\b(?:думал[аи]?|подумал[аи]?|думает)\b\s*:\s*"
    for match in re.finditer(pattern, text, re.I):
        if labels[match.start()] != "повествование":
            continue
        start = match.end()
        if start < len(text) and text[start] in '«„“"':
            continue
        ending = re.search(r"[.!?]|\n\s*\n", text[start:])
        stop = start + ending.end() if ending else len(text)
        labels[start:stop] = ["мысль"] * (stop - start)
    for position in narrator_positions:
        labels[position] = "повествование"
    for correction in ANNOTATIONS["discourse_corrections"]:
        if correction["text_id"] != text_id:
            continue
        snippet = correction["text"]
        start = -1
        for _ in range(correction.get("occurrence", 1)):
            start = text.index(snippet, start + 1)
        stop = start + len(snippet)
        labels[start:stop] = [correction["kind"]] * (stop - start)
    return labels


def align_pair(a_vectors, b_vectors, a_words, b_words):
    """Сопоставляем блоки из 1–3 предложений, сохраняя порядок и пропуски.

    Динамическое программирование выбирает путь с минимальной стоимостью.
    Параметры ALIGN_CONFIG заданы вручную и сохраняются в Excel.
    """
    from scipy.sparse import vstack
    from sklearn.preprocessing import normalize

    n, m = len(a_words), len(b_words)
    av, bv, al, bl = {}, {}, {}, {}
    for k in [1, 2, 3]:
        if n >= k:
            blocks = []
            for i in range(n - k + 1):
                block = a_vectors[i:i + 1]
                for j in range(1, k):
                    block = block + a_vectors[i + j:i + j + 1]
                blocks.append(block)
            av[k] = normalize(vstack(blocks, format="csr"))
            al[k] = np.convolve(a_words, np.ones(k, dtype=int), mode="valid")
        if m >= k:
            blocks = []
            for i in range(m - k + 1):
                block = b_vectors[i:i + 1]
                for j in range(1, k):
                    block = block + b_vectors[i + j:i + j + 1]
                blocks.append(block)
            bv[k] = normalize(vstack(blocks, format="csr"))
            bl[k] = np.convolve(b_words, np.ones(k, dtype=int), mode="valid")
    similarities = {(k, l): (av[k] @ bv[l].T).toarray() for k, l in ALIGN_STEPS if k in av and l in bv}
    ratio = (sum(a_words) + 1) / (sum(b_words) + 1)
    config = ALIGN_CONFIG
    cost = np.full((n + 1, m + 1), np.inf)
    back = {}
    cost[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i:
                cost[i, j], back[i, j] = cost[i - 1, j] + config['gap'], (1, 0, 0.)
            if j and cost[i, j - 1] + config['gap'] < cost[i, j]:
                cost[i, j], back[i, j] = cost[i, j - 1] + config['gap'], (0, 1, 0.)
            for k, l in ALIGN_STEPS:
                if i < k or j < l:
                    continue
                similarity = similarities[k, l][i - k, j - l]
                if similarity < config['min_cosine']:
                    continue
                length_cost = config['length'] * abs(math.log((al[k][i - k] + 1) / (bl[l][j - l] + 1) / ratio))
                candidate = (cost[i - k, j - l] + (1 - similarity) * (k + l) / 2
                             + config['merge'] * (k + l - 2) + length_cost)
                if candidate < cost[i, j]:
                    cost[i, j], back[i, j] = candidate, (k, l, float(similarity))
    result, i, j = [], n, m
    while i or j:
        k, l, score = back[i, j]
        result.append(dict(a=list(range(i - k, i)), b=list(range(j - l, j)),
                           a_boundary=i - k, similarity=score))
        i, j = i - k, j - l
    result.reverse()
    return result


def align_corpus(corpus, documents):
    """Объединяем два парных сопоставления через общий текст Петникова."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    rows = []
    for khm, group in corpus.groupby("khm", sort=False):
        texts = {r.version: r for r in group.itertuples()}
        sents = {v: documents[texts[v].text_id] for v in VERSIONS}
        seqs = {}
        for v in VERSIONS:
            contents, lengths = [], []
            for sentence in sents[v]:
                words = [token for token in sentence["tokens"] if token["word"]]
                chosen = [token["lemma"] for token in words
                          if token["pos"] in {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
                          or token["text"].lower() in {"не", "нет"}]
                contents.append(" ".join(chosen))
                lengths.append(len(words))
            seqs[v] = contents, np.array(lengths)
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[\w-]+\b", lowercase=False, norm=None)
        all_contents = [c for v in VERSIONS for c in seqs[v][0]]
        vectorizer.fit(all_contents)
        vectors = {v: vectorizer.transform(seqs[v][0]) for v in VERSIONS}
        nodes = [(v, i) for v in VERSIONS for i in range(len(sents[v]))]
        parent = {node: node for node in nodes}
        positions = {}

        def find(node):
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        def union(a, b):
            parent[find(b)] = find(a)

        links = []
        anchor_covered = {v: set() for v in ["polevoy", "vvedensky"]}
        for target in ["polevoy", "vvedensky"]:
            alignment = align_pair(vectors["petnikov"], vectors[target], seqs["petnikov"][1], seqs[target][1])
            for link in alignment:
                an = [("petnikov", i) for i in link["a"]]
                bn = [(target, i) for i in link["b"]]
                if an and bn:
                    anchor_covered[target].update(link["a"])
                    linked = an + bn
                    for node in linked[1:]:
                        union(linked[0], node)
                    links.append((linked[0], target, link["similarity"]))
                for node in bn:
                    positions[node] = link["a_boundary"] - .25 if not an else min(link["a"])
        bridged_nodes = set()
        while True:
            current = defaultdict(list)
            for node in nodes:
                current[find(node)].append(node)
            changed = False
            for component in current.values():
                for v in VERSIONS:
                    indices = [i for version, i in component if version == v]
                    if not indices:
                        continue
                    for i in range(min(indices), max(indices) + 1):
                        node = (v, i)
                        if find(node) != find(component[0]):
                            bridged_nodes.add(node)
                            union(component[0], node)
                            changed = True
            if not changed:
                break
        groups = defaultdict(list)
        for node in nodes:
            groups[find(node)].append(node)

        def position(component):
            anchor = [i for v, i in component if v == "petnikov"]
            return min(anchor) if anchor else min(positions[node] for node in component)

        ordered = sorted(groups.values(), key=lambda c: (position(c), c))
        for number, component in enumerate(ordered, 1):
            result = dict(khm=khm, fragment=number, reference_title=group.iloc[0].reference_title)
            root = find(component[0])
            scores = {v: [score for node, target, score in links if target == v and find(node) == root]
                      for v in ["polevoy", "vvedensky"]}
            for v in VERSIONS:
                indices = sorted(i for version, i in component if version == v)
                result[v + "_sentences"] = ",".join(str(i + 1) for i in indices)
                if indices:
                    text = texts[v].text[sents[v][indices[0]]["start"]:sents[v][indices[-1]]["stop"]]
                    words = [t for i in indices for t in sents[v][i]["tokens"] if t["word"]]
                    result[v] = text
                    result[v + "_words"] = len(words)
                    result[v + "_speech_percent"] = 100 * sum(t["voice"] == "речь" for t in words) / len(words) if words else np.nan
                    for kind, prefix in [("мысль", "thought"), ("надпись", "inscription")]:
                        result[v + "_" + prefix + "_percent"] = 100 * sum(t["voice"] == kind for t in words) / len(words) if words else np.nan
                else:
                    result[v], result[v + "_words"], result[v + "_speech_percent"] = "", 0, np.nan
            minimums = [min(values) for values in scores.values() if values]
            result["min_cosine"] = min(minimums) if minimums else np.nan
            all_present = all(result[v + "_words"] for v in VERSIONS)
            anchors = {i for version, i in component if version == "petnikov"}
            for v in ["polevoy", "vvedensky"]:
                result[v + "_anchor_covered"] = len(anchors & anchor_covered[v])
            result["partial_anchor_coverage"] = any(anchors - anchor_covered[v] for v in anchor_covered)
            result["bridged_gap"] = any(node in bridged_nodes for node in component)
            result["status"] = ("проверить: нет одной из версий" if not all_present else
                                "проверить: неполное покрытие опоры" if result["partial_anchor_coverage"] else
                                "проверить: объединение через пропуск" if result["bridged_gap"] else
                                "проверить: слабое сходство" if result["min_cosine"] < .35 else
                                "кандидат на соответствие")
            result["speech_delta_pp"] = (result["vvedensky_speech_percent"] -
                                          (result["polevoy_speech_percent"] + result["petnikov_speech_percent"]) / 2)
            rows.append(result)
    return pd.DataFrame(rows)
