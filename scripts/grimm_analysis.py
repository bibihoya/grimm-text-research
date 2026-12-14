"""Reproducible measurements for the matched Grimm sample; no source files edited."""

from collections import Counter, defaultdict
from functools import lru_cache
from importlib.metadata import version as package_version
from pathlib import Path
import gzip
import hashlib
import json
import math
import re

import numpy as np
import pandas as pd
from pymorphy3 import MorphAnalyzer
from razdel import tokenize

VERSIONS = ["polevoy", "petnikov", "vvedensky"]
LABELS = {"polevoy": "Полевой", "petnikov": "Петников", "vvedensky": "Введенский"}
VOICES = ["повествование", "речь"]
WORD = re.compile(r"[^\W\d_]+(?:[-\u2011][^\W\d_]+)*", re.UNICODE)
PARATEXT = {
    "Перевод с немецкого А. Введенского под редакцией С. Маршака": "подпись переводчика",
    "Другие названия: «Выгодный оборот»": "альтернативное название",
}
REPORTING = set("сказать говорить ответить отвечать спросить спрашивать воскликнуть "
                "восклицать крикнуть кричать прошептать шептать подумать думать "
                "прошептывать промолвить молвить заметить добавлять добавить "
                "проговорить проговаривать произнести поинтересоваться возразить "
                "возражать продолжать продолжить приказать приказывать звать "
                "позвать отозваться повторить повторять объяснить объяснять "
                "закричать заговорить вскричать вскрикнуть засмеяться рассмеяться "
                "удивиться заявить предложить ".split())
MORPH = MorphAnalyzer()
SPEECH_BOUNDARY_FIXES = {
    "khm020_vvedensky": [
        "Тут портной соскочил с ветки и ухватился за дерево обеими руками, как будто он всё время шёл позади великана."
    ]
}


ANNOTATIONS = json.loads((Path(__file__).resolve().parents[1] /
    "research/grimm_materials/annotations.json").read_text(encoding="utf-8"))
RESTORED_NARRATION_STARTS = ANNOTATIONS["layout_narration_starts"]
DISCOURSE_TYPES = ["повествование", "речь", "мысль", "надпись"]

STRUCTURAL_DASH = r"(?<!\w)[—–-]"


def khm_sort_key(value):
    found = re.fullmatch(r"(\d+)([a-zа-я]*)", str(value).strip().lower())
    if not found:
        raise ValueError(f"Неизвестный номер KHM: {value}")
    return int(found[1]), found[2]


@lru_cache(maxsize=40000)
def lemma(word):
    return MORPH.parse(word.lower())[0].normal_form


def exclude_leading_paratext(text, text_id, version):
    pieces, excluded, leading, offset = [], [], True, 0
    for line_number, line in enumerate(text.splitlines(keepends=True), 1):
        content = line.rstrip("\n")
        reason = PARATEXT.get(content.strip())
        if leading and reason:
            pieces.append(" " * len(content) + ("\n" if line.endswith("\n") else ""))
            excluded.append(dict(text_id=text_id, version=version, line=line_number,
                                 start=offset, stop=offset + len(content), reason=reason,
                                 excluded_text=content))
        else:
            pieces.append(line)
            if content.strip():
                leading = False
        offset += len(line)
    result = "".join(pieces)
    assert len(result) == len(text)
    return result, excluded


def load_corpus(root):
    base = root / "research/grimm_materials"
    manifest = pd.read_csv(base / "source_manifest.csv", encoding="utf-8-sig",
                           dtype=str, keep_default_na=False)
    required = {"khm", "version", "title", "local_text", "source_url", "sha256"}
    if required - set(manifest):
        raise ValueError(f"Отсутствуют поля: {required - set(manifest)}")
    manifest = manifest[manifest.version.isin(VERSIONS)].copy()
    if manifest.duplicated(["khm", "version"]).any():
        raise ValueError("Повторяется khm/version")
    counts = pd.crosstab(manifest.khm, manifest.version).reindex(columns=VERSIONS, fill_value=0)
    complete = counts.index[counts.eq(1).all(axis=1)]
    if not len(complete):
        raise ValueError("Нет полных троек текстов")
    corpus = manifest[manifest.khm.isin(complete)].copy()
    corpus["sort"] = corpus.khm.map(khm_sort_key)
    corpus["vsort"] = corpus.version.map({v: i for i, v in enumerate(VERSIONS)})
    corpus = corpus.sort_values(["sort", "vsort"]).drop(columns=["sort", "vsort"]).reset_index(drop=True)
    cleaning = []
    for i, row in corpus.iterrows():
        path = (base / row.local_text).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError("Путь выходит за пределы корпуса")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row.sha256:
            raise ValueError(f"Изменилась контрольная сумма: {path.name}")
        text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
        if not text.strip() or "\ufffd" in text:
            raise ValueError(f"Пустой или повреждённый текст: {path.name}")
        text_id = f"khm{row.khm.zfill(3)}_{row.version}"
        cleaned, log = exclude_leading_paratext(text, text_id, row.version)
        cleaned, restored = restore_analysis_layout(cleaned, text_id)
        corpus.loc[i, "text_id"] = text_id
        corpus.loc[i, "text"] = cleaned
        corpus.loc[i, "restored_line_breaks"] = restored
        cleaning.extend(log)
    return corpus, pd.DataFrame(cleaning), len(counts) - len(complete)


def annotate(corpus, root):
    """One gzip cache, invalidated on model version or cleaned source changes."""
    from natasha import Doc, Segmenter, NewsEmbedding, NewsMorphTagger, NewsSyntaxParser

    versions = {p: package_version(p) for p in ["natasha", "slovnet", "navec", "razdel", "pymorphy3"]}
    signature = hashlib.sha256(json.dumps(
        {"schema": 2, "versions": versions, "texts": corpus[["text_id", "text"]].values.tolist()},
        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    cache = root / ".cache/grimm_parser.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as handle:
            saved = json.load(handle)
        if saved["signature"] == signature:
            return saved["documents"], versions, True
    segmenter, embedding = Segmenter(), NewsEmbedding()
    tagger, parser = NewsMorphTagger(embedding), NewsSyntaxParser(embedding)
    documents = {}
    for row in corpus.itertuples():
        doc = Doc(row.text)
        doc.segment(segmenter)
        doc.tag_morph(tagger)
        doc.parse_syntax(parser)
        sentences = []
        for si, sent in enumerate(doc.sents):
            tokens = [dict(id=t.id, head=t.head_id, rel=t.rel, start=t.start, stop=t.stop,
                           text=t.text, pos=t.pos, feats=t.feats,
                           word=bool(WORD.fullmatch(t.text)), lemma=lemma(t.text))
                      for t in sent.tokens]
            sentences.append(dict(index=si, start=sent.start, stop=sent.stop, tokens=tokens))
        documents[row.text_id] = sentences
    cache.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache, "wt", encoding="utf-8") as handle:
        json.dump(dict(signature=signature, documents=documents), handle, ensure_ascii=False)
    return documents, versions, False


def quote_spans(text):
    """Balanced typographic quotation; unmatched quotes are counted, not extended to EOF."""
    stack, spans, unmatched, straight_start = [], [], 0, None
    pairs = {"«": {"»"}, "“": {"”"}, "„": {"“", "”"}}
    for i, char in enumerate(text):
        if char == '"':
            if straight_start is None:
                straight_start = i
            else:
                spans.append((straight_start, i + 1))
                straight_start = None
        elif char == "\n" and straight_start is not None:
            unmatched += 1
            straight_start = None
        elif stack and char in stack[-1][1]:
            start, _ = stack.pop()
            spans.append((start, i + 1))
        elif char in pairs:
            stack.append((i, pairs[char]))
        elif char in "»”":
            unmatched += 1
    return spans, unmatched + len(stack) + int(straight_start is not None)


def is_reporter(fragment):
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


def restore_analysis_layout(text, text_id):
    """Restore analytical turns in two collapsed texts, at unchanged offsets.

    Narrator starts were checked in context. Dialogue starts are separated from
    author inserts using the existing reporting-verb rule. This remains an
    annotation decision; the notebook also reports results without these tales.
    """
    anchors = RESTORED_NARRATION_STARTS.get(text_id)
    if not anchors:
        return text, 0
    result = list(text.replace("\n", " "))

    def boundary(position, required=True):
        if position == 0:
            return
        if not result[position - 1].isspace():
            if required:
                raise ValueError(f"Нет пробела перед границей разметки: {text_id}/{position}")
            return
        result[position - 1] = "\n"

    for anchor in anchors:
        pattern = "".join("[еёЕЁ]" if c.lower() in "её" else re.escape(c) for c in anchor)
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        if not matches:
            raise ValueError(f"Не найден контекст границы: {text_id}: {anchor}")
        for match in matches:
            boundary(match.start())
    narrated = "".join(result)
    quoted, _ = quote_spans(narrated)
    quoted_mask = np.zeros(len(text), dtype=bool)
    for left, right in quoted:
        quoted_mask[left:right] = True
    offset = 0
    for line in narrated.splitlines(keepends=True):
        dashes = [m.start() for m in re.finditer(STRUCTURAL_DASH, line)]
        previous_reporter = False
        for j, left in enumerate(dashes):
            if quoted_mask[offset + left]:
                previous_reporter = False
                continue
            right = dashes[j + 1] if j + 1 < len(dashes) else len(line)
            tail = line[left + 1:right].strip()
            initial_clause = re.split(r"[.!?]", tail, maxsplit=1)[0]
            reporter = is_reporter(initial_clause)
            prefix = line[:left].rstrip()
            starts_upper = bool(re.match(r"[А-ЯЁ]", tail))
            after_boundary = not prefix or prefix.endswith((".", "!", "?", ":"))
            new_speaker = text_id == "khm071_vvedensky" and tail.startswith("Отдыхаю.")
            same_gans_turn = tail.startswith(("Где ты был?", "Ты сама мне что", "Ты мне что"))
            after_gans_insert = text_id == "khm032_vvedensky" and previous_reporter and not same_gans_turn
            if not reporter and (new_speaker or after_gans_insert or (not previous_reporter and (starts_upper or after_boundary))):
                boundary(offset + left, required=False)
            previous_reporter = reporter
        offset += len(line)
    restored = "".join(result)
    assert len(restored) == len(text)
    assert all(a == b or (a.isspace() and b.isspace()) for a, b in zip(text, restored))
    return restored, restored.count("\n")



def speech_mask(text, text_id=None):
    """Reproducible typographic heuristic, not a quotation/speaker attribution model."""
    quoted, unmatched = quote_spans(text)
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
    mask = np.zeros(len(text), dtype=bool)
    inserts = []
    for start, stop in merged:
        mask[start:stop] = True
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
                mask[start + left:start + end] = False
                inserts.append((start + left, start + end))
    for q_start, q_stop in quoted:
        if any(a <= q_start and q_stop <= b for a, b in inserts):
            mask[q_start:q_stop] = True
    for narrative in SPEECH_BOUNDARY_FIXES.get(text_id, []):
        if text.count(narrative) != 1:
            raise ValueError(f"Изменился контекст проверенной границы речи: {text_id}")
        start = text.index(narrative)
        mask[start:start + len(narrative)] = False
    return mask, merged, inserts, unmatched

def tokens_in(sentences):
    return [t for sentence in sentences for t in sentence["tokens"]]


def context(text, start, stop, width=100):
    left, right = max(0, start - width), min(len(text), stop + width)
    return ("…" if left else "") + re.sub(r"\s+", " ", text[left:right]).strip() + ("…" if right < len(text) else "")


def dependency_rejection(dependent, head):
    """Screen automatically found finite-verb subjects for agreement errors."""
    df, hf = dependent["feats"], head["feats"]
    if df.get("Case") != "Nom":
        return "подлежащее не в именительном падеже"
    if df.get("Number") and hf.get("Number") and df["Number"] != hf["Number"]:
        return "нет согласования в числе"
    person = {"я": "1", "мы": "1", "ты": "2", "вы": "2"}.get(dependent["text"].lower(), "3")
    if hf.get("Person") and hf["Person"] != person:
        possible = {str(p.tag.person).replace("per", "") for p in MORPH.parse(head["text"].lower())
                    if str(p.tag.POS) == "VERB"}
        if person not in possible:
            return "нет согласования в лице (словарь не подтверждает подходящую форму)"
    if (hf.get("Tense") == "Past" and hf.get("Number") == "Sing"
            and df.get("Gender") and hf.get("Gender") and df["Gender"] != hf["Gender"]):
        return "нет согласования в роде"
    return ""


def measure(corpus, documents):
    text_rows, pos_rows, punctuation, orders, warnings = [], [], [], [], []
    ngram_counts, ngram_examples, opportunities = {}, {}, {}
    for row in corpus.itertuples():
        sentences = documents[row.text_id]
        mask, spans, inserts, unmatched = speech_mask(row.text, row.text_id)
        labels = discourse_labels(row.text, row.text_id, getattr(row, "text_edits", []))
        toks = tokens_in(sentences)
        words = [t for t in toks if t["word"]]
        for t in toks:
            t["voice"] = labels[(t["start"] + t["stop"] - 1) // 2]
        counts = Counter(t["pos"] for t in words)
        speech_words = sum(t["voice"] == "речь" for t in words)
        exclusions = [item for item in ANNOTATIONS.get("nonfinite_exclusions", []) if item["text_id"] == row.text_id]
        excluded_starts = {project_span(row.text, item, getattr(row, "text_edits", []))[0] for item in exclusions}
        nonfinite = Counter(nonfinite_kind(t["text"].lower(), t["feats"].get("VerbForm", ""))
                            for t in words if t["start"] not in excluded_starts)
        text_rows.append(dict(text_id=row.text_id, khm=row.khm, version=row.version, title=row.title,
                              words=len(words), sentences=len(sentences),
                              mean_sentence_words=len(words) / len(sentences),
                              speech_words=speech_words, speech_percent=100 * speech_words / len(words),
                              participles_per1000=1000 * (nonfinite["participle_full"] + nonfinite["participle_short"]) / len(words),
                              converbs_per1000=1000 * nonfinite["converb"] / len(words)))
        for kind, prefix in [("мысль", "thought"), ("надпись", "inscription"), ("повествование", "narration")]:
            count = sum(t["voice"] == kind for t in words)
            text_rows[-1][prefix + "_words"] = count
            text_rows[-1][prefix + "_percent"] = 100 * count / len(words)
        assert sum(t["voice"] in DISCOURSE_TYPES for t in words) == len(words)
        for kind in ["participle_full", "participle_short", "converb"]:
            text_rows[-1][kind + "_count"] = nonfinite[kind]
            text_rows[-1][kind + "_per1000"] = 1000 * nonfinite[kind] / len(words)
        text_rows[-1]["restored_line_breaks"] = int(row.restored_line_breaks)
        text_rows[-1]["reporting_verbs_per1000"] = 1000 * sum(
            t["pos"] == "VERB" and t["feats"].get("VerbForm") == "Fin" and t["lemma"] in REPORTING
            for t in words) / len(words)
        for pos, count in counts.items():
            pos_rows.append(dict(text_id=row.text_id, khm=row.khm, version=row.version, pos=pos, count=count))
        warnings.append(dict(text_id=row.text_id, unmatched_quotes=unmatched, reporter_inserts=len(inserts),
                             reviewed_boundary_fixes=len(SPEECH_BOUNDARY_FIXES.get(row.text_id, [])),
                             restored_line_breaks=int(row.restored_line_breaks)))
        for voice in DISCOURSE_TYPES + ["весь текст"]:
            denominator = sum(voice == "весь текст" or t["voice"] == voice for t in words)
            events = Counter()
            pattern = r"\.{3,}|…|[,;:!?]|(?<!\w)[—–-](?!\w)"
            for match in re.finditer(pattern, row.text):
                event_voice = labels[match.start()]
                if voice != "весь текст" and event_voice != voice:
                    continue
                char = match.group()
                key = "многоточие" if char.startswith(".") or char == "…" else "тире" if char in "—–-" else char
                events[key] += 1
            for mark in [",", ";", ":", "?", "!", "многоточие", "тире"]:
                punctuation.append(dict(text_id=row.text_id, khm=row.khm, version=row.version,
                                        voice=voice, mark=mark, count=events[mark], words=denominator,
                                        per1000=events[mark] * 1000 / denominator if denominator else np.nan))
        for n in [2]:
            counter, examples, total = Counter(), {}, 0
            for sentence in sentences:
                st = sentence["tokens"]
                for i in range(len(st) - n + 1):
                    window = st[i:i + n]
                    if not all(t["word"] for t in window):
                        continue
                    pattern = " → ".join(t["pos"] for t in window)
                    counter[pattern] += 1
                    total += 1
                    examples.setdefault(pattern, (" ".join(t["text"] for t in window),
                                                  context(row.text, window[0]["start"], window[-1]["stop"], 65)))
            ngram_counts[row.text_id, n] = counter
            ngram_examples[row.text_id, n] = examples
            opportunities[row.text_id, n] = total
            assert sum(counter.values()) == total
        for sentence in sentences:
            by_id = {t["id"]: t for t in sentence["tokens"]}
            for dependent in sentence["tokens"]:
                head = by_id.get(dependent["head"])
                if not head or head["id"] == dependent["id"] or dependent["voice"] != head["voice"]:
                    continue
                kind = None
                if (dependent["rel"] == "nsubj" and dependent["pos"] in {"NOUN", "PROPN", "PRON"}
                        and head["pos"] == "VERB" and head["feats"].get("VerbForm") == "Fin"):
                    kind = "подлежащее — глагол"
                    after = dependent["start"] > head["start"]
                    subkind = "местоимение" if dependent["pos"] == "PRON" else "существительное"
                if kind:
                    rejection = dependency_rejection(dependent, head)
                    orders.append(dict(text_id=row.text_id, khm=row.khm, version=row.version,
                                       voice=head["voice"], kind=kind, subkind=subkind,
                                       postposed=int(after), reporting=head["lemma"] in REPORTING,
                                       dependent=dependent["text"], head=head["text"],
                                       sentence=row.text[sentence["start"]:sentence["stop"]],
                                       accepted=not bool(rejection), rejection=rejection,
                                       start=min(head["start"], dependent["start"]),
                                       stop=max(head["stop"], dependent["stop"])))
    features = pd.DataFrame(text_rows)
    all_pos = sorted({r["pos"] for r in pos_rows})
    pos = pd.DataFrame(pos_rows).set_index(["text_id", "pos"])
    full = pd.MultiIndex.from_product([features.text_id, all_pos], names=["text_id", "pos"])
    pos = pos[["count"]].reindex(full, fill_value=0).reset_index().merge(
        features[["text_id", "khm", "version", "words"]], on="text_id")
    pos["percent"] = 100 * pos["count"] / pos["words"]
    ngrams = []
    for n in [2]:
        candidates = set().union(*(ngram_counts[t, n] for t in features.text_id))
        for pattern in candidates:
            count = sum(ngram_counts[t, n][pattern] for t in features.text_id)
            tales = {r.khm for r in features.itertuples() if ngram_counts[r.text_id, n][pattern]}
            if count < 20 or len(tales) < min(4, features.khm.nunique()):
                continue
            for r in features.itertuples():
                example, excerpt = ngram_examples[r.text_id, n].get(pattern, ("", ""))
                denominator = opportunities[r.text_id, n]
                ngrams.append(dict(text_id=r.text_id, khm=r.khm, version=r.version, n=n,
                                   pattern=pattern, count=ngram_counts[r.text_id, n][pattern],
                                   opportunities=denominator, tales_with_pattern=len(tales),
                                   per1000=1000 * ngram_counts[r.text_id, n][pattern] / denominator if denominator else np.nan,
                                   example=example, context=excerpt))
    return dict(features=features, pos=pos, ngrams=pd.DataFrame(ngrams),
                punctuation=pd.DataFrame(punctuation),
                order=pd.DataFrame(orders), speech_warnings=pd.DataFrame(warnings))


def order_summary(order, features, kind, subkind=None, reporting=None):
    selected = order[order.kind.eq(kind) & order.accepted].copy()
    if subkind:
        selected = selected[selected.subkind.eq(subkind)]
    if reporting is not None:
        selected = selected[selected.reporting.eq(reporting)]
    result = features[["text_id", "khm", "version"]].merge(pd.DataFrame({"voice": VOICES}), how="cross")
    counts = selected.groupby(["text_id", "voice"]).postposed.agg(["size", "sum"]).reset_index()
    result = result.merge(counts, on=["text_id", "voice"], how="left")
    result[["size", "sum"]] = result[["size", "sum"]].fillna(0).astype(int)
    result["percent"] = 100 * result["sum"] / result["size"].replace(0, np.nan)
    return result


def alignment_tokens(sentences):
    contents, lengths = [], []
    for sentence in sentences:
        words = [t for t in sentence["tokens"] if t["word"]]
        chosen = [t["lemma"] for t in words if t["pos"] in {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
                  or t["text"].lower() in {"не", "нет"}]
        contents.append(" ".join(chosen))
        lengths.append(len(words))
    return contents, np.array(lengths)


ALIGN_STEPS = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2)]
ALIGN_CONFIG = dict(min_cosine=.16, gap=.50, merge=.09, length=.04)


def align_pair(a_vectors, b_vectors, a_words, b_words):
    """Global monotone dynamic programming, 1–3 sentence blocks and explicit gaps.

    Costs are exploratory fixed settings, not fitted to a gold alignment.
    The settings are recorded in ALIGN_CONFIG and exported to the workbook.
    """
    from scipy.sparse import vstack
    from sklearn.preprocessing import normalize

    n, m = len(a_words), len(b_words)
    av, bv, al, bl = {}, {}, {}, {}
    for k in [1, 2, 3]:
        if n >= k:
            av[k] = normalize(vstack([sum((a_vectors[i + j:i + j + 1] for j in range(1, k)),
                                         a_vectors[i:i + 1]) for i in range(n - k + 1)], format="csr"))
            al[k] = np.convolve(a_words, np.ones(k, dtype=int), mode="valid")
        if m >= k:
            bv[k] = normalize(vstack([sum((b_vectors[i + j:i + j + 1] for j in range(1, k)),
                                         b_vectors[i:i + 1]) for i in range(m - k + 1)], format="csr"))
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
    assert [i for r in result for i in r["a"]] == list(range(n))
    assert [j for r in result for j in r["b"]] == list(range(m))
    return result


def align_corpus(corpus, documents):
    """Petnikov is the technical anchor; combine two monotone alignments into triples."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    rows, pair_rows = [], []
    for khm, group in corpus.groupby("khm", sort=False):
        texts = {r.version: r for r in group.itertuples()}
        sents = {v: documents[texts[v].text_id] for v in VERSIONS}
        seqs = {v: alignment_tokens(sents[v]) for v in VERSIONS}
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
                pair_rows.append(dict(khm=khm, target=target,
                                      anchor_sentences=",".join(str(i + 1) for i in link["a"]),
                                      target_sentences=",".join(str(i + 1) for i in link["b"]),
                                      similarity=link["similarity"] if an and bn else np.nan,
                                      status="соответствие" if an and bn else "без соответствия"))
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
        for v in VERSIONS:
            recovered = [i for component in ordered for version, i in sorted(component) if version == v]
            assert recovered == list(range(len(sents[v]))), f"Нарушен порядок {khm}/{v}"
        coverage = Counter()
        for number, component in enumerate(ordered, 1):
            result = dict(khm=khm, fragment=number, reference_title=group.iloc[0].reference_title)
            root = find(component[0])
            scores = {v: [score for node, target, score in links if target == v and find(node) == root]
                      for v in ["polevoy", "vvedensky"]}
            for v in VERSIONS:
                indices = sorted(i for version, i in component if version == v)
                coverage.update((v, i) for i in indices)
                result[v + "_sentences"] = ",".join(str(i + 1) for i in indices)
                if indices:
                    assert indices == list(range(min(indices), max(indices) + 1))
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
        assert set(coverage) == set(nodes) and all(count == 1 for count in coverage.values())
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


def check_methods():
    """Small meaningful regression checks; corpus invariants run separately."""
    check_subject_methods()
    check_processing_methods()
    check_nonfinite_methods()
    check_discourse_methods()
    check_discourse_boundaries()
    text = 'Он сказал: «Я приду, — сказал он, — завтра!» И ушёл.'
    mask, _, _, unmatched = speech_mask(text)
    assert mask[text.index("Я")] and mask[text.index("завтра")]
    assert not mask[text.index("сказал он")] and not mask[text.index("ушёл")]
    assert unmatched == 0
    text = '— Здравствуй! — сказал он. Потом ушёл.\nОн жил-был один.'
    mask, _, _, _ = speech_mask(text)
    assert mask[text.index("Здравствуй")] and not mask[text.index("Потом")]
    assert not mask[text.index("жил")]
    text = 'Она сказала: «Раз, два, три,\nГоршочек, вари!»\n— и он начал варить.'
    mask, _, _, _ = speech_mask(text)
    assert mask[text.index("вари")] and not mask[text.index("начал")]
    text = 'Он подумал: «Куда идти?»\n— Ну вот, — сказал он.- Ты думаешь, что я слаб?'
    mask, _, _, _ = speech_mask(text)
    assert mask[text.index("Ну")] and mask[text.index("Ты")]
    assert not mask[text.index("сказал")]
    text = '— Помни, — сказал он, — что говорит меняла, то неправда.'
    mask, _, _, _ = speech_mask(text)
    assert mask[text.index("что говорит")] and not mask[text.index("сказал")]
    text = 'Вот соломинка и говорит: — Откуда вы к нам, милые друзья?'
    mask, _, _, _ = speech_mask(text)
    assert mask[text.index("Откуда")] and not mask[text.index("говорит")]
    text = 'Случайная " ошибка.\nОн сказал: «Ты крикнешь: „Я уже здесь!”»\n«Можно начинать?»'
    mask, _, _, unmatched = speech_mask(text)
    assert mask[text.index("Я уже")] and mask[text.index("Можно")]
    assert not mask[text.index("ошибка")] and unmatched == 1
    text = 'Рассказчик долго объяснял эту историю. Вот соломинка и говорит: — Откуда вы к нам?'
    mask, _, _, _ = speech_mask(text)
    assert mask[text.index("Откуда")] and not mask[text.index("историю")]
    text = '— Ладно,- ответил портной, а про себя подумал: «Я слаб, да умён».'
    mask, _, _, _ = speech_mask(text)
    assert mask[text.index("Я слаб")] and not mask[text.index("ответил")]
    text = '— Денег я не хочу. — Взвалил он мешок на плечи и пошёл домой.'
    mask, _, _, _ = speech_mask(text)
    assert mask[text.index("Денег")] and not mask[text.index("Взвалил")]
    text = '— Нет! — закричал ростовщик. Разве платье не моё?'
    mask, _, _, _ = speech_mask(text)
    assert mask[text.index("Разве")] and not mask[text.index("ростовщик")]
    narrative = SPEECH_BOUNDARY_FIXES["khm020_vvedensky"][0]
    text = '— Слушай, портной, я устал. ' + narrative
    mask, _, _, _ = speech_mask(text, "khm020_vvedensky")
    assert mask[text.index("Слушай")] and not mask[text.index(narrative)]
    text = next(iter(PARATEXT)) + "\nСказка.\n" + next(iter(PARATEXT))
    cleaned, log = exclude_leading_paratext(text, "test", "vvedensky")
    assert len(cleaned) == len(text) and len(log) == 1 and cleaned.endswith(next(iter(PARATEXT)))
    assert khm_sort_key("12a") > khm_sort_key("12")
    subject = dict(text="ты", pos="PRON", feats={"Case": "Nom", "Number": "Sing", "Person": "2"})
    verb = dict(text="отдам", feats={"Number": "Sing", "Person": "1"})
    assert dependency_rejection(subject, verb).startswith("нет согласования в лице")
    from scipy.sparse import csr_matrix
    a = csr_matrix([[1., 0, 0], [0, 1, 0]])
    b = csr_matrix([[1., 0, 0], [0, 0, 1], [0, 1, 0]])
    aligned = align_pair(a, b, np.array([4, 4]), np.array([4, 4, 4]))
    assert any(not r["a"] and r["b"] == [1] for r in aligned)
    assert sum(bool(r["a"] and r["b"]) for r in aligned) == 2
    split = align_pair(csr_matrix([[1., 1.]]), csr_matrix([[1., 0.], [0., 1.]]),
                       np.array([8]), np.array([4, 4]))
    assert len(split) == 1 and len(split[0]["b"]) == 2


    root = Path(__file__).resolve().parents[1]
    for khm in ["032", "071"]:
        text_id = f"khm{khm}_vvedensky"
        raw = (root / f"research/grimm_materials/texts_draft/{text_id}.txt").read_text(encoding="utf-8")
        restored, _ = restore_analysis_layout(raw, text_id)
        mask, units, _, _ = speech_mask(restored, text_id)
        assert len(raw) == len(restored)
        assert all(a == b or a.isspace() and b.isspace() for a, b in zip(raw, restored))
        if khm == "032":
            for phrase in ["Мать спрашивает:", "Взял Ганс ножик", "Побежала мать во двор"]:
                assert not mask[restored.index(phrase)]
            answer = restored.index("У Гретель я был")
            question = restored.index("Что ты ей подарил?")
            assert mask[answer] and mask[question]
            assert not any(a <= answer < question < b for a, b in units)
        else:
            assert not mask[restored.index("Король обрадовался и говорит:")]
            assert not mask[restored.index("Они и побежали.")]
            opening = restored.index("Ну,")
            continuation = restored.index("немного мне король жалованья дал")
            assert any(a <= opening < continuation < b for a, b in units)
            question = restored.index("Что это ты на одной ноге стоишь?")
            answer = restored.index("Отдыхаю.")
            assert not any(a <= question < answer < b for a, b in units)


def export_workbook(root, corpus, cleaning, measurements, alignment, subject_counts, examples, versions):
    """Keep eight analysis sheets; corrections are documented in Methods."""
    from openpyxl.styles import Alignment
    output = root / "results/grimm_analysis.xlsx"
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_suffix(".xlsx.part")
    methods = pd.DataFrame([
        ("Корпус", "15 одинаковых сказок, 45 текстов; источники и SHA-256 в реестре"),
        ("Разметка", "Natasha NewsMorphTagger/NewsSyntaxParser, UD. Леммы для сопоставления и словарей: pymorphy3"),
        ("Опечатки", "Шесть проверенных замен применены к аналитической копии в отдельной ячейке. Исходники не меняются; координаты точной разметки пересчитываются. Журнал ниже"),
        ("Средние", "Сначала нормировка внутри текста, затем равный вес сказок; отсутствующие POS/биграммы = 0, отсутствие подлежащих/глаголов = NaN"),
        ("Неличные формы", "Part/Conv модели подтверждаются известными словарными разборами PRTF/PRTS/GRND; дополнительно учитываются однозначные словарные формы. Полные и краткие причастия разделены. Проверенные именные и адъективные употребления исключены по контексту (nonfinite_exclusions в annotations.json). На 1000 слов; это подсчёт форм, а не количества оборотов"),
        ("Биграммы", "Без пересечения пунктуации/предложения; на 1000 допустимых позиций. Отбор >=20 употреблений и >=4 сказок. В книге 10 биграмм из ноутбука; только биграммы"),
        ("Типы текста", json.dumps(ANNOTATIONS["policy"], ensure_ascii=False)),
        ("Точная разметка", "Правила и история частичной проверки: annotations.json. Слова повествователя (например, «думает») отделены от мысли персонажа"),
        ("Подлежащие", "nsubj — найденная моделью связь подлежащего с глаголом; оставлены финитные VERB и пары, прошедшие фильтр падежа/согласования. nominal_percent = 100*NOUN/PROPN / (NOUN/PROPN + личные PRON 3 лица). Постпозиция считается отдельно для существительных и местоимений"),
        ("Сопоставление", "Разбиение на предложения → леммы → TF-IDF → косинус блоков → монотонное выравнивание с пропусками. Опора — Петников; параметры: " + json.dumps(ALIGN_CONFIG)),
        ("Примеры", "F01 (KHM103), F02 (KHM119) и F03 (KHM20) выбраны один раз; их номера и границы фиксированы. Контексты уточнены после сопоставления. Косинус автоматических групп не приписывается ручным границам"),
        ("Ограничения", "Небольшая выборка; переводчик, адресация, эпоха и редактура смешаны. Синтаксис автоматический; источники не полностью сверены с изданиями"),
        ("Роль ИИ", "ИИ: код, эвристики, графики и черновые выводы. Авторы проекта: тема, материал, замечания к опечаткам и проверка 12 диагностических эпизодов"),
        ("Версии библиотек", json.dumps(versions, ensure_ascii=False)),
    ], columns=["Параметр", "Описание"])
    corrections = measurements["corrections"]
    for row in corrections.itertuples():
        methods.loc[len(methods)] = ["Исправление: " + row.text_id, f"{row.old!r} → {row.new!r}; замен: {row.count}"]
    grams = measurements["ngrams"]
    means = grams.groupby(["pattern", "version"]).per1000.mean().unstack()
    differences = (means.vvedensky - means[["polevoy", "petnikov"]].mean(axis=1)).abs()
    selected_grams = grams[grams.pattern.isin(differences.nlargest(10).index)]
    syntax = subject_counts.copy()
    accepted = measurements["order"][measurements["order"].accepted]
    keys = ["text_id", "voice", "reporting"]
    for kind, prefix in [("существительное", "nominal"), ("местоимение", "pronoun")]:
        counts = accepted[accepted.subkind.eq(kind)].groupby(keys).postposed.agg(["size", "sum"]).reset_index()
        counts[prefix + "_postposed_percent"] = 100 * counts["sum"] / counts["size"]
        counts = counts.rename(columns={"size": prefix + "_order_n"})
        syntax = syntax.merge(counts[keys + [prefix + "_order_n", prefix + "_postposed_percent"]], on=keys, how="left")
    example_rows = []
    for item in examples.to_dict("records"):
        for version in VERSIONS:
            example_rows.append({"ID": item["example_id"], "KHM": item["khm"], "Эпизод": item["title"], "Адаптация": item["adaptation"], "Версия": LABELS[version],
                "Размеченный текст": item[version + "_marked"], "Только речь": item[version + "_speech_text"],
                "Слов": item[version + "_words"], "Слов в речи": item[version + "_speech_words"], "Речь, %": item[version + "_speech_percent"],
                "Предложения": item[version + "_sentences"]})
    tables = {
        "Методика": methods,
        "Тексты": measurements["features"].merge(corpus[["text_id", "source_url", "source_edition", "sha256"]], on="text_id"),
        "Части речи": measurements["pos"], "Биграммы": selected_grams,
        "Пунктуация": measurements["punctuation"], "Подлежащие": syntax,
        "Сопоставления": alignment,
        "Примеры": pd.DataFrame(example_rows),
    }
    with temporary.open("wb") as handle:
        with pd.ExcelWriter(handle, engine="openpyxl") as writer:
            for name, table in tables.items():
                safe = table.copy()
                for column in safe.select_dtypes(include="object"):
                    safe[column] = safe[column].map(lambda value: "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@")) else value)
                safe.to_excel(writer, sheet_name=name, index=False)
                sheet = writer.sheets[name]
                sheet.freeze_panes, sheet.auto_filter.ref = "A2", sheet.dimensions
                for column in sheet.columns:
                    header = str(column[0].value or "")
                    long = any(word in header.lower() for word in ["text", "sentence", "context", "описание", "текст", "речь"]) or header in VERSIONS
                    width = 80 if name == "Примеры" and long else 50 if long else 22
                    sheet.column_dimensions[column[0].column_letter].width = width
                    if long:
                        for cell in column[1:]:
                            cell.alignment = Alignment(vertical="top", wrap_text=True)
                            lines = sum(max(1, math.ceil(len(part) / (width - 4))) for part in str(cell.value or "").split("\n"))
                            sheet.row_dimensions[cell.row].height = max(sheet.row_dimensions[cell.row].height or 15, min(409, 16 * (lines + 1)))
    temporary.replace(output)
    return output


def subject_summary(order, features):
    """Form of finite-verb subjects; denominator is nominal + personal 3rd.

    NOUN/PROPN do not necessarily name an animate character. Zero subjects,
    referents and coreference chains are not identified by this measure.
    """
    selected = order[order.kind.eq("подлежащее — глагол") & order.accepted & order.voice.isin(VOICES)].copy()

    def subject_type(row):
        if row.subkind == "существительное":
            return "nominal"
        normalized = lemma(row.dependent)
        if normalized in {"он", "она", "оно", "они"}:
            return "personal_3"
        if normalized in {"я", "ты", "мы", "вы"}:
            return "personal_1_2"
        return "other_pronoun"

    selected["subject_type"] = selected.apply(subject_type, axis=1)
    categories = ["nominal", "personal_3", "personal_1_2", "other_pronoun"]
    result = features[["text_id", "khm", "version"]].merge(
        pd.DataFrame({"voice": VOICES}), how="cross").merge(
        pd.DataFrame({"reporting": [False, True]}), how="cross")
    counts = selected.groupby(["text_id", "voice", "reporting", "subject_type"]).size()
    counts = counts.unstack("subject_type", fill_value=0).reindex(columns=categories, fill_value=0).reset_index()
    result = result.merge(counts, on=["text_id", "voice", "reporting"], how="left")
    result[categories] = result[categories].fillna(0).astype(int)
    result["all_subjects"] = result[categories].sum(axis=1)
    result["denominator"] = result.nominal + result.personal_3
    result["nominal_percent"] = 100 * result.nominal / result.denominator.replace(0, np.nan)
    assert result[categories].sum().sum() == len(selected)
    return result, selected


def example_pack(corpus, documents, subjects, example_ids):
    """Render explicitly chosen, fixed episodes; no ranking or auto-selection."""
    sources = corpus.set_index(["khm", "version"])
    available = {item["example_id"]: item for item in ANNOTATIONS["examples"]}
    rows = []
    tags = {"речь": "РЕЧЬ", "мысль": "МЫСЛЬ", "надпись": "НАДПИСЬ"}
    for example_id in example_ids:
        item = available[example_id]
        result = {key: item[key] for key in ["example_id", "khm", "title", "description", "adaptation"]}
        for version in VERSIONS:
            source = sources.loc[(item["khm"], version)]
            edits = source.get("text_edits", [])
            start, stop = project_span(source.text, item["texts"][version], edits)
            text = source.text[start:stop]
            labels = discourse_labels(source.text, source.text_id, edits)[start:stop]
            segments = discourse_segments(text, labels)
            marked = []
            for kind, fragment in segments:
                tag = tags.get(kind)
                marked.append(f"[{tag}]{fragment}[/{tag}]" if tag else fragment)
            result[version] = text
            result[version + "_marked"] = "".join(marked)
            result[version + "_speech_text"] = " … ".join(fragment.strip() for kind, fragment in segments if kind == "речь" and WORD.search(fragment)) or "Нет"
            links = subjects[subjects.text_id.eq(source.text_id) & subjects.start.ge(start) & subjects.stop.le(stop)]
            result[version + "_subjects"] = "\n".join(f"{r.dependent} → {r.head}" for r in links.itertuples()) or "Нет отобранных связей"
            sents = documents[source.text_id]
            result[version + "_sentences"] = ", ".join(str(i + 1) for i, sentence in enumerate(sents) if sentence["stop"] > start and sentence["start"] < stop)
            words = [token for token in tokens_in(sents) if token["word"] and start <= token["start"] and token["stop"] <= stop]
            result[version + "_words"] = len(words)
            result[version + "_speech_words"] = sum(token["voice"] == "речь" for token in words)
            result[version + "_speech_percent"] = 100 * result[version + "_speech_words"] / len(words) if words else np.nan
        rows.append(result)
    return pd.DataFrame(rows)


def check_subject_methods():
    features = pd.DataFrame([dict(text_id="a", khm="1", version="vvedensky"), dict(text_id="b", khm="1", version="petnikov")])
    base = dict(text_id="a", khm="1", version="vvedensky", voice="повествование", reporting=False,
                accepted=True, kind="подлежащее — глагол", subkind="местоимение", dependent="она")
    rows = pd.DataFrame([base, dict(base, subkind="существительное", dependent="коза"), dict(base, dependent="я"),
                         dict(base, dependent="кто"), dict(base, subkind="существительное", dependent="волк", accepted=False),
                         dict(base, dependent="он", reporting=True), dict(base, subkind="существительное", dependent="кот", voice="речь")])
    counts, links = subject_summary(rows, features)
    baseline = counts[counts.text_id.eq("a") & counts.voice.eq("повествование") & ~counts.reporting].iloc[0]
    assert baseline.nominal == 1 and baseline.personal_3 == 1
    assert baseline.personal_1_2 == 1 and baseline.other_pronoun == 1
    assert baseline.denominator == 2 and baseline.nominal_percent == 50
    assert len(links) == 6 and len(counts) == 8
    assert counts[counts.text_id.eq("b")].nominal_percent.isna().all()


def discourse_labels(text, text_id=None, text_edits=None):
    """Four separate layers; quotation marks alone do not establish dialogue."""
    mask, _, inserts, _ = speech_mask(text, text_id)
    labels = np.full(len(text), "повествование", dtype=object)
    labels[mask] = "речь"
    thinking = {"думать", "подумать", "решить", "размышлять"}
    writing = {"вышить", "написать", "начертать", "прочитать", "прочесть"}
    quotes, _ = quote_spans(text)
    for start, stop in sorted(quotes, key=lambda span: (span[0], -span[1])):
        prefix = text[max(0, start - 130):start]
        clause = re.split(r"[.!?\n]", prefix)[-1]
        words = [lemma(t.text) for t in tokenize(clause) if WORD.fullmatch(t.text)][-7:]
        inside = text[start:min(stop, start + 100)]
        introducers = [word for word in words if word in REPORTING or word in thinking or word in writing]
        closest = introducers[-1] if introducers else None
        kind = None
        if closest in writing or (closest is None and "букв" in clause and "пояс" in clause):
            kind = "надпись"
        elif closest in thinking or re.search(r"[—–-]\s*(?:думает|подумал|думал)\b", inside, re.I):
            kind = "мысль"
        if kind:
            section = labels[start:stop]
            section[mask[start:stop]] = kind
    pattern = r"\b(?:думал[аи]?|подумал[аи]?|думает)\b\s*:\s*"
    for match in re.finditer(pattern, text, re.I):
        if labels[match.start()] != "повествование":
            continue
        start = match.end()
        if start < len(text) and text[start] in '«„“"':
            continue
        ending = re.search(r"[.!?]|\n\s*\n", text[start:])
        stop = start + ending.end() if ending else len(text)
        labels[start:stop] = "мысль"
    for start, stop in inserts:
        section = labels[start:stop]
        section[~mask[start:stop]] = "повествование"
    for correction in ANNOTATIONS["spans"]:
        if correction["text_id"] != text_id:
            continue
        start, stop = project_span(text, correction, text_edits)
        labels[start:stop] = correction["kind"]
    return labels


def discourse_segments(text, labels):
    """Consecutive stretches for display, not speaker turns."""
    result, start = [], 0
    while start < len(text):
        stop = start + 1
        while stop < len(text) and labels[stop] == labels[start]:
            stop += 1
        result.append((labels[start], text[start:stop]))
        start = stop
    return result



def check_discourse_methods():
    """Regressions for the human feedback; no parser run is needed."""
    corpus, _, _ = load_corpus(Path(__file__).resolve().parents[1])
    for correction in ANNOTATIONS["spans"]:
        row = corpus[corpus.text_id.eq(correction["text_id"])].iloc[0]
        labels = discourse_labels(row.text, row.text_id, getattr(row, "text_edits", []))
        if correction["kind"] == "надпись":
            assert (labels[correction["start"]:correction["stop"]] == "надпись").all()
        elif correction["kind"] == "мысль":
            position = row.text.index("золот", correction["start"])
            assert labels[position] == "мысль"
    text = 'Он думал: вот сейчас повезёт! Потом ушёл.'
    labels = discourse_labels(text)
    assert labels[text.index("сейчас")] == "мысль"
    assert labels[text.index("думал")] == "повествование"
    text = '— Ладно, — ответил он, а про себя подумал: «Я слаб, да умён».'
    labels = discourse_labels(text)
    assert labels[text.index("Я слаб")] == "мысль"
    assert labels[text.index("ответил")] == "повествование"


def check_discourse_boundaries():
    examples = [
        ('Мельник подумал: «Это зло», но волк сказал: «Я тебя съем».', 'Я тебя съем', 'речь'),
        ('Мясник думал, что это шутка, но мужик сказал: «Деньги нужны!»', 'Деньги нужны', 'речь'),
        ('Она подумала, что он спит, встала и легла.', 'встала', 'повествование'),
        ('Великан прочитал и подумал: «Надо его испытать».', 'Надо его испытать', 'мысль'),
        ('Он подумал: «Это так». Потом сказал: «Идём».', 'Потом', 'повествование'),
    ]
    for text, phrase, kind in examples:
        assert discourse_labels(text)[text.index(phrase)] == kind


def apply_text_fixes(corpus, fixes):
    """Correct analytical copies; retain source text and original coordinates."""
    result = corpus.copy(deep=True)
    result["source_text"] = corpus.get("source_text", corpus.text)
    result["text_edits"] = [[] for _ in range(len(result))]
    requested = defaultdict(list)
    for text_id, old, new in fixes:
        if result.text_id.eq(text_id).sum() != 1:
            raise ValueError(f"Неизвестный или повторный text_id: {text_id}")
        requested[text_id].append((old, new))
    journal = []
    for index, row in result.iterrows():
        source = row.source_text
        edits = []
        for old, new in requested[row.text_id]:
            count = source.count(old)
            if count != 1:
                raise ValueError(f"Ожидалось одно вхождение {old!r} в {row.text_id}; найдено {count}")
            start = source.index(old)
            edits.append(dict(start=start, stop=start + len(old), old=old, new=new))
            journal.append(dict(text_id=row.text_id, old=old, new=new, count=count))
        edits.sort(key=lambda edit: edit["start"])
        if any(a["stop"] > b["start"] for a, b in zip(edits, edits[1:])):
            raise ValueError(f"Пересекающиеся исправления: {row.text_id}")
        text = source
        for edit in reversed(edits):
            text = text[:edit["start"]] + edit["new"] + text[edit["stop"]:]
        result.at[index, "text"] = text
        result.at[index, "text_edits"] = edits
    return result, pd.DataFrame(journal)


def project_span(text, span, edits=None):
    """Translate an original annotated interval after length-changing fixes."""
    edits = edits or []

    def offset(position):
        shift = 0
        for edit in edits:
            if edit["start"] < position < edit["stop"]:
                raise ValueError("Граница разметки находится внутри исправляемой опечатки")
            if edit["stop"] <= position:
                shift += len(edit["new"]) - len(edit["old"])
        return position + shift

    start, stop = offset(span["start"]), offset(span["stop"])
    expected = span["text"]
    for edit in reversed(edits):
        if span["start"] <= edit["start"] and edit["stop"] <= span["stop"]:
            a, b = edit["start"] - span["start"], edit["stop"] - span["start"]
            if expected[a:b] != edit["old"]:
                raise ValueError("Поправка не совпадает с исходным текстом разметки")
            expected = expected[:a] + edit["new"] + expected[b:]
    if text[start:stop] != expected:
        raise ValueError(f"Изменился проверенный контекст: {span['start']}:{span['stop']}")
    return start, stop

def examples_html(examples):
    """Three parallel columns with the observed adaptation in each heading."""
    from html import escape
    blocks = []
    for item in examples.to_dict("records"):
        columns = []
        for version in VERSIONS:
            marked = escape(item[version + "_marked"])
            for tag, color in [("РЕЧЬ", "#d9eedf"), ("МЫСЛЬ", "#dceafa"), ("НАДПИСЬ", "#fff0b3")]:
                marked = marked.replace("[" + tag + "]", '<mark style="background:' + color + '">').replace("[/" + tag + "]", "</mark>")
            caption = (f"Слов: {item[version + '_words']}; в речи: {item[version + '_speech_words']} ({item[version + '_speech_percent']:.1f}%); "
                       f"предложения {item[version + '_sentences']}")
            speech = escape(item[version + "_speech_text"])
            columns.append('<td style="vertical-align:top;padding:10px;width:33%;white-space:pre-wrap"><b>' +
                           LABELS[version] + '</b><br><small>' + caption + '</small><br>' + marked +
                           '<hr><b>Только речь:</b> ' + speech + '</td>')
        heading = item["example_id"] + " · KHM " + item["khm"] + " · " + item["title"] + " (" + item["adaptation"] + ")"
        blocks.append('<details open style="margin:14px 0"><summary>' + escape(heading) + '</summary><p>' +
                      escape(item["description"]) + '</p><table style="width:100%;table-layout:fixed"><tr>' +
                      ''.join(columns) + '</tr></table></details>')
    return ''.join(blocks)


def check_processing_methods():
    """Check variable-length corrections without an NLP model."""
    corpus = pd.DataFrame([dict(text_id="a", text="ab | qrst | uv")])
    fixed, journal = apply_text_fixes(corpus, [("a", "ab", "a b"), ("a", "qrst", "qr")])
    start, stop = project_span(fixed.iloc[0].text, dict(start=12, stop=14, text="uv"), fixed.iloc[0].text_edits)
    assert fixed.iloc[0].text[start:stop] == "uv" and corpus.iloc[0].text == "ab | qrst | uv"
    repeated, _ = apply_text_fixes(fixed, [("a", "ab", "a b"), ("a", "qrst", "qr")])
    assert repeated.iloc[0].text == fixed.iloc[0].text



@lru_cache(maxsize=40000)
def nonfinite_kind(word, model_form=""):
    """Validate model Part/Conv labels; recover unambiguous dictionary forms."""
    parses = [parse for parse in MORPH.parse(word.lower()) if parse.is_known]
    kinds = {"PRTF": "participle_full", "PRTS": "participle_short", "GRND": "converb"}
    allowed = {"Part": {"PRTF", "PRTS"}, "Conv": {"GRND"}}.get(model_form, set())
    supported = [parse for parse in parses if str(parse.tag.POS) in allowed]
    if supported:
        return kinds[str(supported[0].tag.POS)]
    alternatives = {kinds.get(str(parse.tag.POS)) for parse in parses}
    if parses and len(alternatives) == 1 and None not in alternatives:
        return next(iter(alternatives))
    return None


def check_nonfinite_methods():
    for word, model, expected in [
        ("пекарь", "Part", None), ("посыпь", "Conv", None), ("козляточки", "Conv", None),
        ("запутавшуюся", "Part", "participle_full"), ("открыта", "Part", "participle_short"),
        ("поджав", "Conv", "converb"), ("скорчив", "", "converb"),
    ]:
        assert nonfinite_kind(word, model) == expected
