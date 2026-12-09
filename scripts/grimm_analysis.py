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
# One checked source-formatting defect: narration is glued to a dialogue line.
# This is a transparent local annotation correction, not a change to the source
# and not evidence that the rest of the corpus has been manually verified.
SPEECH_BOUNDARY_FIXES = {
    "khm020_vvedensky": [
        "Тут портной соскочил с ветки и ухватился за дерево обеими руками, как будто он всё время шёл позади великана."
    ]
}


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
        corpus.loc[i, "text_id"] = text_id
        corpus.loc[i, "text"] = cleaned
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
        # A stray straight quote must not swallow later Russian quotations.
        # Straight pairs are local to a line; typographic pairs may span verses.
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
            # Keep completed inner pairs even below an unmatched outer opener.
            spans.append((start, i + 1))
        elif char in pairs:
            stack.append((i, pairs[char]))
        elif char in "»”":
            unmatched += 1
    return spans, unmatched + len(stack) + int(straight_start is not None)


def is_reporter(fragment):
    words = [x.text for x in tokenize(fragment) if WORD.fullmatch(x.text)][:5]
    # These are usually the continuation of an utterance, not an author insert:
    # «— ты думаешь…», «— что говорит меняла…». Do not erase quoted discussion.
    if not words or words[0].lower() in {"я", "ты", "мы", "вы", "что", "как", "если", "чтобы", "когда",
                                       "чего", "почему", "где", "кто", "зачем", "разве", "неужели"}:
        return False
    for word in words:
        parse = MORPH.parse(word.lower())[0]
        if (parse.normal_form in REPORTING and str(parse.tag.POS) == "VERB"
                and "impr" not in parse.tag and str(parse.tag.person) not in {"1per", "2per"}):
            return True
    return False


def speech_mask(text, text_id=None):
    """Reproducible typographic heuristic, not a quotation/speaker attribution model."""
    quoted, unmatched = quote_spans(text)
    spans = list(quoted)
    offset, previous = 0, ""
    for line in text.splitlines(keepends=True):
        # A dash after a closed verse quotation often resumes the narrator.
        continuation = (bool(re.search(r'[»”"]\s*[.!?]?\s*$', previous))
                        and bool(re.match(r"^\s*[—–-]\s+[а-яё]", line)))
        if re.match(r"^\s*[—–-]\s+\S", line) and not continuation:
            spans.append((offset, offset + len(line.rstrip("\n"))))
        # Several sources put a dash-led utterance after a colon on the same line.
        for intro in re.finditer(r":\s*[—–-]\s+", line):
            prefix = re.split(r"[.!?:]", line[:intro.start()])[-1]
            prefix_words = [t.text for t in tokenize(prefix) if WORD.fullmatch(t.text)]
            if is_reporter(" ".join(prefix_words[-5:])):
                dash = re.search(r"[—–-]", intro.group())
                spans.append((offset + intro.start() + dash.start(), offset + len(line.rstrip("\n"))))
        if line.strip():
            previous = line.strip()
        offset += len(line)
    # Join overlapping units, including a quotation inside a dash-led line.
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
        # Ignore word-internal dashes and the initial dialogue dash.
        dashes = [m.start() for m in re.finditer(r"(?<!\w)[—–-](?!\w)", fragment)]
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
                # Some untidy sources resume an utterance after the reporting
                # sentence without printing its second dash: «…сказал он. Разве…?».
                resumed = re.search(r"[.!?]\s+(?=(?:Разве|Неужели|Почему|Зачем|Кто|Где)\b)", tail)
                if resumed:
                    end = left + 1 + resumed.end()
                mask[start + left:start + end] = False
                inserts.append((start + left, start + end))
    # Preserve a quotation/thought embedded inside the removed author insert.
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


def dependency_rejection(dependent, head, sentence_tokens, kind):
    """Conservative grammatical screen, not proof that the surviving parse is right."""
    df, hf = dependent["feats"], head["feats"]
    if kind == "подлежащее — глагол":
        if df.get("Case") != "Nom":
            return "подлежащее не в именительном падеже"
        if df.get("Number") and hf.get("Number") and df["Number"] != hf["Number"]:
            return "нет согласования в числе"
        expected_person = ({"я": "1", "мы": "1", "ты": "2", "вы": "2"}.get(dependent["text"].lower(), "3")
                           if dependent["pos"] in {"NOUN", "PROPN", "PRON"} else df.get("Person"))
        if hf.get("Person") and expected_person and hf["Person"] != expected_person:
            possible_persons = {str(p.tag.person).replace("per", "") for p in MORPH.parse(head["text"].lower())
                                if str(p.tag.POS) == "VERB"}
            if expected_person not in possible_persons:
                return "нет согласования в лице (словарь не подтверждает подходящую форму)"
        if (hf.get("Tense") == "Past" and hf.get("Number") == "Sing"
                and df.get("Gender") and hf.get("Gender") and df["Gender"] != hf["Gender"]):
            return "нет согласования в роде"
    else:
        adjective_parses = [p for p in MORPH.parse(dependent["text"].lower())
                            if str(p.tag.POS) == "ADJF" and p.is_known and "Apro" not in p.tag]
        if not adjective_parses:
            return "словарь не подтверждает неместоименное прилагательное"
        for feature in ["Case", "Number"] + ([] if hf.get("Number") == "Plur" else ["Gender"]):
            if df.get(feature) and hf.get(feature) and df[feature] != hf[feature]:
                return "нет согласования определения"
        left, right = sorted([dependent["start"], head["start"]])
        for token in sentence_tokens:
            if left < token["start"] < right and (token["feats"].get("VerbForm") == "Fin"
                                                  or token["text"] in {",", ";", ":", ".", "!", "?"}):
                return "между определением и существительным глагол или граница части"
    return ""


def measure(corpus, documents):
    text_rows, pos_rows, punctuation, units, orders, warnings = [], [], [], [], [], []
    ngram_counts, ngram_examples, opportunities = {}, {}, {}
    for row in corpus.itertuples():
        sentences = documents[row.text_id]
        mask, spans, inserts, unmatched = speech_mask(row.text, row.text_id)
        toks = tokens_in(sentences)
        words = [t for t in toks if t["word"]]
        for t in toks:
            t["voice"] = "речь" if mask[(t["start"] + t["stop"] - 1) // 2] else "повествование"
        counts = Counter(t["pos"] for t in words)
        speech_words = sum(t["voice"] == "речь" for t in words)
        lengths = []
        for ui, (start, stop) in enumerate(spans):
            selected = [t for t in words if start <= t["start"] < stop and t["voice"] == "речь"]
            if not selected:
                continue
            lengths.append(len(selected))
            units.append(dict(text_id=row.text_id, khm=row.khm, version=row.version, unit=ui + 1,
                              start=start, stop=stop, words=len(selected), text=row.text[start:stop]))
        assert sum(lengths) == speech_words, f"Повтор или потеря слов речи: {row.text_id}"
        text_rows.append(dict(text_id=row.text_id, khm=row.khm, version=row.version, title=row.title,
                              words=len(words), sentences=len(sentences),
                              mean_sentence_words=len(words) / len(sentences),
                              speech_words=speech_words, speech_percent=100 * speech_words / len(words),
                              speech_units=len(lengths), mean_speech_unit_words=np.mean(lengths) if lengths else np.nan,
                              participles_per1000=1000 * sum(t["feats"].get("VerbForm") == "Part" for t in words) / len(words),
                              converbs_per1000=1000 * sum(t["feats"].get("VerbForm") == "Conv" for t in words) / len(words)))
        for pos, count in counts.items():
            pos_rows.append(dict(text_id=row.text_id, khm=row.khm, version=row.version, pos=pos, count=count))
        warnings.append(dict(text_id=row.text_id, unmatched_quotes=unmatched, reporter_inserts=len(inserts),
                             reviewed_boundary_fixes=len(SPEECH_BOUNDARY_FIXES.get(row.text_id, []))))
        for voice in VOICES + ["весь текст"]:
            denominator = sum(voice == "весь текст" or t["voice"] == voice for t in words)
            events = Counter()
            pattern = r"\.{3,}|…|[,;:!?]|(?<!\w)[—–-](?!\w)"
            for match in re.finditer(pattern, row.text):
                event_voice = "речь" if mask[match.start()] else "повествование"
                if voice != "весь текст" and event_voice != voice:
                    continue
                char = match.group()
                key = "многоточие" if char.startswith(".") or char == "…" else "тире" if char in "—–-" else char
                events[key] += 1
            for mark in [",", ";", ":", "?", "!", "многоточие", "тире"]:
                punctuation.append(dict(text_id=row.text_id, khm=row.khm, version=row.version,
                                        voice=voice, mark=mark, count=events[mark], words=denominator,
                                        per1000=events[mark] * 1000 / denominator if denominator else np.nan))
        for n in [2, 3]:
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
                elif dependent["rel"] == "amod" and dependent["pos"] == "ADJ" and head["pos"] in {"NOUN", "PROPN"}:
                    kind = "прилагательное — существительное"
                    after = dependent["start"] > head["start"]
                    subkind = "определение"
                if kind:
                    rejection = dependency_rejection(dependent, head, sentence["tokens"], kind)
                    orders.append(dict(text_id=row.text_id, khm=row.khm, version=row.version,
                                       voice=head["voice"], kind=kind, subkind=subkind,
                                       postposed=int(after), reporting=head["lemma"] in REPORTING,
                                       dependent=dependent["text"], head=head["text"],
                                       sentence=row.text[sentence["start"]:sentence["stop"]],
                                       accepted=not bool(rejection), rejection=rejection,
                                       start=min(head["start"], dependent["start"]),
                                       stop=max(head["stop"], dependent["stop"])))
    features = pd.DataFrame(text_rows)
    # Explicit zeros: each tale receives equal weight, even without the feature.
    all_pos = sorted({r["pos"] for r in pos_rows})
    pos = pd.DataFrame(pos_rows).set_index(["text_id", "pos"])
    full = pd.MultiIndex.from_product([features.text_id, all_pos], names=["text_id", "pos"])
    pos = pos[["count"]].reindex(full, fill_value=0).reset_index().merge(
        features[["text_id", "khm", "version", "words"]], on="text_id")
    pos["percent"] = 100 * pos["count"] / pos["words"]
    ngrams = []
    for n in [2, 3]:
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
                punctuation=pd.DataFrame(punctuation), speech=pd.DataFrame(units),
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
        # Sum unnormalised sentence TF-IDF vectors before normalising blocks:
        # otherwise a one-word interjection weighs as much as a long sentence.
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
        # Two pairwise blockings can bridge a target-side gap. Close these intervals
        # explicitly rather than copy a raw character range containing duplicated
        # sentences, or silently drop the inserted sentence. Flag such triples.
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
                    # Matched components must contain contiguous sentences in each version.
                    assert indices == list(range(min(indices), max(indices) + 1))
                    text = texts[v].text[sents[v][indices[0]]["start"]:sents[v][indices[-1]]["stop"]]
                    words = [t for i in indices for t in sents[v][i]["tokens"] if t["word"]]
                    result[v] = text
                    result[v + "_words"] = len(words)
                    result[v + "_speech_percent"] = 100 * sum(t["voice"] == "речь" for t in words) / len(words) if words else np.nan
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
    assert dependency_rejection(subject, verb, [], "подлежащее — глагол").startswith("нет согласования в лице")
    from scipy.sparse import csr_matrix
    a = csr_matrix([[1., 0, 0], [0, 1, 0]])
    b = csr_matrix([[1., 0, 0], [0, 0, 1], [0, 1, 0]])
    aligned = align_pair(a, b, np.array([4, 4]), np.array([4, 4, 4]))
    assert any(not r["a"] and r["b"] == [1] for r in aligned)
    assert sum(bool(r["a"] and r["b"]) for r in aligned) == 2
    split = align_pair(csr_matrix([[1., 1.]]), csr_matrix([[1., 0.], [0., 1.]]),
                       np.array([8]), np.array([4, 4]))
    assert len(split) == 1 and len(split[0]["b"]) == 2


def export_workbook(root, corpus, cleaning, measurements, alignment, pairs, order_tables, versions):
    from openpyxl.styles import Alignment

    output = root / "results/grimm_analysis.xlsx"
    output.parent.mkdir(exist_ok=True)
    methods = pd.DataFrame([
        ("Корпус", f"{corpus.khm.nunique()} сказок, {len(corpus)} текстов; только полные тройки из реестра"),
        ("Части речи / синтаксис", "Natasha NewsMorphTagger/NewsSyntaxParser, UD; автоматическая разметка, модель обучалась на новостях"),
        ("Леммы", "pymorphy3, первый разбор; для лексического сопоставления и словаря глаголов речи"),
        ("Средние", "Сначала частоты внутри текста, затем среднее по сказкам; отсутствующие POS/n-граммы = 0"),
        ("POS-сочетания", "Биграммы и триграммы соседних слов без пересечения пунктуации/предложения. На 1000 допустимых позиций; отбор >=20 употреблений и >=4 сказок"),
        ("Речь", "Сбалансированные кавычки, строки с начальным тире и ввод реплики через двоеточие/тире, минус слова автора по словарю/эвристике; включает цитаты и мысли; единицы типографические, не атрибуция говорящего"),
        ("Проверенная поправка речи", "KHM20 Введенский: повествовательное предложение «Тут портной соскочил с ветки…» склеено с репликой в одной строке; его маска исправлена по контексту. Точный текст поправки — SPEECH_BOUNDARY_FIXES в коде; исходник неизменен"),
        ("Тире", "Включает оформление диалога и ввод слов автора; не показатель сложности. Дефис внутри слова исключён"),
        ("Порядок слов", "nsubj при личном VERB; amod ADJ при NOUN/PROPN; только зависимые в одном типе речи. Фильтр падежа, числа/рода; для amod словарная проверка и исключение пересечения предиката/границы части. Отклонённые кандидаты сохранены"),
        ("Сопоставление", "TF-IDF содержательных лемм + не/нет; монотонное динамическое программирование; парные звенья 1:1, 1:2, 2:1, 1:3, 3:1, 2:2 и пропуски; техническая опора — Петников. Тройки — транзитивные группы, могут быть длиннее; прямая связь Полевой–Введенский не проверяется"),
        ("Параметры сопоставления", json.dumps(ALIGN_CONFIG) + "; слабое сходство <.35; блоки объединены через внутренний пропуск помечены bridged_gap"),
        ("Косинус", "Лексическое сходство, не вероятность правильности; фрагменты требуют филологической проверки; отсутствие соответствия не доказывает вставку/изъятие"),
        ("Отбор сдвигов речи", "Полные тройки, min_cosine>=.35, >=8 слов в каждой версии; исключены bridged_gap и partial_anchor_coverage"),
        ("Ограничения", "Черновые электронные источники, вычитка по изданию не завершена; версии/эпоха/редактура и адресация смешаны; каузальный эффект возраста не установлен"),
        ("ИИ", "Код, эвристики, графики и начальные формулировки подготовлены с ИИ; автоматические результаты не являются ручной верификацией"),
        ("Версии пакетов", json.dumps(versions, ensure_ascii=False)),
    ], columns=["параметр", "описание"])
    tables = {
        "Описание": methods,
        "Тексты": measurements["features"].merge(corpus[["text_id", "source_url", "source_edition", "edition_verified_against_scan", "sha256"]], on="text_id"),
        "Части речи": measurements["pos"], "POS-сочетания": measurements["ngrams"],
        "Пунктуация": measurements["punctuation"], "Порядок слов": order_tables,
        "Примеры порядка": measurements["order"], "Сопоставления": alignment,
        "Парные связи": pairs, "Реплики": measurements["speech"],
        "Проверка кавычек": measurements["speech_warnings"], "Очистка": cleaning,
    }
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, table in tables.items():
            # Treat source text as text, never as spreadsheet formulas.
            safe = table.copy()
            for column in safe.select_dtypes(include="object"):
                safe[column] = safe[column].map(lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)
            safe.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cells in sheet.columns:
                header = cells[0].value or ""
                long = any(s in str(header) for s in ["text", "sentence", "context", "описание"]) or header in VERSIONS
                sheet.column_dimensions[cells[0].column_letter].width = 50 if long else min(28, max(13, len(str(header)) + 2))
                if long:
                    for cell in cells[1:]:
                        cell.alignment = Alignment(vertical="top", wrap_text=True)
                        height = min(180, max(30, 15 * math.ceil(len(str(cell.value or "")) / 48)))
                        sheet.row_dimensions[cell.row].height = max(sheet.row_dimensions[cell.row].height or 15, height)
    return output
