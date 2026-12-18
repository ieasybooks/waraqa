"""Paired recognition and coverage measurements in the input image frame."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

from rapidfuzz.distance.Levenshtein import distance

# Fixed by the evaluator so changes to candidate normalization cannot erase transcription errors.
SKIP = {"header", "pagenum", "other", "figure_text"}
MARKS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]")
FOLD = str.maketrans("يیئکةۀأإآٱؤ۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "ىىىكههااااو01234567890123456789", "ـ")


def base_text(text):
    letters = MARKS.sub("", unicodedata.normalize("NFC", text)).translate(FOLD)
    return " ".join(re.sub(r"[^\w\s]", " ", letters).split())


def _excerpt(case, lines, order, reading, counts):
    x, y, right, bottom = case["band"]
    truth = " ".join(case["lines"])
    rows = [0] * len(case["lines"])
    inside = set()
    fragments = 0
    for index, line in enumerate(lines):
        cx, cy = line["center"]
        if x <= cx < right and y <= cy < bottom:
            inside.add(index)
            if line["width"] >= 0.6 * (right - x):
                rows[int((cy - y) * len(rows) / (bottom - y))] += 1
            else:
                fragments += 1
    ordered = set(order)
    detected = [i for i in order if i in inside] + sorted(inside - ordered)
    counts.update(
        rows=len(rows),
        empty=rows.count(0),
        single=rows.count(1),
        multiple=sum(n > 1 for n in rows),
        fragments=fragments,
    )
    prediction = " ".join(lines[i]["text"] for i in reading if i in inside)
    detected_text = " ".join(lines[i]["text"] for i in detected)
    if case.get("exclude_numbers"):
        truth, prediction, detected_text = (re.sub(r"\d+", " ", s) for s in (truth, prediction, detected_text))
    counts["detection_edits"] = distance(base_text(truth), base_text(detected_text))
    return truth, prediction


def measure(case, lines, order):
    if case["quality"] == "unscored":
        return {}
    counts = {}
    reading = [i for i in order if lines[i]["role"] not in SKIP]
    if case["quality"] == "excerpt":
        truth, prediction = _excerpt(case, lines, order, reading, counts)
    else:
        truth = case["text"]
        prediction = " ".join(lines[i]["text"] for i in reading)
        t, p = (" ".join(unicodedata.normalize("NFC", s).split()) for s in (truth, prediction))
        counts.update(strict_edits=distance(t, p), strict_chars=len(t))
        t, p = (" ".join(MARKS.sub("", s).split()) for s in (t, p))
        counts.update(unvocalized_edits=distance(t, p), unvocalized_chars=len(t))
    t, p = base_text(truth), base_text(prediction)
    expected, found = Counter(t.split()), Counter(p.split())
    counts.update(
        base_edits=distance(t, p),
        base_chars=len(t),
        missing_words=(expected - found).total(),
        extra_words=(found - expected).total(),
    )
    return counts


def _totals(views):
    counts = Counter()
    for view in views:
        counts["pages"] += 1
        counts.update(view["counts"])
        if "changed" in view:
            counts["changed_pages"] += int(view["changed"])
        for key, delta in view.get("delta", {}).items():
            counts[f"{key}_delta"] += delta
            if key.endswith("_edits"):
                counts[f"{key}_better"] += int(delta < 0)
                counts[f"{key}_worse"] += int(delta > 0)
    return dict(counts)


def _spread(values):
    return max(values) - min(values)


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        groups[tuple(record[k] for k in ("split", "work", "edition", "quality"))].append(record)
    results = []
    for (split, work, edition, quality), pages in sorted(groups.items()):
        summary = dict(split=split, work=work, edition=edition, quality=quality, **_totals(pages))
        jitter = {key: _totals(page["jitter"][key] for page in pages) for key in pages[0]["jitter"]}
        if jitter:
            summary["jitter"] = jitter
            for key in pages[0]["counts"]:
                if not key.endswith("_edits"):
                    continue
                values = [view[key] for view in (summary, *jitter.values())]
                summary[f"{key}_spread"] = _spread(values)
                summary[f"{key}_page_spread_sum"] = sum(
                    _spread([view["counts"][key] for view in (page, *page["jitter"].values())]) for page in pages
                )
                if "delta" in pages[0]:
                    deltas = [view[f"{key}_delta"] for view in (summary, *jitter.values())]
                    summary[f"{key}_consistent"] = max(deltas) < 0 or min(deltas) > 0 or not any(deltas)
        results.append(summary)
    return results
