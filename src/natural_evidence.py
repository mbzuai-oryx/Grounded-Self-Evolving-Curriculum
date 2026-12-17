"""Positive existential queries over fallible, incomplete detection facts.

Support is conditional on true categories/localization and distinct real objects;
neither a box score nor this executor establishes those assumptions. Pairwise
strictly separated subject boxes are a conservative distinctness rule, not an
ontology or detector-truth guarantee. Missing support means UNKNOWN, never false.
No absence, exact/upper count, uniqueness, arbitrary language judgment, training
loss, or reward is implemented. All witnesses survive addition of admitted facts.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from itertools import combinations
import json
import math


def _label(value):
    if (not isinstance(value, str) or not value or not value.isprintable()
            or " ".join(value.split()) != value):
        raise ValueError("category must be a nonempty canonical whitespace-normalized string")
    return value


def _vocabulary(values):
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError("vocabulary must be a fixed sequence of category strings")
    result = tuple(_label(value) for value in values)
    if not result or len(set(result)) != len(result):
        raise ValueError("vocabulary must be nonempty and unique")
    return result


def _number(value, name, lower=0.0, upper=1.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not lower <= value <= upper or not math.isfinite(value):
        raise ValueError(f"{name} outside finite [{lower}, {upper}]")
    return float(value)


@dataclass(frozen=True)
class Query:
    min_instances: int = 1
    region: str = "any"
    relation: str | None = None
    anchor_category: str | None = None

    def __post_init__(self):
        if type(self.min_instances) is not int or self.min_instances not in (1, 2, 3):
            raise ValueError("only positive minimum counts 1, 2, 3 are supported")
        if self.region not in ("any", "upper", "lower"):
            raise ValueError("unsupported image region")
        if self.relation not in (None, "entirely_left_of", "entirely_above"):
            raise ValueError("unsupported relation")
        if self.relation is None:
            if self.anchor_category is not None:
                raise ValueError("anchor requires a relation")
        else:
            _label(self.anchor_category)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping) or set(value) - {f.name for f in fields(cls)}:
            raise ValueError("query contains unsupported fields")
        return cls(**value)


def _query_vocabulary(query, vocabulary):
    if not isinstance(query, Query):
        raise ValueError("query must be a validated Query")
    vocab = _vocabulary(vocabulary)
    if query.anchor_category is not None and query.anchor_category not in vocab:
        raise ValueError("anchor category is outside the fixed vocabulary")
    return vocab


def question(query, vocabulary):
    """Compile the full multiple-valid-answer meaning, including a common anchor."""
    vocab = _query_vocabulary(query, vocabulary)
    noun = "instance" if query.min_instances == 1 else "instances"
    text = f"Name one object category with at least {query.min_instances} distinct visible {noun}"
    if query.region != "any":
        text += f" entirely within the {query.region} image half"
    if query.relation is not None:
        relation = "to the image-left of" if query.relation == "entirely_left_of" else "above"
        text += f", each entirely {relation} the same visible instance of category {json.dumps(query.anchor_category)}"
        text += " in image coordinates"
    return (text + ". More than one category may be valid. Answer with one category "
            "from this fixed vocabulary: " + json.dumps(list(vocab), ensure_ascii=False) + ".")


@dataclass(frozen=True)
class Witness:
    subject_ids: tuple
    anchor_id: str | int | None = None


def _id_key(value):
    return type(value).__name__, str(value)


def _detections(values, vocab, threshold, max_detections):
    if type(max_detections) is not int or max_detections < 1:
        raise ValueError("max_detections must be a positive explicit integer cap")
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError("detections must be a sequence")
    if len(values) > max_detections:
        raise ValueError("detection cap exceeded; no subset was silently selected")
    admitted, seen = [], set()
    for value in values:
        if not isinstance(value, Mapping) or set(value) != {"id", "label", "box", "score"}:
            raise ValueError("detection requires exactly id, label, box, score")
        identity = value["id"]
        if type(identity) not in (str, int) or identity == "":
            raise ValueError("detection id must be a nonempty string or integer")
        key = _id_key(identity)
        if key in seen:
            raise ValueError("duplicate detection id")
        seen.add(key)
        if _label(value["label"]) not in vocab:
            raise ValueError("detection label is outside the fixed vocabulary")
        box = value["box"]
        if isinstance(box, (str, bytes)) or not isinstance(box, Sequence) or len(box) != 4:
            raise ValueError("box must contain normalized xyxy coordinates")
        box = tuple(_number(x, "box coordinate") for x in box)
        if not (box[0] < box[2] and box[1] < box[3]):
            raise ValueError("box must have strictly positive width and height")
        score = _number(value["score"], "score")
        if score >= threshold:
            admitted.append({"id": identity, "label": value["label"], "box": box})
    return sorted(admitted, key=lambda d: _id_key(d["id"]))


def _region(box, region, margin):
    return (region == "any" or (region == "upper" and box[3] < 0.5 - margin)
            or (region == "lower" and box[1] > 0.5 + margin))


def _separated(a, b, margin):
    return (a[2] + margin < b[0] or b[2] + margin < a[0]
            or a[3] + margin < b[1] or b[3] + margin < a[1])


def _relation(subject, anchor, relation, margin):
    axis = 0 if relation == "entirely_left_of" else 1
    return subject[axis + 2] + margin < anchor[axis]


def certificates(query, detections, vocabulary, *, threshold, margin, max_detections):
    """Return supported category -> every Witness; omitted categories are UNKNOWN.

    Coordinates are normalized xyxy. Score admission uses >= threshold. Geometric
    inequalities are strict, with margin in normalized image units: a boundary
    equality supplies no witness. Region applies to every subject, not the anchor.
    The same margin separates distinct subjects and subject/anchor relations.
    All raw inputs are validated (even below-threshold facts); exceeding the raw
    detection cap raises. The caller must freeze threshold, margin and cap.
    Monotonicity concerns adding facts within this cap with unchanged parameters,
    not replacing detections, changing scores, or regenerating them using NMS.
    """
    vocab = _query_vocabulary(query, vocabulary)
    threshold = _number(threshold, "threshold")
    margin = _number(margin, "margin", upper=0.5)
    if margin == 0.5:
        raise ValueError("margin must be strictly below half the image")
    facts = _detections(detections, vocab, threshold, max_detections)
    anchors = [d for d in facts if d["label"] == query.anchor_category]
    result = {}
    for label in vocab:
        subjects = [d for d in facts if d["label"] == label
                    and _region(d["box"], query.region, margin)]
        witnesses = []
        for group in combinations(subjects, query.min_instances):
            if not all(_separated(a["box"], b["box"], margin) for a, b in combinations(group, 2)):
                continue
            ids = tuple(d["id"] for d in group)
            if query.relation is None:
                witnesses.append(Witness(ids))
            else:
                for anchor in anchors:
                    if all(_id_key(d["id"]) != _id_key(anchor["id"])
                           and _relation(d["box"], anchor["box"], query.relation, margin)
                           for d in group):
                        witnesses.append(Witness(ids, anchor["id"]))
        if witnesses:
            result[label] = tuple(witnesses)
    return result


def answer_status(answer, support):
    """Exact category lookup only: no alias repair, negative verdict, or score."""
    return "SUPPORTED" if isinstance(answer, str) and bool(support.get(answer)) else "UNKNOWN"


def self_check():
    vocab = ("cat", "person", "dog")
    opts = dict(threshold=0.5, margin=0.0, max_detections=20)
    def detection(identity, label, box, score=0.9):
        return dict(id=identity, label=label, box=box, score=score)
    def check(query, values, **overrides):
        return certificates(query, values, vocab, **(opts | overrides))
    def rejects(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("malformed/unsupported input was accepted")
    facts = [detection("c1", "cat", (0.05, 0.1, 0.15, 0.2)),
             detection("c2", "cat", (0.25, 0.1, 0.35, 0.2)),
             detection("p", "person", (0.6, 0.6, 0.7, 0.9))]
    query = Query(2, "upper", "entirely_left_of", "person")
    before = check(query, facts)
    assert before == {"cat": (Witness(("c1", "c2"), "p"),)}
    opposite = detection("c3", "cat", (0.8, 0.1, 0.9, 0.2))
    assert check(query, facts + [opposite]) == before
    assert answer_status("cat", before) == "SUPPORTED"
    assert answer_status("dog", before) == answer_status("Cat", before) == "UNKNOWN"
    duplicate = detection("duplicate", "cat", facts[0]["box"])
    assert not check(Query(2), [facts[0], duplicate])
    assert not check(Query(region="upper"), [detection("edge", "cat", (0.1, 0.2, 0.2, 0.5))])
    assert not check(Query(relation="entirely_left_of", anchor_category="person"),
                     [detection("edge", "cat", (0.1, 0.1, 0.6, 0.2)), facts[2]])
    assert not check(Query(2), [facts[0], detection("touch", "cat", (0.15, 0.1, 0.2, 0.2))])
    assert "same visible instance" in question(query, vocab)
    assert question(query, vocab) == question(Query.from_dict(query.__dict__), vocab)
    # Exhaust all subsets and single-fact additions: support AND witnesses persist.
    pool = facts + [opposite, duplicate]
    queries = [Query(k, region, relation, "person" if relation else None)
               for k in (1, 2, 3) for region in ("any", "upper", "lower")
               for relation in (None, "entirely_left_of", "entirely_above")]
    monotonic_checks = 0
    for q in queries:
        for mask in range(1 << len(pool)):
            subset = [d for i, d in enumerate(pool) if mask & (1 << i)]
            small = check(q, subset)
            assert small == check(q, list(reversed(subset)))
            for i, d in enumerate(pool):
                if not mask & (1 << i):
                    large = check(q, subset + [d])
                    assert all(set(w) <= set(large.get(a, ())) for a, w in small.items())
                    monotonic_checks += 1
    malformed = [dict(min_instances=0), dict(min_instances=True), dict(exact_count=2),
                 dict(negation=True), dict(relation="not_left_of", anchor_category="person")]
    for raw in malformed:
        rejects(lambda raw=raw: Query.from_dict(raw))
    rejects(lambda: check(Query(), facts, max_detections=2))
    rejects(lambda: check(Query(), facts + [facts[0]]))
    rejects(lambda: check(Query(), facts, threshold=float("nan")))
    rejects(lambda: check(Query(), facts, margin=-0.01))
    rejects(lambda: check(Query(), facts, threshold=10 ** 1000))
    rejects(lambda: check(Query(), [detection("bad", "cat", (0, 0, 0, 1))]))
    rejects(lambda: check(Query(), [detection("bad", "cat", (0, 0, 1, 1), float("inf"))]))
    rejects(lambda: check(Query(), [detection("bad", "horse", (0, 0, 1, 1))]))
    return dict(status="PASS", monotonic_additions_checked=monotonic_checks,
                query_variants=len(queries), semantic_precision="not measured",
                training_or_gpu_calls=0)


@dataclass(frozen=True)
class ConjunctionQuery:
    """One subject satisfies a horizontal AND a vertical anchor relation.

    The answer category differs from both anchor categories. Anchors may
    coincide; no relation or separation is imposed between the anchors.
    """

    horizontal_anchor_category: str
    vertical_anchor_category: str
    horizontal_relation: str = "entirely_left_of"
    vertical_relation: str = "entirely_above"

    def __post_init__(self):
        _label(self.horizontal_anchor_category)
        _label(self.vertical_anchor_category)
        if self.horizontal_relation not in ("entirely_left_of", "entirely_right_of"):
            raise ValueError("unsupported horizontal conjunction relation")
        if self.vertical_relation not in ("entirely_above", "entirely_below"):
            raise ValueError("unsupported vertical conjunction relation")

    @classmethod
    def from_dict(cls, value):
        if (not isinstance(value, Mapping) or set(value) - {f.name for f in fields(cls)}
                or not {"horizontal_anchor_category", "vertical_anchor_category"} <= set(value)):
            raise ValueError("conjunction requires both anchor categories and only declared fields")
        return cls(**value)


@dataclass(frozen=True)
class ConjunctionWitness:
    subject_id: str | int
    horizontal_anchor_id: str | int
    vertical_anchor_id: str | int

    def __post_init__(self):
        identities = (self.subject_id, self.horizontal_anchor_id, self.vertical_anchor_id)
        if any(type(value) not in (str, int) or value == "" for value in identities):
            raise ValueError("conjunction witness requires nonempty string or integer fact IDs")
        if any(_id_key(self.subject_id) == _id_key(value) for value in identities[1:]):
            raise ValueError("subject and anchor fact IDs must differ")


def _conjunction_vocabulary(query, vocabulary):
    if not isinstance(query, ConjunctionQuery):
        raise ValueError("query must be a validated ConjunctionQuery")
    vocab = _vocabulary(vocabulary)
    if query.horizontal_anchor_category not in vocab or query.vertical_anchor_category not in vocab:
        raise ValueError("conjunction anchor category is outside the fixed vocabulary")
    return vocab


def conjunction_query_key(query):
    """A lossless, image-independent key; labels are not normalized or aliased."""
    if not isinstance(query, ConjunctionQuery):
        raise ValueError("query must be a validated ConjunctionQuery")
    return "conjunction-v1:" + json.dumps(
        [query.horizontal_anchor_category, query.vertical_anchor_category,
         query.horizontal_relation, query.vertical_relation],
        ensure_ascii=False, separators=(",", ":"))


def conjunction_question(query, vocabulary):
    vocab = _conjunction_vocabulary(query, vocabulary)
    horizontal = json.dumps(query.horizontal_anchor_category, ensure_ascii=False)
    vertical = json.dumps(query.vertical_anchor_category, ensure_ascii=False)
    hword = "to the image-left of" if query.horizontal_relation == "entirely_left_of" else "to the image-right of"
    vword = "above" if query.vertical_relation == "entirely_above" else "below"
    return (f"Name one object category different from both {horizontal} and {vertical}, "
            f"with a visible instance that is entirely {hword} a visible "
            f"instance of category {horizontal} and entirely {vword} a visible instance of "
            f"category {vertical}, in image coordinates. The same subject instance must "
            "satisfy both conditions. The two anchor instances may be the same object. "
            "More than one category may be valid. Answer with only one category name "
            "from this fixed vocabulary: " + json.dumps(list(vocab), ensure_ascii=False) + ".")


def _conjunction_inputs(detections, vocabulary, threshold, margin, max_detections):
    vocab = _vocabulary(vocabulary)
    threshold = _number(threshold, "threshold")
    margin = _number(margin, "margin", upper=0.5)
    if margin == 0.5:
        raise ValueError("margin must be strictly below half the image")
    return vocab, _detections(detections, vocab, threshold, max_detections), margin


def _conjunction_relation(subject, anchor, relation, margin):
    if relation == "entirely_left_of":
        return subject[2] + margin < anchor[0]
    if relation == "entirely_right_of":
        return anchor[2] + margin < subject[0]
    if relation == "entirely_above":
        return subject[3] + margin < anchor[1]
    if relation == "entirely_below":
        return anchor[3] + margin < subject[1]
    raise ValueError("unsupported conjunction relation")


def _conjunction_support(query, facts, vocab, margin, omitted_clause=None):
    # A deleted edge removes only its relation, not its anchor class predicate.
    # These metadata-only ablations never imply a negative semantic verdict.
    if omitted_clause not in (None, "horizontal", "vertical"):
        raise ValueError("unknown conjunction clause")
    horizontal_anchors = [d for d in facts if d["label"] == query.horizontal_anchor_category]
    vertical_anchors = [d for d in facts if d["label"] == query.vertical_anchor_category]
    result = {}
    for label in vocab:
        if label in (query.horizontal_anchor_category, query.vertical_anchor_category):
            continue
        witnesses = []
        for subject in facts:
            if subject["label"] != label:
                continue
            for horizontal in horizontal_anchors:
                if omitted_clause != "horizontal" and not _conjunction_relation(
                        subject["box"], horizontal["box"], query.horizontal_relation, margin):
                    continue
                for vertical in vertical_anchors:
                    if omitted_clause == "vertical" or _conjunction_relation(
                            subject["box"], vertical["box"], query.vertical_relation, margin):
                        witnesses.append(ConjunctionWitness(
                            subject["id"], horizontal["id"], vertical["id"]))
        if witnesses:
            result[label] = tuple(witnesses)
    return result


def conjunction_certificates(query, detections, vocabulary, *, threshold, margin,
                             max_detections):
    """All positive category certificates, conditional on detector premises.

    Both strict inequalities use the same subject. Its category excludes both
    anchor categories. Under the exclusive-category premise this also excludes
    subject/anchor identity. Anchors may coincide or overlap; there is no
    nonedge separation, distinct-anchor requirement, or hidden truncation.
    Unsupported categories remain UNKNOWN, including when no query is supported.
    The caller freezes the vocabulary, threshold, margin and explicit raw cap.
    """
    _conjunction_vocabulary(query, vocabulary)
    vocab, facts, margin = _conjunction_inputs(
        detections, vocabulary, threshold, margin, max_detections)
    return _conjunction_support(query, facts, vocab, margin)


def conjunction_clause_deletion_support(query, detections, vocabulary, *, threshold,
                                       margin, max_detections):
    """Metadata-only answer sets after literal deletion of either relation."""
    _conjunction_vocabulary(query, vocabulary)
    vocab, facts, margin = _conjunction_inputs(
        detections, vocabulary, threshold, margin, max_detections)
    return {"without_" + clause: list(_conjunction_support(query, facts, vocab, margin, clause))
            for clause in ("horizontal", "vertical")}


def enumerate_conjunction_queries(detections, vocabulary, *, threshold, margin,
                                 max_detections, direction_pairs=None,
                                 include_clause_diagnostics=False):
    """JSON-ready complete supported-query population with full answer witnesses.

    Default directions are left/above. The caller can explicitly freeze any
    nonempty subset of the four horizontal/vertical direction pairs. Query rows
    sort by UTF-8 (directions, anchor categories); answers follow the caller's
    fixed vocabulary; witnesses sort by the existing typed fact IDs.
    Empty support produces no row, never a false answer. All raw detections are
    validated before threshold admission, including when the result is empty.
    """
    if type(include_clause_diagnostics) is not bool:
        raise ValueError("include_clause_diagnostics must be a boolean")
    if direction_pairs is None:
        direction_pairs = (("entirely_left_of", "entirely_above"),)
    if (isinstance(direction_pairs, (str, bytes)) or not isinstance(direction_pairs, Sequence)
            or not direction_pairs):
        raise ValueError("direction_pairs must be a nonempty sequence")
    directions = []
    for pair in direction_pairs:
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError("each direction pair requires a horizontal and vertical relation")
        ConjunctionQuery("anchor", "anchor", pair[0], pair[1])
        directions.append(tuple(pair))
    if len(set(directions)) != len(directions):
        raise ValueError("direction pairs must be unique")
    vocab, facts, margin = _conjunction_inputs(
        detections, vocabulary, threshold, margin, max_detections)
    supported_queries = set()
    for hrelation, vrelation in directions:
        for subject in facts:
            horizontal = [d for d in facts if d["label"] != subject["label"] and
                          _conjunction_relation(subject["box"], d["box"], hrelation, margin)]
            vertical = [d for d in facts if d["label"] != subject["label"] and
                        _conjunction_relation(subject["box"], d["box"], vrelation, margin)]
            supported_queries.update((hrelation, vrelation, y["label"], z["label"])
                                     for y in horizontal for z in vertical)
    rows = []
    for hrelation, vrelation, horizontal, vertical in sorted(
            supported_queries, key=lambda values: tuple(s.encode("utf-8") for s in values)):
        query = ConjunctionQuery(horizontal, vertical, hrelation, vrelation)
        support = _conjunction_support(query, facts, vocab, margin)
        row = dict(query_key=conjunction_query_key(query),
                   query=dict(horizontal_anchor_category=horizontal, vertical_anchor_category=vertical,
                              horizontal_relation=hrelation, vertical_relation=vrelation),
                   question=conjunction_question(query, vocab), answers=list(support),
                   certificates={label: [dict(subject_id=w.subject_id,
                                              horizontal_anchor_id=w.horizontal_anchor_id,
                                              vertical_anchor_id=w.vertical_anchor_id) for w in witnesses]
                                 for label, witnesses in support.items()})
        if include_clause_diagnostics:
            row["clause_deletion_support"] = {
                "without_" + clause: list(_conjunction_support(query, facts, vocab, margin, clause))
                for clause in ("horizontal", "vertical")}
        rows.append(row)
    return rows


def conjunction_self_check():
    """Finite logical fixtures; these do not measure detector semantic accuracy."""
    vocab = ("cat", "dog", "person")
    opts = dict(threshold=0.5, margin=0.0, max_detections=100)
    def detection(identity, label, box, score=0.9):
        return dict(id=identity, label=label, box=box, score=score)
    def check(query, values, **overrides):
        return conjunction_certificates(query, values, vocab, **(opts | overrides))
    negative_cases = 0
    def rejects(fn):
        nonlocal negative_cases
        try:
            fn()
        except ValueError:
            negative_cases += 1
            return
        raise AssertionError("malformed conjunction input was accepted")
    query = ConjunctionQuery("person", "person")
    subject = detection("c", "cat", (0.05, 0.05, 0.15, 0.15))
    anchor = detection("p", "person", (0.5, 0.5, 0.8, 0.8))
    assert check(query, [subject, anchor]) == {"cat": (ConjunctionWitness("c", "p", "p"),)}
    assert not check(ConjunctionQuery("cat", "person"), [subject, anchor])
    # Different subjects satisfying the separate clauses cannot be joined.
    split_subjects = [detection("c1", "cat", (0.05, 0.7, 0.15, 0.8)),
                      detection("c2", "cat", (0.7, 0.05, 0.8, 0.15)), anchor]
    assert not check(query, split_subjects)
    # Distinct overlapping anchors are legitimate, with no nonedge gap test.
    dog_anchor = detection("d", "dog", (0.55, 0.55, 0.85, 0.85))
    assert check(ConjunctionQuery("person", "dog"), [subject, anchor, dog_anchor]) == {
        "cat": (ConjunctionWitness("c", "p", "d"),)}
    # Equal/borderline coordinates fail strict margins; the score cutoff is inclusive.
    borderline = detection("b", "cat", (0.1, 0.1, 0.4, 0.4), score=0.5)
    assert not check(query, [borderline, anchor], margin=0.1)
    assert check(query, [borderline, anchor], margin=0.09)
    assert not check(query, [dict(borderline, score=0.499), anchor])
    reverse_subject = detection("r", "cat", (0.6, 0.6, 0.8, 0.8))
    reverse_anchor = detection("a", "person", (0.1, 0.1, 0.5, 0.5))
    reverse_query = ConjunctionQuery("person", "person", "entirely_right_of", "entirely_below")
    assert not check(reverse_query, [reverse_subject, reverse_anchor], margin=0.1)
    assert check(reverse_query, [reverse_subject, reverse_anchor], margin=0.09)
    # Every subject/anchor tuple survives; there is no one-witness or per-class cap.
    many = [detection("c" + str(i), "cat", subject["box"]) for i in range(3)] + [
        detection("p" + str(i), "person", anchor["box"]) for i in range(4)]
    assert len(check(query, many)["cat"]) == 3 * 4 * 4
    direct_rows = enumerate_conjunction_queries(many, vocab, **opts, include_clause_diagnostics=True)
    assert len(direct_rows) == 1 and len(direct_rows[0]["certificates"]["cat"]) == 48
    assert direct_rows == enumerate_conjunction_queries(list(reversed(many)), vocab, **opts,
                                                        include_clause_diagnostics=True)
    assert ConjunctionQuery.from_dict(query.__dict__) == query
    assert conjunction_query_key(query) != conjunction_query_key(ConjunctionQuery("person", "dog"))
    assert "same subject instance" in conjunction_question(query, vocab)
    pool = [subject, anchor, dog_anchor, detection(7, "dog", (0.0, 0.0, 0.1, 0.1)),
            detection(8, "person", (0.7, 0.7, 0.9, 0.9))]
    assert set(check(query, pool)) == {"cat", "dog"}
    directions = tuple((h, v) for h in ("entirely_left_of", "entirely_right_of")
                       for v in ("entirely_above", "entirely_below"))
    reflected_checks = 0
    flip = dict(entirely_left_of="entirely_right_of", entirely_right_of="entirely_left_of",
                entirely_above="entirely_below", entirely_below="entirely_above")
    for horizontal, vertical in directions:
        for left in vocab:
            for above in vocab:
                q = ConjunctionQuery(left, above, horizontal, vertical)
                before = check(q, pool)
                for axis in (0, 1):
                    reflected = []
                    for fact in pool:
                        box = list(fact["box"])
                        box[axis], box[axis + 2] = 1 - box[axis + 2], 1 - box[axis]
                        reflected.append(dict(fact, box=box))
                    transformed = ConjunctionQuery(left, above,
                        flip[horizontal] if axis == 0 else horizontal,
                        flip[vertical] if axis == 1 else vertical)
                    assert check(transformed, reflected) == before
                    reflected_checks += 1
    all_rows = enumerate_conjunction_queries(pool, vocab, **opts, direction_pairs=directions)
    assert all_rows == enumerate_conjunction_queries(
        pool, vocab, **opts, direction_pairs=tuple(reversed(directions)))
    for row in all_rows:
        expected = check(ConjunctionQuery.from_dict(row["query"]), pool)
        assert row["answers"] == list(expected)
        assert row["certificates"] == {a: [dict(w.__dict__) for w in witnesses]
                                       for a, witnesses in expected.items()}
    monotonic_checks = 0
    for left in vocab:
        for above in vocab:
            q = ConjunctionQuery(left, above)
            for mask in range(1 << len(pool)):
                subset = [d for i, d in enumerate(pool) if mask & (1 << i)]
                before = check(q, subset)
                assert before == check(q, list(reversed(subset)))
                deleted = conjunction_clause_deletion_support(q, subset, vocab, **opts)
                assert set(before) <= set(deleted["without_horizontal"]) & set(deleted["without_vertical"])
                for i, value in enumerate(pool):
                    if mask & (1 << i):
                        continue
                    after = check(q, subset + [value])
                    assert all(set(w) <= set(after.get(a, ())) for a, w in before.items())
                    monotonic_checks += 1
    for raw in ({}, {"horizontal_anchor_category": "cat"},
                dict(query.__dict__, negation=True), dict(query.__dict__, vertical_anchor_category=""),
                dict(query.__dict__, horizontal_relation="entirely_above")):
        rejects(lambda raw=raw: ConjunctionQuery.from_dict(raw))
    rejects(lambda: check(Query(), pool))
    rejects(lambda: ConjunctionWitness(True, "a", "b"))
    rejects(lambda: ConjunctionWitness("a", "a", "b"))
    rejects(lambda: check(ConjunctionQuery("horse", "cat"), pool))
    rejects(lambda: check(query, pool, max_detections=4))
    rejects(lambda: check(query, pool + [subject]))
    rejects(lambda: check(query, pool, threshold=float("nan")))
    rejects(lambda: check(query, pool, margin=-0.01))
    rejects(lambda: check(query, pool, margin=0.5))
    rejects(lambda: check(query, [detection("bad", "cat", (0, 0, 0, 1), 0.0)]))
    rejects(lambda: enumerate_conjunction_queries([], vocab, **opts, include_clause_diagnostics=1))
    rejects(lambda: enumerate_conjunction_queries([], vocab, **opts, direction_pairs=[]))
    rejects(lambda: enumerate_conjunction_queries([], vocab, **opts,
                                                   direction_pairs=[("entirely_above", "entirely_left_of")]))
    rejects(lambda: enumerate_conjunction_queries([], vocab, **opts,
                                                   direction_pairs=[("entirely_left_of", "entirely_above")] * 2))
    assert enumerate_conjunction_queries([], vocab, **opts) == []
    assert answer_status("dog", check(query, [subject, anchor])) == "UNKNOWN"
    return dict(status="PASS", monotonic_additions_checked=monotonic_checks,
                query_variants=len(vocab) ** 2, negative_validation_cases=negative_cases,
                reflection_equivariance_checks=reflected_checks,
                exhaustive_witness_fixture=48, semantic_precision="not measured",
                training_or_gpu_calls=0)


# ---------------------------------------------------------------------------
# Curriculum v2 families: exact separated-instance counts and relative depth.
#
# Both differ from the existential families above in one respect that the
# caller must keep explicit: their support is NOT monotone under fact
# addition.  A detection the detector missed changes a count and can break a
# depth ordering, so each family's error rate is measured separately against
# COCO annotations (src/component_error.py) before it teaches anything.
# Missing support is still UNKNOWN, never a negative verdict.
# ---------------------------------------------------------------------------

COUNT_ANSWERS = ("1", "2", "3", "4")


@dataclass(frozen=True)
class CountQuery:
    category: str

    def __post_init__(self):
        _label(self.category)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping) or set(value) != {"category"}:
            raise ValueError("count query requires exactly a category")
        return cls(**value)


@dataclass(frozen=True)
class CountWitness:
    subject_ids: tuple

    def __post_init__(self):
        if (not isinstance(self.subject_ids, tuple) or not self.subject_ids
                or any(type(v) not in (str, int) or v == "" for v in self.subject_ids)
                or len({_id_key(v) for v in self.subject_ids}) != len(self.subject_ids)):
            raise ValueError("count witness requires distinct nonempty fact IDs")


def count_query_key(query):
    if not isinstance(query, CountQuery):
        raise ValueError("query must be a validated CountQuery")
    return "count-v1:" + json.dumps([query.category], ensure_ascii=False, separators=(",", ":"))


def count_question(query, vocabulary):
    vocab = _vocabulary(vocabulary)
    if query.category not in vocab:
        raise ValueError("count category is outside the fixed vocabulary")
    category = json.dumps(query.category, ensure_ascii=False)
    return (f"How many visible instances of category {category} are in the image? "
            f"Answer with a single digit from 1 to {len(COUNT_ANSWERS)}.")


def count_certificates(query, detections, vocabulary, *, threshold, margin, max_detections):
    """Exact count of admitted, pairwise strictly separated instances, or UNKNOWN.

    Overlapping admitted boxes of the category could be one object or several,
    so the count is UNKNOWN; zero instances and counts above the digit range are
    UNKNOWN too.  The result maps the digit string to one witness naming every
    counted instance.  The caller freezes threshold, margin and the raw cap; a
    stricter score threshold than the relational families is expected.
    """
    if not isinstance(query, CountQuery):
        raise ValueError("query must be a validated CountQuery")
    vocab = _vocabulary(vocabulary)
    if query.category not in vocab:
        raise ValueError("count category is outside the fixed vocabulary")
    threshold = _number(threshold, "threshold")
    margin = _number(margin, "margin", upper=0.5)
    if margin == 0.5:
        raise ValueError("margin must be strictly below half the image")
    facts = [d for d in _detections(detections, vocab, threshold, max_detections)
             if d["label"] == query.category]
    if not facts or len(facts) > len(COUNT_ANSWERS):
        return {}
    if not all(_separated(a["box"], b["box"], margin) for a, b in combinations(facts, 2)):
        return {}
    return {str(len(facts)): (CountWitness(tuple(d["id"] for d in facts)),)}


def enumerate_count_queries(detections, vocabulary, *, threshold, margin, max_detections):
    """JSON-ready supported count questions, one per category with exact support."""
    vocab = _vocabulary(vocabulary)
    rows = []
    for category in vocab:
        query = CountQuery(category)
        support = count_certificates(query, detections, vocab, threshold=threshold,
                                     margin=margin, max_detections=max_detections)
        if not support:
            continue
        rows.append(dict(query_key=count_query_key(query), query=dict(category=category),
                         question=count_question(query, vocab), answers=list(support),
                         certificates={digit: [dict(subject_ids=list(w.subject_ids)) for w in witnesses]
                                       for digit, witnesses in support.items()},
                         answer_vocabulary=list(COUNT_ANSWERS)))
    return rows


@dataclass(frozen=True)
class DepthQuery:
    first_category: str
    second_category: str

    def __post_init__(self):
        _label(self.first_category)
        _label(self.second_category)
        if self.first_category >= self.second_category:
            raise ValueError("depth query categories must be distinct and in sorted order")

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping) or set(value) != {"first_category", "second_category"}:
            raise ValueError("depth query requires exactly two categories")
        return cls(**value)


@dataclass(frozen=True)
class DepthWitness:
    near_id: str | int
    far_id: str | int

    def __post_init__(self):
        if any(type(v) not in (str, int) or v == "" for v in (self.near_id, self.far_id)):
            raise ValueError("depth witness requires nonempty fact IDs")
        if _id_key(self.near_id) == _id_key(self.far_id):
            raise ValueError("near and far facts must differ")


def depth_query_key(query):
    if not isinstance(query, DepthQuery):
        raise ValueError("query must be a validated DepthQuery")
    return "depth-v1:" + json.dumps([query.first_category, query.second_category],
                                    ensure_ascii=False, separators=(",", ":"))


def depth_question(query, vocabulary):
    vocab = _vocabulary(vocabulary)
    if query.first_category not in vocab or query.second_category not in vocab:
        raise ValueError("depth category is outside the fixed vocabulary")
    first = json.dumps(query.first_category, ensure_ascii=False)
    second = json.dumps(query.second_category, ensure_ascii=False)
    return (f"Which category is closer to the camera: {first} or {second}? Every visible "
            f"instance of one category is closer than every visible instance of the other. "
            f"Answer with exactly one of the two category names.")


def _depths(values, facts):
    if not isinstance(values, Mapping):
        raise ValueError("depths must map fact id -> positive finite nearness")
    out = {}
    for d in facts:
        key = _id_key(d["id"])
        if d["id"] not in values:
            raise ValueError("every admitted fact requires a depth value")
        v = values[d["id"]]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError("depth value must be a positive finite number")
        out[key] = float(v)
    return out


def depth_certificates(query, detections, depths, vocabulary, *, threshold, margin,
                       max_detections, depth_ratio):
    """The category every instance of which is nearer than every instance of the other.

    ``depths`` maps fact id -> nearness (a relative inverse depth: larger is
    closer), from a frozen monocular depth component whose error is measured
    separately.  Support requires every cross-category pair to satisfy
    near/far >= depth_ratio > 1; a single violating pair leaves the question
    UNKNOWN.  Witnesses list every near/far pair.
    """
    if not isinstance(query, DepthQuery):
        raise ValueError("query must be a validated DepthQuery")
    vocab = _vocabulary(vocabulary)
    if query.first_category not in vocab or query.second_category not in vocab:
        raise ValueError("depth category is outside the fixed vocabulary")
    ratio = _number(depth_ratio, "depth_ratio", lower=1.0, upper=1e6)
    if ratio == 1.0:
        raise ValueError("depth_ratio must exceed 1")
    threshold = _number(threshold, "threshold")
    _number(margin, "margin", upper=0.5)
    facts = _detections(detections, vocab, threshold, max_detections)
    nearness = _depths(depths, facts)
    groups = {c: [d for d in facts if d["label"] == c]
              for c in (query.first_category, query.second_category)}
    if not all(groups.values()):
        return {}
    for near_category, far_category in ((query.first_category, query.second_category),
                                        (query.second_category, query.first_category)):
        pairs = [(a, b) for a in groups[near_category] for b in groups[far_category]]
        if all(nearness[_id_key(a["id"])] >= ratio * nearness[_id_key(b["id"])] for a, b in pairs):
            return {near_category: tuple(DepthWitness(a["id"], b["id"]) for a, b in pairs)}
    return {}


def enumerate_depth_queries(detections, depths, vocabulary, *, threshold, margin,
                            max_detections, depth_ratio):
    """JSON-ready supported depth questions over every present category pair."""
    vocab = _vocabulary(vocabulary)
    facts = _detections(detections, vocab, threshold, max_detections)
    present = sorted({d["label"] for d in facts})
    rows = []
    for first, second in combinations(present, 2):
        query = DepthQuery(first, second)
        support = depth_certificates(query, detections, depths, vocab, threshold=threshold,
                                     margin=margin, max_detections=max_detections,
                                     depth_ratio=depth_ratio)
        if not support:
            continue
        rows.append(dict(query_key=depth_query_key(query),
                         query=dict(first_category=first, second_category=second),
                         question=depth_question(query, vocab), answers=list(support),
                         certificates={c: [dict(near_id=w.near_id, far_id=w.far_id) for w in witnesses]
                                       for c, witnesses in support.items()},
                         answer_vocabulary=[first, second]))
    return rows


def curriculum_self_check():
    """Finite logical fixtures for the count and depth families; no detector semantics."""
    vocab = ("cat", "dog", "person")
    opts = dict(threshold=0.5, margin=0.01, max_detections=100)
    def detection(identity, label, box, score=0.9):
        return dict(id=identity, label=label, box=box, score=score)
    negative_cases = 0
    def rejects(fn):
        nonlocal negative_cases
        try:
            fn()
        except ValueError:
            negative_cases += 1
            return
        raise AssertionError("malformed curriculum input was accepted")
    cats = [detection("c1", "cat", (0.05, 0.05, 0.2, 0.2)), detection("c2", "cat", (0.3, 0.3, 0.5, 0.5))]
    dog = detection("d", "dog", (0.6, 0.6, 0.9, 0.9))
    query = CountQuery("cat")
    assert count_certificates(query, cats + [dog], vocab, **opts) == {"2": (CountWitness(("c1", "c2")),)}
    assert count_certificates(CountQuery("person"), cats + [dog], vocab, **opts) == {}
    # Overlapping instances are UNKNOWN, as is a count above the digit range.
    overlap = cats + [detection("c3", "cat", (0.1, 0.1, 0.4, 0.4))]
    assert count_certificates(query, overlap, vocab, **opts) == {}
    many = [detection(f"c{i}", "cat", (0.02 + 0.2 * i, 0.02, 0.1 + 0.2 * i, 0.1)) for i in range(5)]
    assert count_certificates(query, many, vocab, **opts) == {}
    assert count_certificates(query, many[:4], vocab, **opts) == {"4": (CountWitness(("c0", "c1", "c2", "c3")),)}
    # A below-threshold fact does not count; a fact at the threshold does.
    low = cats + [detection("c3", "cat", (0.7, 0.05, 0.9, 0.2), score=0.49)]
    assert count_certificates(query, low, vocab, **opts) == {"2": (CountWitness(("c1", "c2")),)}
    assert list(count_certificates(query, [dict(low[2], score=0.5)] + cats, vocab, **opts)) == ["3"]
    rows = enumerate_count_queries(cats + [dog], vocab, **opts)
    assert [r["query_key"] for r in rows] == ['count-v1:["cat"]', 'count-v1:["dog"]']
    assert rows[0]["answers"] == ["2"] and rows[1]["answers"] == ["1"]
    assert rows == enumerate_count_queries(list(reversed(cats + [dog])), vocab, **opts)
    assert "single digit" in rows[0]["question"] and rows[0]["answer_vocabulary"] == list(COUNT_ANSWERS)
    non_monotone = count_certificates(query, cats + [detection("c9", "cat", (0.7, 0.7, 0.8, 0.8))], vocab, **opts)
    assert list(non_monotone) == ["3"]  # adding a fact changes the answer: measured error, not monotone support
    rejects(lambda: CountQuery(""))
    rejects(lambda: CountQuery.from_dict(dict(category="cat", extra=1)))
    rejects(lambda: count_certificates(CountQuery("horse"), cats, vocab, **opts))
    rejects(lambda: count_certificates(query, cats, vocab, **(opts | dict(margin=0.5))))
    rejects(lambda: CountWitness(("a", "a")))
    depths = dict(c1=4.0, c2=3.0, d=1.0)
    dq = DepthQuery("cat", "dog")
    dopts = opts | dict(depth_ratio=1.25)
    support = depth_certificates(dq, cats + [dog], depths, vocab, **dopts)
    assert support == {"cat": (DepthWitness("c1", "d"), DepthWitness("c2", "d"))}
    assert depth_certificates(dq, cats + [dog], dict(depths, d=5.0), vocab, **dopts) == {"dog": (DepthWitness("d", "c1"), DepthWitness("d", "c2"))}
    # One cross pair inside the ratio band leaves the ordering UNKNOWN.
    assert depth_certificates(dq, cats + [dog], dict(depths, c2=1.2), vocab, **dopts) == {}
    assert depth_certificates(DepthQuery("cat", "person"), cats + [dog], depths, vocab, **dopts) == {}
    drows = enumerate_depth_queries(cats + [dog], depths, vocab, **dopts)
    assert [r["query_key"] for r in drows] == ['depth-v1:["cat","dog"]'] and drows[0]["answers"] == ["cat"]
    assert drows[0]["answer_vocabulary"] == ["cat", "dog"] and "closer to the camera" in drows[0]["question"]
    rejects(lambda: DepthQuery("dog", "cat"))
    rejects(lambda: DepthQuery("cat", "cat"))
    rejects(lambda: depth_certificates(dq, cats + [dog], dict(c1=4.0, c2=3.0), vocab, **dopts))
    rejects(lambda: depth_certificates(dq, cats + [dog], dict(depths, d=0.0), vocab, **dopts))
    rejects(lambda: depth_certificates(dq, cats + [dog], depths, vocab, **(opts | dict(depth_ratio=1.0))))
    rejects(lambda: DepthWitness("a", "a"))
    return dict(status="PASS", negative_validation_cases=negative_cases,
                monotone_support=False, semantic_precision="measured separately", training_or_gpu_calls=0)


if __name__ == "__main__":
    print(json.dumps(dict(self_check(), conjunction=conjunction_self_check(),
                          curriculum=curriculum_self_check()), sort_keys=True))
