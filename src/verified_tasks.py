"""Source-grounded rendered tasks for the question-and-test pilot.

The proposer supplies a restricted specification, never a target or executable
checker. The same trusted specification determines the question and answer.
These contracts verify constructed tables/charts, not arbitrary photographs.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


VERSION = "verified-tasks-v1"
SIZE = 672
DEFAULT_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
OPERATIONS = {"table": ("read", "compare", "sum"),
              "chart": ("read", "argmax", "difference")}
LABELS = (
    "Aster", "Birch", "Cedar", "Dahlia", "Elm", "Fern", "Ginger", "Hazel",
    "Iris", "Jade", "Kiwi", "Lilac", "Maple", "Nettle", "Olive", "Pine",
    "Quince", "Rose", "Sage", "Thyme", "Violet", "Willow", "Yarrow", "Zinnia",
    "Amber", "Beryl", "Coral", "Dune", "Ember", "Flint", "Garnet", "Harbor",
    "Indigo", "Jasper", "Kestrel", "Linden", "Meadow", "Nimbus", "Opal", "Pearl",
    "Quartz", "River", "Silver", "Topaz", "Umber", "Valley", "Wren", "Zephyr",
)


def _validate_scene(scene: dict) -> None:
    if not isinstance(scene, dict) or scene.get("family") not in OPERATIONS:
        raise ValueError("Unknown scene family")
    labels, values = scene.get("labels"), scene.get("values")
    if not isinstance(labels, list) or len(labels) != 6 or len(set(labels)) != 6:
        raise ValueError("Exactly six unique category labels required")
    if any(not isinstance(x, str) or not re.fullmatch(r"[A-Za-z]{1,7}", x)
           for x in labels):
        raise ValueError("Labels must be short single ASCII words")
    if len({x.casefold() for x in labels}) != 6:
        raise ValueError("Labels must remain unique after answer normalization")
    if (not isinstance(values, list) or len(values) != 6
            or any(type(x) is not int or not 10 <= x <= 99 for x in values)
            or len(set(values)) != 6):
        raise ValueError("Exactly six distinct integer values in [10,99] required")
    if scene.get("layout", "canonical") not in ("canonical", "reversed"):
        raise ValueError("Unknown rendering layout")


def make_scene(family: str, seed: int, split: str = "train",
               font_path: str | None = None) -> dict:
    """Create a JSON-serializable latent scene; split is part of its RNG key.

    ``font_path`` is accepted for the shared API but does not alter latent data.
    Pass the pinned path again to ``render``. Its file hash belongs in run metadata.
    The ``shift`` namespace also uses reversed display order, not new semantics.
    """
    if family not in OPERATIONS:
        raise ValueError(f"Unsupported family: {family!r}")
    if type(seed) is not int or not isinstance(split, str) or not split:
        raise ValueError("seed must be an integer and split a nonempty string")
    if font_path is not None and not Path(font_path).is_file():
        raise ValueError("Supplied font_path does not exist")
    digest = hashlib.sha256(json.dumps([VERSION, family, split, seed],
                                      separators=(",", ":")).encode()).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    scene = {"version": VERSION, "family": family, "seed": seed, "split": split,
             "labels": rng.sample(LABELS, 6), "values": rng.sample(range(10, 100), 6),
             "layout": "reversed" if split == "shift" else "canonical",
             "image_size": [SIZE, SIZE]}
    _validate_scene(scene)
    return scene


def render(scene: dict, font_path: str | None = None) -> Image.Image:
    """Render every source value visibly; enforce text bounds and nonoverlap.

    ``image.info['text_boxes']`` records checked boxes for CPU auditing. These
    checks catch clipping/collision, not universal human/model legibility.
    """
    _validate_scene(scene)
    path = font_path or DEFAULT_FONT
    if not Path(path).is_file():
        raise ValueError("No fixed TrueType font found; supply font_path")
    fonts = {n: ImageFont.truetype(path, n) for n in (17, 18, 20, 22, 26, 28)}
    image = Image.new("RGB", (SIZE, SIZE), "white")
    draw = ImageDraw.Draw(image)
    boxes = []

    def text(x, y, value, size=22, anchor="lt", fill="#162331"):
        value = str(value)
        box = draw.textbbox((x, y), value, font=fonts[size], anchor=anchor)
        if not (0 <= box[0] < box[2] <= SIZE and 0 <= box[1] < box[3] <= SIZE):
            raise ValueError(f"Clipped text: {value!r}")
        for other in boxes:
            old = other["bbox"]
            if max(box[0], old[0]) < min(box[2], old[2]) and max(box[1], old[1]) < min(box[3], old[3]):
                raise ValueError(f"Overlapping text: {value!r}, {other['text']!r}")
        draw.text((x, y), value, font=fonts[size], anchor=anchor, fill=fill)
        boxes.append({"text": value, "bbox": list(box)})

    order = list(range(6))
    if scene.get("layout") == "reversed":
        order.reverse()
    if scene["family"] == "table":
        text(40, 30, "Category record", 28)
        text(40, 76, "Each category has one whole-number value.", 18)
        left, right, top, row_h = 40, 632, 120, 68
        draw.rectangle((left, top, right, top + 48), fill="#dce8f2")
        for x, heading in ((70, "ID"), (165, "Category"), (512, "Value")):
            text(x, 136, heading, 20)
        for position, i in enumerate(order):
            y = top + 48 + position * row_h
            draw.rectangle((left, y, right, y + row_h),
                           fill="#f2f6f9" if position % 2 == 0 else "#ffffff")
            draw.line((left, y + row_h, right, y + row_h), fill="#a9b7c3", width=1)
            text(78, y + row_h / 2, i, 22, "mm")
            text(165, y + row_h / 2, scene["labels"][i], 26, "lm")
            text(545, y + row_h / 2, scene["values"][i], 26, "mm")
        text(40, 615, "Use the category names when asked for a category.", 17)
    else:
        text(40, 30, "Category values", 28)
        text(40, 76, "Exact values are printed above each bar.", 18)
        plot_left, plot_right, plot_top, plot_bottom = 66, 644, 142, 510
        height = plot_bottom - plot_top
        for tick in range(0, 101, 20):
            y = plot_bottom - height * tick / 100
            draw.line((plot_left, y, plot_right, y), fill="#d5dbe0", width=1)
            text(53, y, tick, 17, "rm")
        colors = ("#3f83b7", "#419a7a", "#b27b35", "#956bb0", "#ce7468", "#538e9d")
        for position, i in enumerate(order):
            cx = plot_left + (position + 0.5) * (plot_right - plot_left) / 6
            y = plot_bottom - height * scene["values"][i] / 100
            draw.rectangle((cx - 27, y, cx + 27, plot_bottom), fill=colors[position])
            text(cx, y - 9, scene["values"][i], 22, "mb")
            text(cx, 539, f"{i}: {scene['labels'][i]}", 17, "mt")
        text(40, 615, "Use the category names when asked for a category.", 17)
    image.info["text_boxes"] = boxes
    return image


def proposer_prompt(scene: dict) -> str:
    """Public selection contract, containing IDs and labels but never values."""
    _validate_scene(scene)
    mapping = ", ".join(f"{i}={label}" for i, label in enumerate(scene["labels"]))
    if scene["family"] == "table":
        instructions = ('"read": read one category value, with b=a; '
                        '"compare": name the category with the greater value, with a!=b; '
                        '"sum": add the two category values, with a!=b.')
    else:
        instructions = ('"read": read one category value, with b=a; '
                        '"argmax": name the greatest-value category among all six, with a=0 and b=0; '
                        '"difference": absolute difference between two category values, with a!=b.')
    return ("Choose a valid question specification for this image. Return ONLY one JSON object "
            'with exactly these fields: {"test":"operation","a":0,"b":0}. '
            "Both a and b must be integer category IDs from 0 through 5. "
            f"Category IDs: {mapping}. Allowed operations: {instructions} "
            "Do not include an answer, reasoning, Markdown or additional fields.")


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_key")
        result[key] = value
    return result


def compile_task(scene: dict, text_or_dict) -> dict:
    """Strictly parse a proposer specification and compile question/check target."""
    _validate_scene(scene)

    def invalid(reason):
        return {"valid": False, "reason": reason, "question": None,
                "answer": None, "spec": None}

    if isinstance(text_or_dict, str):
        try:
            spec = json.loads(text_or_dict, object_pairs_hook=_json_pairs,
                              parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))
        except (ValueError, TypeError, RecursionError):
            return invalid("invalid_json")
    else:
        spec = text_or_dict
    if not isinstance(spec, dict) or set(spec) != {"test", "a", "b"}:
        return invalid("schema")
    op, a, b = spec["test"], spec["a"], spec["b"]
    if not isinstance(op, str) or op not in OPERATIONS[scene["family"]]:
        return invalid("operation")
    if type(a) is not int or type(b) is not int or not (0 <= a < 6 and 0 <= b < 6):
        return invalid("operand")
    if op == "read" and b != a:
        return invalid("read_requires_b_equals_a")
    if op == "argmax" and (a != 0 or b != 0):
        return invalid("argmax_requires_zero_operands")
    if op in ("compare", "sum", "difference") and a == b:
        return invalid("distinct_operands_required")
    labels, values = scene["labels"], scene["values"]
    if op == "read":
        question = f"What is the value for {labels[a]}? Answer with only the integer."
        answer = str(values[a])
    elif op == "compare":
        question = (f"Which category has the greater value, {labels[a]} or {labels[b]}? "
                    "Answer with only the category name.")
        answer = labels[a if values[a] > values[b] else b]
    elif op == "sum":
        question = (f"What is the sum of the values for {labels[a]} and {labels[b]}? "
                    "Answer with only the integer.")
        answer = str(values[a] + values[b])
    elif op == "difference":
        question = (f"What is the absolute difference between the values for {labels[a]} and {labels[b]}? "
                    "Answer with only the integer.")
        answer = str(abs(values[a] - values[b]))
    else:
        question = "Which category has the greatest value? Answer with only the category name."
        answer = labels[max(range(6), key=lambda i: values[i])]
    return {"valid": True, "reason": "ok", "question": question,
            "answer": answer, "spec": {"test": op, "a": a, "b": b}}


def fixed_task(scene: dict, index: int) -> dict:
    """Deterministic comparator cycling equally over each family's three ops.

    Over 90 indices, read operands and the 30 ordered pairs are balanced.
    Argmax has no operands. Scene randomness is independent of this schedule.
    """
    _validate_scene(scene)
    if type(index) is not int or index < 0:
        raise ValueError("index must be a nonnegative integer")
    op = OPERATIONS[scene["family"]][index % 3]
    slot = index // 3
    a = slot % 6
    if op == "argmax":
        a = b = 0
    elif op == "read":
        b = a
    else:
        b = (a + 1 + (slot // 6) % 5) % 6
    return compile_task(scene, {"test": op, "a": a, "b": b})


def verify(task: dict, answer_text: str) -> bool:
    """Check a bare answer; no rationale/tag extraction or model judgment.

    Numeric answers permit leading zeros. Both types permit surrounding
    whitespace and one terminal '.', '!' or '?'. Labels are case-insensitive.
    Decimal notation, alternative lists, tags and explanations are rejected.
    """
    if not isinstance(task, dict) or task.get("valid") is not True or not isinstance(answer_text, str):
        return False
    target = task.get("answer")
    if not isinstance(target, str) or len(answer_text) > 128:
        return False
    candidate = answer_text.strip()
    if re.fullmatch(r"[0-9]+", target):
        if not re.fullmatch(r"[0-9]+[.!?]?", candidate):
            return False
        return int(candidate.rstrip(".!?")) == int(target)
    if not re.fullmatch(r"[A-Za-z]+[.!?]?", candidate):
        return False
    return candidate.rstrip(".!?").casefold() == target.casefold()
