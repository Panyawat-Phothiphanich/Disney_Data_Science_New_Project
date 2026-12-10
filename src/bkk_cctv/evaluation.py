"""One-to-one confidence-ordered box precision/recall for optional manual labels."""

from __future__ import annotations

from collections import defaultdict


def intersection_over_union(a: dict, b: dict) -> float:
    intersection = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])) * max(
        0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    )
    area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    denominator = area_a + area_b - intersection
    return intersection / denominator if denominator > 0 else 0.0


def box_metrics(truth: list[dict], predicted: list[dict], iou_threshold: float = 0.5) -> dict:
    """Fields: image_id, mapped_class, x1/y1/x2/y2; predictions also confidence.

    Call only after applying the same road-region and confidence policy to labels
    and predictions. Images with no boxes must be part of the declared evaluation
    image set, even though they contribute no box rows.
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0,1]")
    groups = defaultdict(list)
    for i, box in enumerate(truth):
        groups[(box["image_id"], box["mapped_class"])].append((i, box))
    classes = {b["mapped_class"] for b in truth + predicted}
    counts = {c: dict(tp=0, fp=0, fn=sum(b["mapped_class"] == c for b in truth)) for c in classes}
    used = set()
    for box in sorted(predicted, key=lambda b: b["confidence"], reverse=True):
        choices = [
            (intersection_over_union(box, other), i)
            for i, other in groups[(box["image_id"], box["mapped_class"])]
            if i not in used
        ]
        best = max(choices, default=(0, None))
        tally = counts[box["mapped_class"]]
        if best[1] is not None and best[0] >= iou_threshold:
            used.add(best[1])
            tally["tp"] += 1
            tally["fn"] -= 1
        else:
            tally["fp"] += 1
    for tally in counts.values():
        tally["precision"] = tally["tp"] / (tally["tp"] + tally["fp"]) if tally["tp"] + tally["fp"] else None
        tally["recall"] = tally["tp"] / (tally["tp"] + tally["fn"]) if tally["tp"] + tally["fn"] else None
    return dict(iou_threshold=iou_threshold, classes=counts)
