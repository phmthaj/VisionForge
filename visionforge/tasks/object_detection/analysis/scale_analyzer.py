"""Ground-truth recall by absolute and relative object size."""

from collections import defaultdict


def analyze_scale(samples, box_gaps):
    index = {s.image_id: s for s in samples}
    result = {"absolute_pixels": defaultdict(lambda: [0, 0]),
              "relative_image_area": defaultdict(lambda: [0, 0])}
    for gap in box_gaps:
        if gap.outcome not in ("tp", "fn"):
            continue
        s = index[gap.image_id]
        area = gap.ground_truth_bbox.area
        absolute = "small" if area < 32**2 else "medium" if area <= 96**2 else "large"
        ratio = area / (s.width * s.height)
        relative = "under_1_percent" if ratio < .01 else "1_to_10_percent" if ratio <= .1 else "over_10_percent"
        for name, group in (("absolute_pixels", absolute), ("relative_image_area", relative)):
            result[name][group][0] += 1
            result[name][group][1] += gap.outcome == "tp"
    return {key: {label: {"ground_truth_count": counts[0], "true_positives": counts[1],
                          "recall": counts[1] / counts[0] if counts[0] else None}
                  for label, counts in sorted(groups.items())} for key, groups in result.items()}
