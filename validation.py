"""Turn the text typed into the form into numbers the models can use."""
import math


def parse_inputs(fields, limits=None):
    """Convert {label: text} to a list of floats in the same order.

    `limits` is an optional {label: (min, max)} of inclusive bounds. A decimal comma ("1,5") is accepted.
    Returns (values, errors). `values` is None when any field is empty, not a finite number or out of
    range, and `errors` then lists a readable message for each problem field.
    """
    limits = limits or {}
    values, errors = [], []
    for label, text in fields.items():
        text = (text or "").strip()
        if not text:
            errors.append(f"{label}: required")
            continue
        if text.count(",") == 1 and "." not in text:
            text = text.replace(",", ".")
        try:
            number = float(text)
        except ValueError:
            errors.append(f"{label}: '{text}' is not a number")
            continue
        if not math.isfinite(number):
            errors.append(f"{label}: '{text}' is not a finite number")
            continue
        if label in limits:
            low, high = limits[label]
            if not low <= number <= high:
                errors.append(f"{label}: {text} is outside the allowed range {low:g} to {high:g}")
                continue
        values.append(number)
    if errors:
        return None, errors
    return values, []
