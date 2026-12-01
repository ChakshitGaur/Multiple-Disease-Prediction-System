"""Turn the text typed into the form into numbers the models can use."""


def parse_inputs(fields):
    """Convert {label: text} to a list of floats in the same order.

    Returns (values, errors). `values` is None when any field is empty or not a number,
    and `errors` then lists a readable message for each problem field.
    """
    values, errors = [], []
    for label, text in fields.items():
        text = (text or "").strip()
        if not text:
            errors.append(f"{label}: required")
            continue
        try:
            values.append(float(text))
        except ValueError:
            errors.append(f"{label}: '{text}' is not a number")
    if errors:
        return None, errors
    return values, []
