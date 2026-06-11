def clamp_int(value, fallback, minimum, maximum):
    try:
        parsed = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return fallback
    return max(minimum, min(maximum, parsed))


def format_result(prediction, probability):
    risk_label = "High Risk of Readmission" if prediction == 1 else "Low Risk of Readmission"
    return f"{risk_label} (Probability: {probability:.2%})"
