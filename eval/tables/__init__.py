"""The synthetic cases shared by generation and scoring."""

CASES = {
    "a-upright": {},
    "a-shifted": dict(baseline=28.5),
    "a-extra-row": dict(baseline=30),
    "a-negative": dict(angle=-3, baseline=28),
    "a-positive": dict(angle=2.5, baseline=26),
    "a-broken": dict(broken=True, baseline=28.5),
    "a-punctuation": dict(controls=["١٬٢٣٤", "٥٢", "5.2", "٥،٢", "٥,٢"]),
    "b-separate": dict(baseline=26),
    "b-merged": dict(baseline=26, merge=True),
    "b-shifted": dict(baseline=28, merge=True),
    "b-marks": dict(baseline=26, controls=["–", "−", "_", "ـ"]),
    "c-upright": {},
    "c-tight": dict(leading=14),
    "c-fragments": dict(fragments=True),
    "c-covered": dict(covered=True),
}
