from src.classifier import classify_single


def test_classify_known():
    res = classify_single("STARBUCKS 455 MAIN ST")
    assert res["category"] in ("dining", "other")
    assert 0.0 <= res["confidence"] <= 1.0
