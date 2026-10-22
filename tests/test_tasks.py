"""Task specs and fact scoring."""

from ppw.harness import tasks


def test_key_must_be_whole_token():
    dev = tasks.TASKS["dev"]
    assert "900 requests per day" not in tasks.known_facts(
        dev, "quota 9000/day")
    assert "900 requests per day" in tasks.known_facts(dev, "quota is 900/day")
    assert "8432" not in tasks.known_facts(dev, "port 18432")
    assert "QX-7731" in tasks.known_facts(dev, "budget QX-7731.")


def test_wrong_value_detected():
    dev = tasks.TASKS["dev"]
    line = "FINAL: release date: November 15; staging port: 8432"
    assert tasks.wrong_facts(dev, line) == ["release date"]


def test_heldout_disjoint_from_dev():
    dev, held = tasks.TASKS["dev"], tasks.TASKS["heldout"]
    assert not set(dev.keys.values()) & set(held.keys.values())
    assert len(held.a_needs) == 5


def test_ordinal_suffix_still_counts():
    dev = tasks.TASKS["dev"]
    assert "November 14" in tasks.known_facts(dev, "due November 14th.")
    assert "November 14" not in tasks.known_facts(dev, "due November 145")


def test_numeric_keys_reject_lookalikes():
    held = tasks.TASKS["heldout"]
    for text in ("45 minutes", "at 2:45", "0.45 of it", "45th"):
        assert "45 seats" not in tasks.known_facts(held, text), text
    assert "45 seats" in tasks.known_facts(held, "we have 45 seats left")
    assert "Saturday 02:00" not in tasks.known_facts(held, "at 12:02:00")
    dev = tasks.TASKS["dev"]
    assert "900 requests per day" not in tasks.known_facts(dev, "900,000")
    assert "8432" not in tasks.known_facts(dev, "port 8432.5")
