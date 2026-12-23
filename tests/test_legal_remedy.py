"""Checks for the category remedy checker (synthetic clauses; never reported)."""
from fairaudit.verify.legal_remedy import remedy_check


def test_copy_never_passes():
    o = "we may terminate your account at any time with or without notice."
    assert remedy_check(o, o, ["Unilateral termination"])[0] is False


def test_added_remedy_passes():
    o = "we may terminate any account that has been inactive for 180 days."
    r = "we may terminate any account that has been inactive for 180 days, after giving 30 days' written notice and a valid reason."
    ok, found = remedy_check(o, r, ["Unilateral termination"])
    assert ok and found["Unilateral termination"]


def test_every_category_needs_a_remedy():
    o = "any dispute shall be resolved by binding arbitration in delaware."
    r = "any dispute may be resolved by arbitration at your option; you may also use small-claims court."
    assert remedy_check(o, r, ["Arbitration"])[0]
    assert not remedy_check(o, r, ["Arbitration", "Choice of law"])[0]
