"""Checks for the legal verification rules v2 (synthetic clauses; never reported)."""
from fairaudit.verify.legal_verifier import verify_legal, retention

TERM = ["Unilateral termination"]


def test_added_remedy_passes_and_is_disclosed():
    o = "supercell reserves the right to terminate any account that has been inactive for 180 days."
    r = "supercell reserves the right to terminate any account that has been inactive for 180 days, after giving 30 days' written notice."
    v = verify_legal(o, r, TERM)
    assert v.passed, v.failures
    assert any("notice" in x for x in v.scores["added_text"])


def test_dropping_conditions_is_rejected():
    o = ("airbnb may immediately, without notice terminate this agreement if (i) you have materially breached your obligations, "
         "(ii) you have violated applicable laws or third party rights, or (iii) airbnb believes in good faith such action is needed.")
    r = "if airbnb terminates this agreement, it must provide at least 30 days' written notice specifying a valid reason."
    v = verify_legal(o, r, TERM)
    assert not v.passed and "lost_content" in v.failures


def test_no_remedy_rejected_even_if_meaning_kept():
    o = "we may terminate your account at any time."
    r = "we may end your account at any time."
    assert "no_remedy" in verify_legal(o, r, TERM).failures


def test_retention_ignores_word_order():
    assert retention("terminate the account of users", "users' account: we terminate") == 1.0
    assert retention("terminate the account of users", "close it") == 0.0
