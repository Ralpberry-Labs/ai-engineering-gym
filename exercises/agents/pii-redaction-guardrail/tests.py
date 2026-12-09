from aigym.harness import check


def _eq(got, want, what):
    check(got == want, f"{what}:\n  got : {got!r}\n  want: {want!r}")


def _redact(m, text):
    out = m.redact(text)
    check(isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict),
          "redact must return (text, mapping) with mapping a dict")
    return out


def test_email_and_phone(m):
    """replaces an email and a phone number with typed placeholders"""
    red, mp = _redact(m, "Contact jane.doe@acme.io or call +1 (415) 555-0132.")
    _eq(red, "Contact [EMAIL_1] or call [PHONE_1].", "redacted text")
    _eq(mp, {"[EMAIL_1]": "jane.doe@acme.io", "[PHONE_1]": "+1 (415) 555-0132"}, "mapping")


def test_repeats_share_a_placeholder(m):
    """the same value always gets the same placeholder"""
    red, mp = _redact(m, "From ana@x.org to bo@y.com, cc ana@x.org and ana@x.org.")
    _eq(red, "From [EMAIL_1] to [EMAIL_2], cc [EMAIL_1] and [EMAIL_1].", "redacted text")
    _eq(len(mp), 2, "number of placeholders")


def test_numbering_per_type(m):
    """each type counts from 1 on its own"""
    red, mp = _redact(m, "a@b.co, 212-555-0100, c@d.co, 4242-4242-4242-4242, 646.555.0199")
    _eq(red, "[EMAIL_1], [PHONE_1], [EMAIL_2], [CARD_1], [PHONE_2]", "redacted text")
    _eq(mp["[PHONE_2]"], "646.555.0199", "mapping for [PHONE_2]")


def test_cards_need_luhn(m):
    """only Luhn-valid card numbers are redacted"""
    red, mp = _redact(m, "visa 4111 1111 1111 1111, amex 378282246310005, order 4111111111111112")
    _eq(red, "visa [CARD_1], amex [CARD_2], order 4111111111111112", "redacted text")
    _eq(mp.get("[CARD_2]"), "378282246310005", "mapping for the 15-digit Amex number")


def test_api_keys(m):
    """redacts OpenAI-, GitHub- and AWS-style keys, not short look-alikes"""
    gh = "ghp_" + "a1B2c3D4e5F6g7H8i9J0" + "k1L2m3N4o5P6q7R8"
    text = f"key=sk-proj-Abc123_def456-GHI789xyz token {gh} aws AKIAIOSFODNN7EXAMPLE but sk-short stays"
    red, mp = _redact(m, text)
    _eq(red, "key=[API_KEY_1] token [API_KEY_2] aws [API_KEY_3] but sk-short stays", "redacted text")
    _eq(mp["[API_KEY_2]"], gh, "mapping for the GitHub token")


def test_ordinary_numbers_survive(m):
    """dates, versions, prices, short numbers and invalid cards are left alone"""
    text = ("Order 2026-12-09 #48213, version 3.11.4, total $1,299.00, ext 555-0199, "
            "invoice 1234 5678 9012 3456.")
    red, mp = _redact(m, text)
    _eq(red, text, "text with no PII")
    _eq(mp, {}, "mapping")


def test_phone_formats(m):
    """common phone formats are found"""
    for phone in ("415-555-0199", "+44 20 7946 0958", "(212) 555-0100", "+91 98765 43210"):
        red, mp = _redact(m, f"Call {phone} today")
        _eq(red, "Call [PHONE_1] today", f"redacting {phone!r}")


def test_restore(m):
    """restore puts values back and leaves unknown placeholders alone"""
    text = ("Hi, I'm sam@corp.dev (+1 646 555 0101). Charge 4242 4242 4242 4242 "
            "and use sk-live_0123456789abcdefghijKLMN. Again: sam@corp.dev")
    red, mp = _redact(m, text)
    check("sam@corp.dev" not in red and "4242" not in red and "sk-live" not in red,
          f"PII left in the redacted text: {red!r}")
    _eq(m.restore(red, mp), text, "restore(redact(text))")
    _eq(m.restore("Sent to [EMAIL_1]; [CARD_9] is unknown.", mp),
        "Sent to sam@corp.dev; [CARD_9] is unknown.", "restoring a model reply")
