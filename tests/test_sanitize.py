from voicepipe.text.sanitize import needs_more_ru, sanitize_for_tts


def test_sanitize_for_tts_strips_markdown():
    t = "## Title\n- item\nHere is `code` and a [link](https://x.y)\n```py\nprint(1)\n```"
    out = sanitize_for_tts(t)
    assert "Title" in out
    assert "item" in out
    assert "code" in out
    assert "link" in out
    assert "print" not in out


def test_needs_more_ru_suffixes():
    assert needs_more_ru("ну") is True
    assert needs_more_ru("и") is True
    assert needs_more_ru("потому что") is True
    assert needs_more_ru("в общем") is True


def test_needs_more_ru_short_no_punct():
    assert needs_more_ru("да") is True
    assert needs_more_ru("я думаю") is True
    assert needs_more_ru("это нормально.") is False

