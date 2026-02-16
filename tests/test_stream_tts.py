from voicepipe.app import _consume_complete_sentences


def test_consume_complete_sentences_basic():
    chunks, rest = _consume_complete_sentences("Hello world. How are you")
    assert chunks == ["Hello world."]
    assert rest == " How are you"


def test_consume_complete_sentences_multiple():
    chunks, rest = _consume_complete_sentences("One. Two! Three? tail")
    assert chunks == ["One.", "Two!", "Three?"]
    assert rest == " tail"


def test_consume_complete_sentences_empty():
    chunks, rest = _consume_complete_sentences("")
    assert chunks == []
    assert rest == ""

