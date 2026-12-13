
"""Tests for language-feature preservation in the text cleaner."""

from preprocess import clean_text


def test_cases():

    cases = [

        # 1. English
        (
            "THE book IS here, and it is useful.",
            "the book is here, and it is useful."
        ),

        # 2. Vietnamese diacritics
        (
            "TÔI ĐANG HỌC TIẾNG VIỆT: ă â ê ô ơ ư đ ấ ằ ộ.",
            "tôi đang học tiếng việt: ă â ê ô ơ ư đ ấ ằ ộ."
        ),

        # 3. French characters
        (
            "ÉLÈVE: très intéressé, cœur, forêt, garçon, déjà.",
            "élève: très intéressé, cœur, forêt, garçon, déjà."
        ),

        # 4. Spanish characters
        (
            "¡QUÉ TAL! Mañana será fantástico; pingüino.",
            "¡qué tal! mañana será fantástico; pingüino."
        ),

        # 5. German characters
        (
            "ICH LERNE DEUTSCH: Ä Ö Ü ß. DER Hund ist groß.",
            "ich lerne deutsch: ä ö ü ß. der hund ist groß."
        ),

        # 6. Stop words from all five languages
        (
            "the is and | der die und | el la y | le et la | của là và",
            "the is and der die und el la y le et la của là và"
        ),

        # 7. Vietnamese without diacritics
        (
            "Toi dang hoc NLP",
            "toi dang hoc nlp"
        ),

        # 8. Vietnamese teencode
        (
            "Tui ko biet, mn oi! Minh dc chua?",
            "tui ko biet, mn oi! minh dc chua?"
        ),

        # 9. English abbreviations
        (
            "BTW, idk why this works :))",
            "btw, idk why this works :))"
        ),

        # 10. Code-switching
        (
            "Hôm nay I have a meeting với équipe.",
            "hôm nay i have a meeting với équipe."
        ),

        (
            "Je pense this is très intéressant.",
            "je pense this is très intéressant."
        ),

        # 11. URL
        (
            "Visit https://example.com. Now!",
            "visit . now!"
        ),

        # 12. HTML
        (
            "<p>Hello <b>WORLD</b></p>",
            "hello world"
        ),

        # 13. Emoji
        (
            "I love NLP 😊❤️",
            "i love nlp"
        ),

        # 14. Excessive whitespace
        (
            "Hello     world\n NLP",
            "hello world nlp"
        ),

        # 15. HTML entities
        (
            "Tom &amp; Jerry",
            "tom & jerry"
        ),
    ]

    for original, expected in cases:

        actual = clean_text(original)

        assert actual == expected, (
            f"\nInput: {original!r}"
            f"\nExpected: {expected!r}"
            f"\nActual: {actual!r}"
        )

    # Empty input tests
    assert clean_text(None) == ""
    assert clean_text("") == ""

    print(
        f"ALL TESTS PASSED: {len(cases) + 2} checks"
    )


if __name__ == "__main__":
    test_cases()
