"""Digits read as English words ("1" -> "one", "24" -> "twenty-four"), for the Japanese romaji reader and for the
karaoke timing (a sung "Day 1" is two words, so the 1 needs a beat). English is the default reading for digits in
lyrics; a different reading is a manual edit of the romanization."""

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = [(10 ** 9, "billion"), (10 ** 6, "million"), (10 ** 3, "thousand")]


def _below1000(n: int) -> str:
    words = []
    if n >= 100:
        words.append(f"{_ONES[n // 100]} hundred")
        n %= 100
    if n >= 20:
        words.append(_TENS[n // 10] + (f"-{_ONES[n % 10]}" if n % 10 else ""))
    elif n or not words:
        words.append(_ONES[n])
    return " ".join(words)


def numberToWords(digits: str) -> str:
    """English reading of a run of ASCII digits. A leading zero ("007") or a run too long to be a quantity (a phone
    number) is read digit by digit; everything else as a cardinal number."""
    if not digits.isascii() or not digits.isdigit():
        raise ValueError(f"not a run of digits: {digits!r}")
    if (len(digits) > 1 and digits[0] == "0") or len(digits) > 12:
        return " ".join(_ONES[int(d)] for d in digits)
    n = int(digits)
    if n < 1000:
        return _below1000(n)
    parts = []
    for size, name in _SCALES:
        if n >= size:
            parts.append(f"{_below1000(n // size)} {name}")
            n %= size
    if n:
        parts.append(_below1000(n))
    return " ".join(parts)
