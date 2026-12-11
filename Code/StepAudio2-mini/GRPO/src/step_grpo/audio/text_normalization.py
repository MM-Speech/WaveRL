"""Versioned transcript comparison; never changes FAC text or teacher conditions.

Chinese uses character units (including canonical numeral digits); English uses
word units. Number-only Chinese colloquialisms with ambiguous missing units are
left unchanged. The optional English number normalizer is the upstream Whisper
EnglishNumberNormalizer, without deleting fillers or parenthetical content.
"""

import html
import re
import unicodedata

VERSION = "fac-content-basic-v3"
NUMBER_WORDS = set(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion trillion first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth hundredth thousandth".split()
)
DIGITS = dict(zip("零〇一二两三四五六七八九", "001223456789"))
DIGITS.update(dict(zip("壹贰叁肆伍陆柒捌玖", "123456789")))
UNITS = {
    "十": 10,
    "拾": 10,
    "百": 100,
    "佰": 100,
    "千": 1000,
    "仟": 1000,
    "万": 10000,
    "萬": 10000,
    "亿": 100000000,
    "億": 100000000,
}
CN_NUMBER = re.compile(
    r"负?[零〇一二两三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟萬億]+(?:点[零〇一二两三四五六七八九]+)?"
)


def integer(number):
    if all(c in DIGITS for c in number):
        return "".join(DIGITS[c] for c in number)
    last_unit = max((i for i, c in enumerate(number) if c in UNITS), default=-1)
    # 一百二 / 一万二 can mean 120 / 12000, rather than 102 / 10002.
    if last_unit >= 0 and UNITS[number[last_unit]] >= 100 and last_unit == len(number) - 2:
        return None
    total = section = digit = 0
    for c in number:
        if c in DIGITS:
            digit = int(DIGITS[c])
        else:
            unit = UNITS[c]
            if unit < 10000:
                section += (digit or 1) * unit
            elif unit == 10000:
                total += (section + digit) * unit
                section = 0
            else:
                total = (total + section + digit) * unit
                section = 0
            digit = 0
    return str(total + section + digit)


def surface(text):
    text = unicodedata.normalize("NFKC", html.unescape(str(text)))
    text = text.replace("’", "'").replace("‘", "'")
    # Decode explicit transport escapes only; never use unicode_escape on UTF-8.
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text)
    text = re.sub(r"\\[nrt]", " ", text)
    text = re.sub(r"\\([\"'/\\])", r"\1", text)
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


def normalize_pair(reference, hypothesis, english_numbers=None, language=None):
    ref, hyp = surface(reference), surface(hypothesis)
    chinese = language == "zh" or (
        language is None and bool(re.search(r"[\u3400-\u9fff]", ref + hyp))
    )
    # Only explicitly hyphenated compounds license a spelling join: clean-ups / cleanups.
    compounds = set(re.findall(r"\b[a-z]+(?:[-‐‑][a-z]+)+\b", ref + " " + hyp))
    for compound in sorted(compounds, key=len, reverse=True):
        parts = re.split(r"[-‐‑]", compound)
        if all(p in NUMBER_WORDS for p in parts):
            ref, hyp = (s.replace(compound, " ".join(parts)) for s in (ref, hyp))
            continue
        pattern = r"\b" + r"[\s\-‐‑]*".join(map(re.escape, parts)) + r"\b"
        ref, hyp = (re.sub(pattern, "".join(parts), s) for s in (ref, hyp))

    def normalize(text):
        if chinese:
            text = re.sub(r"(-?\d+(?:\.\d+)?)\s*%", r"百分之\1", text)

            def cn(match):
                value = match[0]
                if match.end() < len(text) and text[match.end() :].startswith("分之"):
                    return value
                negative = value.startswith("负")
                value = value.lstrip("负")
                parts = value.split("点")
                whole = integer(parts[0])
                if whole is None:
                    return match[0]
                decimal = "." + "".join(DIGITS[c] for c in parts[1]) if len(parts) > 1 else ""
                return ("-" if negative else "") + whole + decimal

            text = CN_NUMBER.sub(cn, text)
        elif english_numbers is not None:
            for pattern, replacement in [
                (r"\bwon't\b", "will not"),
                (r"\bcan't\b", "can not"),
                (r"\b(let)'s\b", r"\1 us"),
                (r"\b(it|he|she|that|there|what|who)'s been\b", r"\1 has been"),
                (r"\b(it|he|she|that|there|what|who)'s\b", r"\1 is"),
                (r"n't\b", " not"),
                (r"'m\b", " am"),
                (r"'re\b", " are"),
                (r"'ve\b", " have"),
                (r"'ll\b", " will"),
            ]:
                text = re.sub(pattern, replacement, text)
            # Residual possessive apostrophes are a writing convention, not extra phonemes.
            text = re.sub(r"(?<=\w)'(?=s\b)", "", text)
            text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
            text = re.sub(r'[,;:!?…“”"\[\]{}()<>]', " ", text)
            text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
            text = text.replace("%", " percent ")
            digit_words = "zero one two three four five six seven eight nine".split()
            text = re.sub(
                r"(?<![\d.$€£+\-])\b([0-9])\b(?![.\d])", lambda m: digit_words[int(m[1])], text
            )
            text = english_numbers(text)
            text = text.replace("$", " usd ").replace("€", " eur ").replace("£", " gbp ")
            text = text.replace("%", " percent ")
        # Preserve numeric signs and decimal meaning while removing display punctuation.
        tokens = re.findall(
            r"-?\d+(?:\.\d+)?|[\u3400-\u9fff]|[^\W\d_]+(?:'[^\W\d_]+)*", text, re.UNICODE
        )
        result = []
        for token in tokens:
            if re.fullmatch(r"-?\d+(?:\.\d+)?", token):
                if token.startswith("-"):
                    result.append("负" if chinese else "minus")
                parts = token.lstrip("-").split(".")
                result.extend(list(parts[0]) if chinese else [parts[0]])
                if len(parts) > 1:
                    result.append("点" if chinese else "point")
                    result.extend(list(parts[1]))
            else:
                result.append(token)
        return result

    return normalize(ref), normalize(hyp), "zh/mixed" if chinese else "en"


def normalized_wer(reference, hypothesis, english_numbers=None, language=None):
    ref, hyp, mode = normalize_pair(reference, hypothesis, english_numbers, language)
    previous = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        current = [i]
        for j, b in enumerate(hyp, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + int(a != b)))
        previous = current
    errors = previous[-1]
    return {
        "wer": errors / len(ref) if ref else float(bool(hyp)),
        "errors": errors,
        "reference_units": ref,
        "hypothesis_units": hyp,
        "mode": mode,
        "version": VERSION,
    }
