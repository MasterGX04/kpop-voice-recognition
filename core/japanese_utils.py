"""Kanji -> Hiragana/Romaji reading conversion for the Japanese lyric mode."""

import re

from core.lyric_text import stripAll
from core.number_words import numberToWords

_tagger = None
_kakasi = None

# Katakana (U+30A1-U+30F6) -> Hiragana (U+3041-U+3096)
_KATAKANA_TO_HIRAGANA = str.maketrans({
    chr(code): chr(code - 0x60) for code in range(0x30A1, 0x30F7)
})

_NO_LEADING_SPACE_POS = {"補助記号", "記号"}

# Katakana -> vowel class ("a"/"i"/"u"/"e"/"o"), used to expand the chouonpu (long-vowel
# mark "ー") into the conventionally-spelled kana it stands in for (see _expandLongVowelMark).
_KATAKANA_VOWEL_ROWS = {
    "a": "アカガサザタダナハバパマヤラワァャ",
    "i": "イキギシジチヂニヒビピミリィ",
    "u": "ウクグスズツヅヌフブプムユルゥュヴ",
    "e": "エケゲセゼテデネヘベペメレェ",
    "o": "オコゴソゾトドノホボポモヨロヲォョ",
}
_KATAKANA_VOWEL = {ch: vowel for vowel, row in _KATAKANA_VOWEL_ROWS.items() for ch in row}

# The kana conventionally written for a long vowel of each class (e/o default to the far more
# common i/u spelling - e.g. 学校=gakkou not gakkoo, 先生=sensei not sensee - occasionally wrong
# for the rarer literal-repeat words like おおきい/ねえさん, but right for the vast majority,
# especially Sino-Japanese on'yomi compounds like 重要, which is what prompted this fix).
_LONG_VOWEL_KATAKANA = {"a": "ア", "i": "イ", "u": "ウ", "e": "イ", "o": "ウ"}


def _expandLongVowelMark(katakana: str) -> str:
    result = []
    prevVowel = None
    for ch in katakana:
        if ch == "ー":
            if prevVowel:
                replacement = _LONG_VOWEL_KATAKANA[prevVowel]
                result.append(replacement)
                prevVowel = _KATAKANA_VOWEL[replacement]
            else:
                result.append(ch)
            continue
        result.append(ch)
        prevVowel = _KATAKANA_VOWEL.get(ch)
    return "".join(result)


def _getTagger():
    global _tagger
    if _tagger is None:
        import fugashi
        _tagger = fugashi.Tagger()
    return _tagger


def getTagger():
    """Public accessor for the shared fugashi Tagger singleton (used by core/kanji_reference.py)."""
    return _getTagger()


def tokenReading(word, prevWord=None, nextWord=None) -> str:
    """Public accessor for a fugashi token's katakana reading (pron, falling back to kana/surface).
    Pass the preceding token as `prevWord` when available, so the 心-suffix on'yomi/kun'yomi
    override (see _wordReading) can apply; existing callers that don't pass it are unaffected."""
    return _tokenKatakanaReading(word, prevWord, nextWord)


def rawTokenReading(word, prevWord=None, nextWord=None) -> str:
    """Public accessor for a token's katakana reading with any real chouonpu ("ー") left as ー (tokenReading()
    expands it into a vowel kana). Same number of beats either way; karaoke_timing uses this so a held ー is shown
    and tapped as ー, not as the vowel it stands for."""
    return _rawTokenReading(word, prevWord, nextWord)


def _getKakasi():
    global _kakasi
    if _kakasi is None:
        import pykakasi
        _kakasi = pykakasi.kakasi()
    return _kakasi


# unidic's default reading for a few very common words doesn't match how they're actually
# read in the casual/spoken register lyrics are almost always in - e.g. 私 defaults to the
# formal ワタクシ (watakushi) rather than the near-universal ワタシ (watashi). These are
# always tokenized as their own standalone surface (confirmed: even in compounds like 私たち
# fugashi splits it back out as its own token), so a surface-keyed override is safe and won't
# misfire on unrelated tokens.
_READING_OVERRIDES = {
    "私": "ワタシ",
    # unidic's default reading for 明日 is the more formal/literary あす (asu); the near-universal
    # casual reading あした (ashita) lyrics actually use is a distinct, lower-priority entry in
    # its dictionary. Confirmed always its own standalone token (明日香 "Asuka" tokenizes as one
    # fused token with a completely different surface, so it's unaffected by this override).
    "明日": "アシタ",
    # Standalone 他 is "other" (ほか), but UniDic reads it タ after その ("その他" came out "sono ta").
    # Compounds (他人 tanin, 他国...) fuse into their own token, so this only hits the bare character.
    "他": "ホカ",
    # 君 is the pronoun キミ in lyrics. UniDic tags it as the name suffix -くん whenever it follows a noun (今君 came out
    # "ima kun", 僕君 "boku kun"), and a real suffix -くん is far rarer than キミ in songs, so the bare token is always キミ.
    # (Compounds such as 君臨 are their own tokens and are unaffected.)
    "君": "キミ",
    # Bare 世 is the kun'yomi よ "the world / this life" (世の秩序, 世を去る); UniDic reads the lone token セー. Compounds
    # (世界, 世代, 来世, この世, 世の中) fuse into their own tokens with the right reading, so only the bare character hits this.
    "世": "ヨ",
    # Fused by UniDic as the feudal-retainer words かちゅう / こくちゅう; in lyrics they are "all over the house / country".
    "家中": "イエジュウ",
    "国中": "クニジュウ",
}


# Old-form (kyuujitai) / variant kanji that UniDic doesn't know at all - it tokenizes them as an
# unknown noun with no reading, which then falls through to kakasi's bare on'yomi guess (e.g. BTS
# "觸れた" came out "shoku reta" instead of "furetta"). Each maps 1:1 to its modern form, so
# character offsets are preserved (resolveContextReading depends on that).
_VARIANT_KANJI = str.maketrans({
    "觸": "触", "體": "体", "戀": "恋", "將": "将", "來": "来", "當": "当", "變": "変",
    "戰": "戦", "對": "対", "傳": "伝", "經": "経", "點": "点", "國": "国",
    "學": "学", "驗": "験", "樂": "楽", "區": "区", "讀": "読", "舊": "旧", "會": "会",
    "壞": "壊", "寫": "写", "聲": "声", "歸": "帰", "應": "応", "眞": "真", "實": "実",
    # Chinese 晚 (U+665A) vs Japanese 晩 (U+6669): near-identical glyphs, but UniDic only knows 晩 - typing the Chinese
    # form (e.g. when unsure of the Japanese reading) gave an unknown token with no lemma or reading.
    "晚": "晩",
})


def normalizeVariantKanji(text: str) -> str:
    """Map old-form kanji to the modern forms UniDic recognizes (1:1, length-preserving)."""
    return text.translate(_VARIANT_KANJI)


def isHonorificKun(word, prevWord) -> bool:
    """True for the honorific 君 (くん, "田中君") as opposed to the pronoun 君 (きみ). UniDic tags 君 as the suffix after ANY
    noun (明日君, 僕君), so its tag is useless here; the one reliable signal is the previous token being a personal name
    (tagger 固有名詞/人名), directly attached. Lyrics never hit this (no 君 in the saved library follows a name token),
    so 君 stays きみ there; magazine text like 田中君 gets くん."""
    if word.surface != "君" or prevWord is None or getattr(word, "white_space", ""):
        return False
    f = prevWord.feature
    return getattr(f, "pos2", None) == "固有名詞" and getattr(f, "pos3", None) == "人名"


def overrideReading(surface: str):
    """The casual-register katakana reading for a surface in _READING_OVERRIDES, else None."""
    return _READING_OVERRIDES.get(surface)


def _isAllKatakana(text: str) -> bool:
    return bool(text) and all(0x30A0 <= ord(ch) <= 0x30FF for ch in text)


# Single-character counters / measure words that make a preceding 何 read なん (何人 何回 何歳 何時 何度 ...).
_NAN_COUNTERS = frozenset("人回歳時度日月年個本枚分秒番階倍冊台匹杯才週円点号件割通軒羽頭足着組曲")
# Sounds after which 何 becomes なん. に is left out on purpose: the particle に is なに (何に使う), while counters that
# start with it (何人, 何日) are caught by _NAN_COUNTERS.
_NAN_FOLLOWERS = frozenset("たちつてとだぢづでどなぬねの")


def _nanOrNani(nextWord) -> str:
    """ナン or ナニ for the bare token 何, from what follows it. なに when it ends a phrase (nothing after it, or a space /
    line break), なん before a counter or a た/だ/な-row sound, なに otherwise."""
    if nextWord is None or getattr(nextWord, "white_space", ""):
        return "ナニ"
    following = nextWord.surface
    if not following:
        return "ナニ"
    if following in _NAN_COUNTERS or following[0] in _NAN_FOLLOWERS:
        return "ナン"
    return "ナニ"


# 中 after one of these is the suffix じゅう "throughout / all over" (体中 からだじゅう, 世界中, 一日中), not UniDic's
# チュウ "during" (会議中). 会議中 / 午前中 / 夢中 stay ちゅう: they are action nouns or fused dictionary words.
_JUU_PREVIOUS = frozenset({
    "体", "世界", "日本", "全国", "国", "街", "町", "村", "家", "部屋", "学校", "会社", "地球", "宇宙", "日", "年", "今日",
})


_SOBA_FOLLOWERS = frozenset({"に", "で", "を", "へ", "から", "まで", "は", "も", "さえ", "だけ"})


def _wordReading(word, prevWord=None, nextWord=None):
    nextSurface = getattr(nextWord, "surface", None) if nextWord is not None and not getattr(nextWord, "white_space", "") else None
    # 体中 is からだじゅう: the 体 keeps its kun'yomi (UniDic reads the bare token タイ), only the 中 is on'yomi.
    # 今日中 is きょうじゅう "by the end of today" (UniDic reads 今日 コンニチ).
    if nextSurface == "中" and word.surface in ("体", "今日"):
        return "カラダ" if word.surface == "体" else "キョウ"
    if word.surface == "中" and prevWord is not None and prevWord.surface in _JUU_PREVIOUS and not getattr(word, "white_space", ""):
        return "ジュウ"

    # 何 is なん before a counter or a t/d/n sound (何人, 何度, 何だ, 何で, 何て, 何の) and なに everywhere else (何を, 何が,
    # 何も, 何か, 何から, 何に, 何より, 何してる, and 何 on its own). UniDic reads it ナン in nearly every context.
    if word.surface == "何":
        return _nanOrNani(nextWord)

    # 下 right after の is した ("under": 太陽の下で), not UniDic's もと ("under the guidance of").
    if word.surface == "下" and prevWord is not None and prevWord.surface == "の":
        return "シタ"

    # 側 is UniDic's ガワ "-side" (the bare token reads ガワ even in 側にいて). In lyrics a 側 that opens a phrase or follows の and
    # takes a case particle is そば "beside / near" (君の側で, 側にいて); compounds (右側, 向こう側) are other tokens or follow a noun.
    if (
        word.surface == "側"
        and nextSurface in _SOBA_FOLLOWERS
        and (prevWord is None or getattr(word, "white_space", "") or prevWord.surface == "の")
    ):
        return "ソバ"

    # A bare 開け with nothing attached (ITZY "RINGO" 開け On my own) is the imperative / noun ひらけ "open up (the path)", not
    # UniDic's あけ. When a conjugation follows (開けて, 開けた, 開けない) it is the ordinary あける verb and keeps あけ.
    if word.surface == "開け" and getattr(word.feature, "lemma", None) == "開ける" and nextSurface is None:
        return "ヒラケ"

    # 心 as a bound suffix (接尾辞, "-spirit/-mindset") is genuinely ambiguous between on'yomi
    # シン (a real Sino-Japanese compound, e.g. 好奇心 kōkishin) and kun'yomi ゴコロ (rendaku'd
    # kokoro, e.g. 遊び心 asobigokoro) - UniDic's fixed dictionary already gets the common
    # ごころ compounds right as their own single fused noun token (遊び心/女心/親心 all tokenize
    # as ONE token with pron already correct), so this only ever fires for a compound NOT already
    # in that fixed list - confirmed via testing that both 好奇心 (genuine on'yomi) and
    # ファイティング心 (a modern loanword+心 coinage) hit this same 接尾辞 path with the same シン
    # reading, meaning UniDic can't tell them apart on its own. The one reliable signal available
    # is the PRECEDING word's own script: a katakana loanword immediately before 心 is never part
    # of a genuine Sino-Japanese compound (those are always all-Kanji), so it's safe to prefer the
    # native ゴコロ reading specifically in that case.
    if (
        word.surface == "心"
        and getattr(word.feature, "pos1", None) == "接尾辞"
        and prevWord is not None
        and _isAllKatakana(prevWord.surface)
    ):
        return "ゴコロ"

    # 君 is キミ (see _READING_OVERRIDES) except the honorific directly after a personal name: 田中君 is たなかくん.
    if isHonorificKun(word, prevWord):
        return "クン"
    override = _READING_OVERRIDES.get(word.surface)
    if override:
        return override
    feature = word.feature
    reading = getattr(feature, "pron", None) or getattr(feature, "kana", None)
    # 寂しい: UniDic's reading is the standard サビシイ, but songs sing サミシイ (the common variant; TWICE
    # "Funny Valentine" 寂しくしないで = samishiku). Applies to the adjective's own token (寂しい/寂しく/寂し...).
    if reading and word.surface.startswith("寂し") and getattr(feature, "lemma", None) == "寂しい" and reading.startswith("サビ"):
        return "サミ" + reading[2:]
    return reading


def _tokenKatakanaReading(word, prevWord=None, nextWord=None) -> str:
    reading = _wordReading(word, prevWord, nextWord)
    if not reading:
        return word.surface
    return _expandLongVowelMark(reading)


def _katakanaToHiragana(text: str) -> str:
    return text.translate(_KATAKANA_TO_HIRAGANA)


def _rawTokenReading(word, prevWord=None, nextWord=None) -> str:
    """
    A token's reading with any real chouonpu ("ー") left intact, unlike _tokenKatakanaReading()
    which always expands it into a specific kana letter for conventional kana-spelling display.
    Only used by the macron-romaji path in kanjiLineToReading() - see _collapseChouonpuToMacron().
    """
    reading = _wordReading(word, prevWord, nextWord)
    return reading if reading else word.surface


_MACRON_BY_DOUBLED_VOWEL = {"aa": "ā", "ii": "ī", "uu": "ū", "ee": "ē", "oo": "ō"}
_DOUBLED_VOWEL_PATTERN = re.compile("|".join(_MACRON_BY_DOUBLED_VOWEL))


def _containsJapaneseScript(text: str) -> bool:
    return any(
        0x3040 <= ord(ch) <= 0x30FF  # hiragana + katakana
        or 0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF  # kanji
        for ch in text
    )


def _collapseChouonpuToMacron(romaji: str) -> str:
    """
    Collapse a same-letter doubled vowel in Hepburn romaji (aa/ii/uu/ee/oo) into a single macron
    vowel (modified-Hepburn style, e.g. tōkyō) - both "ou" and "oo" spellings of the same real
    long-o sound become one unambiguous symbol instead of forcing a reader to remember they mean
    the same thing.

    Safe because a same-letter doublet here can ONLY come from a real chouonpu ("ー") in the
    token's phonetic `pron` reading - confirmed via testing: pykakasi doubles the preceding vowel
    letter whenever it sees an actual "ー" (トー -> "too", センセー -> "sensee"), but a token that
    merely LOOKS similar without one (思う "omou", 追う "ou" - two distinct morae, no chouonpu in
    `pron` at all) always romanizes as two DIFFERENT adjacent vowel letters, never a doublet - so
    this never fires on those. See core/test_japanese_utils.py.

    Caller must only pass this a chunk of romaji that actually came FROM Japanese script (see
    kanjiLineToReading, which checks kakasi's own per-chunk `orig` field) - kakasi passes an
    embedded English phrase straight through untouched, and this function has no way to tell an
    English "oo"/"aa" (e.g. "Good", "Cool") apart from a real chouonpu-derived one if it's ever
    run across passthrough English text instead.
    """
    return _DOUBLED_VOWEL_PATTERN.sub(lambda m: _MACRON_BY_DOUBLED_VOWEL[m.group(0)], romaji)


_SPLIT_CONTRACTION = re.compile(r"([A-Za-z][’'‘`]) +(t|s|m|ll|re|ve|d)\b")


def joinContractions(text: str) -> str:
    """"How’ s" -> "How’s", "don' t" -> "don't": the tagger splits an English contraction at its apostrophe, and a space
    can end up there. A dropped-g word ("Goin’ too") is untouched: its next word is not one of the contraction endings."""
    return _SPLIT_CONTRACTION.sub(r"\1\2", text)


def kanjiLineToReading(line: str, outputFormat: str = "romaji") -> str:
    """
    Convert one line of Japanese text (Kanji/kana) into a reading line.

    outputFormat: "hiragana" or "romaji".

    Lyric lines use '|' (per-member color split, see LyricBox._createColorCodedText) and the
    invisible pause marker (see core.lyric_text) as UI/timing-only markers - neither carries
    linguistic meaning, so both are stripped before tokenizing and never appear in the output.
    """
    stripped = normalizeVariantKanji(stripAll(line))
    if not stripped.strip():
        return ""

    tagger = _getTagger()
    parts = []
    prevReading = ""
    prevWord = None
    tokens = list(tagger(stripped))
    for n, word in enumerate(tokens):
        nextWord = tokens[n + 1] if n + 1 < len(tokens) else None
        posClass = getattr(word.feature, "pos1", "")
        # The hiragana path wants the conventional kana spelling (chouonpu expanded into a real
        # kana letter, e.g. とうきょう); the romaji path wants the real chouonpu left intact so
        # _collapseChouonpuToMacron() can tell a genuine long vowel apart from a token that just
        # looks similar (see that function's docstring) - kakasi handles a raw "ー" fine either way.
        raw = _rawTokenReading(word, prevWord, nextWord)
        if word.surface.isascii() and word.surface.isdigit():
            raw = numberToWords(word.surface)       # digits are read as English words (3回 -> three kai)
        reading = raw if outputFormat == "romaji" else _expandLongVowelMark(raw)
        # A word boundary can fall right between a sokuon ("っ", gemination marker) and the
        # consonant it doubles (e.g. fugashi splits あって into あっ + て) - a space there breaks
        # kakasi's gemination since it's no longer adjacent to the next consonant, mis-romanizing
        # it as a literal standalone "tsu" (あって -> "atsu te" instead of "atte"). Confirmed via
        # testing: kakasi only geminates when the sokuon is immediately followed by the consonant
        # kana, with nothing in between. So never insert a space right after a trailing sokuon.
        # An apostrophe inside an English word (don't, it's) is tokenized as its own symbol between two
        # letter tokens - keep the word whole instead of "don' t".
        isContraction = (
            word.surface in ("'", "’") and prevReading[-1:].isascii() and prevReading[-1:].isalpha()
        ) or (
            prevWord is not None and prevWord.surface in ("'", "’") and len(parts) >= 2
            and parts[-2:-1] and parts[-2][-1:].isascii() and parts[-2][-1:].isalpha()
            and reading[:1].isascii() and reading[:1].isalpha()
        )
        if parts and not isContraction and posClass not in _NO_LEADING_SPACE_POS and not prevReading.endswith("ッ"):
            parts.append(" ")
        parts.append(reading)
        prevReading = reading
        prevWord = word

    joined = _katakanaToHiragana("".join(parts))

    if outputFormat == "hiragana":
        return joinContractions(joined)

    kks = _getKakasi()
    parts = []
    for item in kks.convert(joined):
        hepburn = item["hepburn"]
        # kakasi passes an embedded English phrase straight through as its own chunk (`orig`
        # stays the literal English text, unconverted) - only collapse a doubled vowel when this
        # chunk actually came from Japanese script, never on a passthrough chunk (see
        # _collapseChouonpuToMacron's own docstring: real bug found where "Good"/"Cool" mixed
        # into a lyric line came out "Gōd"/"Cōl").
        if _containsJapaneseScript(item["orig"]):
            hepburn = _collapseChouonpuToMacron(hepburn)
        parts.append(hepburn)
    return joinContractions("".join(parts))


def kanjiTextToReading(text: str, outputFormat: str = "romaji") -> str:
    """Convert multi-line Japanese lyric text into a reading line-by-line."""
    return "\n".join(
        kanjiLineToReading(line, outputFormat) for line in (text or "").split("\n")
    )
