"""
The Connect track: how Japanese links ideas together (the words English does with "and / but / so / or / because").

Two kinds of question, both Japanese-only and hand-written (a small fixed bank, not generated):
  "pick"  Two short sentences, and the English with the link left blank ("It's raining, ___ I'll take an umbrella"): pick
          the connector (そして / でも / だから / それとも ...). Wrong options are always a different relation, never a near
          synonym, so there is exactly one right answer.
  "join"  Two plain sentences and the linking style to use ("Join with ので"): type the joined sentence. Graded on the
          kana reading, so 朝ごはん and あさごはん are the same, and punctuation is ignored.

Chinese in this file is Traditional (繁體), never Simplified. Each connector carries its Chinese equivalent, because the
traps are mostly Chinese-shaped: 還是 vs 或者 (それとも vs または), 因為 / 所以 sitting on the other side of the clause, 和 only
joining nouns.
"""

import random
import re

from core import grammar_grade

# id -> (Japanese, English, Traditional Chinese, what it does / the trap)
CONNECTORS = {
    "soshite": ("そして", "and (then)", "然後 / 而且",
                "Adds the next thing, in order or as a plus. Between two sentences. Chinese 和 would not work here: 和 only joins nouns."),
    "sorekara": ("それから", "and then, after that", "然後 / 接著",
                 "Strictly about order in time: first this, then that."),
    "shikamo": ("しかも", "and what's more", "而且還",
                "Stacks a second, stronger point on the first."),
    "demo": ("でも", "but", "但是",
             "Casual 'but' at the start of a sentence. Written or formal Japanese uses しかし."),
    "shikashi": ("しかし", "however", "然而 / 但是",
                 "The formal 'but': essays, news, speeches. でも is the spoken one."),
    "dakara": ("だから", "so, that's why", "所以",
               "Result after a reason. Chinese 因為…所以… puts the reason first and 所以 before the result; Japanese just uses だから before the result."),
    "sorede": ("それで", "and so, because of that", "於是 / 所以",
               "A result that follows naturally in a story, often asking 'and then what?' (それで？)."),
    "soretomo": ("それとも", "or (is it...?)", "還是",
                 "'Or' inside a QUESTION between two choices: 還是. A statement 'A or B' is または / か (或者), not それとも."),
    "mataha": ("または", "or", "或者",
               "'Or' in a statement or on a form: 或者. A question between choices uses それとも (還是)."),
    "tokorode": ("ところで", "by the way", "對了 / 話說回來",
                 "Changes the subject."),
    "nazenara": ("なぜなら", "because (the reason is...)", "因為 / 這是因為",
                 "Gives the reason AFTER the claim: 行かない。なぜなら、疲れたから。"),
    "suruto": ("すると", "then, and then (I found)", "於是 / 結果",
               "What happened right after, often a surprise: ドアを開けた。すると、猫がいた。"),
    "sorenara": ("それなら", "in that case, if so", "那樣的話 / 那麼",
                 "Picks up what the other person just said and answers it."),
    "tatoeba": ("たとえば", "for example", "例如",
                "Introduces an example."),
    "tadashi": ("ただし", "but, provided that", "不過 / 但是（附帶條件）",
                "Adds a condition or exception to what you just said."),
    "tsumari": ("つまり", "in other words, that is", "也就是說",
                "Restates what was said more plainly."),
}

# a, b: the two Japanese sentences. en: the English with the connector slot as ___. options: four connector ids (answer
# first in the list below is NOT the shown order; the builder shuffles).
PICK_ITEMS = [
    {"a": "雨が降っています。", "b": "傘を持って行きます。", "en": "It's raining, ___ I'll take an umbrella.",
     "answer": "dakara", "wrong": ["demo", "soretomo", "tokorode"]},
    {"a": "雨が降っています。", "b": "出かけます。", "en": "It's raining. ___ I'm going out.",
     "answer": "demo", "wrong": ["dakara", "tsumari", "tatoeba"]},
    {"a": "朝ごはんを食べました。", "b": "学校に行きました。", "en": "I ate breakfast. ___ I went to school.",
     "answer": "sorekara", "wrong": ["demo", "soretomo", "nazenara"]},
    {"a": "お茶を飲みますか。", "b": "コーヒーを飲みますか。", "en": "Would you like tea, ___ would you like coffee?",
     "answer": "soretomo", "wrong": ["soshite", "dakara", "tsumari"]},
    {"a": "名前を書いてください。", "b": "電話番号を書いてください。", "en": "Please write your name ___ your phone number. (a form: one of the two)",
     "answer": "mataha", "wrong": ["demo", "suruto", "tokorode"]},
    {"a": "この店は安いです。", "b": "おいしいです。", "en": "This place is cheap. ___ it's delicious.",
     "answer": "shikamo", "wrong": ["demo", "dakara", "soretomo"]},
    {"a": "昨日は疲れていました。", "b": "早く寝ました。", "en": "I was tired yesterday. ___ I went to bed early.",
     "answer": "dakara", "wrong": ["demo", "soretomo", "tokorode"]},
    {"a": "今日は行きません。", "b": "疲れました。", "en": "I'm not going today. ___ I'm tired.",
     "answer": "nazenara", "wrong": ["dakara", "soretomo", "tatoeba"]},
    {"a": "ドアを開けました。", "b": "猫がいました。", "en": "I opened the door. ___ there was a cat.",
     "answer": "suruto", "wrong": ["soretomo", "tatoeba", "nazenara"]},
    {"a": "仕事が終わりました。", "b": "今晩は暇ですか。", "en": "(Work is over.) ___ are you free tonight?",
     "answer": "tokorode", "wrong": ["dakara", "shikamo", "soretomo"]},
    {"a": "果物が好きです。", "b": "りんごやみかんをよく食べます。", "en": "I like fruit. ___ I often eat apples and oranges.",
     "answer": "tatoeba", "wrong": ["soretomo", "shikashi", "tokorode"]},
    {"a": "今日は暑いです。", "b": "窓を開けましょう。", "en": "It's hot today. ___ let's open the window.",
     "answer": "dakara", "wrong": ["demo", "soretomo", "tadashi"]},
    {"a": "明日は休みです。", "b": "宿題があります。", "en": "Tomorrow is a day off. ___ I have homework.",
     "answer": "demo", "wrong": ["dakara", "tatoeba", "tsumari"]},
    {"a": "来週のパーティーに行けません。", "b": "忙しいです。", "en": "I can't go to next week's party. ___ I'm busy.",
     "answer": "nazenara", "wrong": ["suruto", "soretomo", "shikashi"]},
    {"a": "「明日、旅行に行きたい。」", "b": "明日は仕事がありますよ。", "en": "'I want to go on a trip tomorrow.' ___ you have work tomorrow.",
     "answer": "demo", "wrong": ["shikamo", "dakara", "mataha"]},
    {"a": "「日曜日は忙しいです。」", "b": "土曜日はどうですか。", "en": "'I'm busy on Sunday.' ___ how about Saturday?",
     "answer": "sorenara", "wrong": ["nazenara", "soretomo", "suruto"]},
    {"a": "会議は十時からです。", "b": "遅れないでください。", "en": "The meeting starts at ten. ___ don't be late.",
     "answer": "dakara", "wrong": ["mataha", "demo", "tsumari"]},
    {"a": "入場は無料です。", "b": "十八歳以上の方に限ります。", "en": "Admission is free. ___ only for people 18 and over.",
     "answer": "tadashi", "wrong": ["dakara", "sorekara", "suruto"]},
    {"a": "彼は何も言いませんでした。", "b": "反対だということです。", "en": "He didn't say anything. ___ he is against it.",
     "answer": "tsumari", "wrong": ["soretomo", "tokorode", "demo"]},
    {"a": "この本は面白いです。", "b": "写真もきれいです。", "en": "This book is interesting. ___ the photos are beautiful too.",
     "answer": "shikamo", "wrong": ["soretomo", "tokorode", "shikashi"]},
]

# a, b: the two plain sentences. how: what to join with. accepted: every spelling that counts as right (punctuation and
# kanji / kana are ignored when grading). note: what changes in the first clause.
JOIN_ITEMS = [
    {"a": "朝ごはんを食べる", "b": "学校に行く", "how": "て-form", "en": "I eat breakfast and go to school.",
     "accepted": ["朝ごはんを食べて学校に行く", "朝ごはんを食べて学校へ行く"],
     "note": "て-form joins actions in order. Chinese would say 然後 or just put them next to each other; Japanese needs the て on the first verb."},
    {"a": "疲れた", "b": "早く寝る", "how": "から", "en": "I'm tired, so I'll go to bed early.",
     "accepted": ["疲れたから早く寝る"], "note": "Reason + から + result. The reason clause comes FIRST (Chinese 因為…所以…)."},
    {"a": "雨が降っている", "b": "出かけない", "how": "ので", "en": "It's raining, so I won't go out.",
     "accepted": ["雨が降っているので出かけない"],
     "note": "ので is a softer, more polite から. After a noun or な-adjective it becomes なので."},
    {"a": "高い", "b": "買う", "how": "けど", "en": "It's expensive, but I'll buy it.",
     "accepted": ["高いけど買う", "高いけれど買う", "高いけれども買う"], "note": "けど is casual; けれど, けれども and が are the same 'but' in more formal clothes."},
    {"a": "練習した", "b": "負けた", "how": "のに", "en": "Even though I practiced, I lost.",
     "accepted": ["練習したのに負けた"], "note": "のに is 'although' with an edge of disappointment or complaint."},
    {"a": "駅に着く", "b": "電話する", "how": "たら", "en": "When I get to the station, I'll call.",
     "accepted": ["駅に着いたら電話する"], "note": "Take the past form and add ら. It means 'when / once' or 'if'."},
    {"a": "安い", "b": "買う", "how": "ば", "en": "If it's cheap, I'll buy it.",
     "accepted": ["安ければ買う"], "note": "い-adjective: drop い, add ければ."},
    {"a": "音楽を聞く", "b": "勉強する", "how": "ながら", "en": "I study while listening to music.",
     "accepted": ["音楽を聞きながら勉強する"], "note": "ます-stem + ながら: two actions at once. The main action goes last."},
    {"a": "ここは安い", "b": "おいしい", "how": "し", "en": "This place is cheap, and it's tasty too.",
     "accepted": ["ここは安いしおいしい"], "note": "し lists reasons or points: plain form + し."},
    {"a": "春になる", "b": "暖かくなる", "how": "と", "en": "When spring comes, it gets warm.",
     "accepted": ["春になると暖かくなる"], "note": "Plain form + と: a natural result that always follows."},
    {"a": "傘を持たない", "b": "出かけた", "how": "ないで", "en": "I went out without taking an umbrella.",
     "accepted": ["傘を持たないで出かけた", "傘を持たずに出かけた"], "note": "ないで (casual) and ずに (written / lyrics) both mean 'without doing'."},
    {"a": "宿題をする", "b": "遊ぶ", "how": "てから", "en": "I play after doing my homework.",
     "accepted": ["宿題をしてから遊ぶ"], "note": "て-form + から means 'after doing'. Not the same から as 'because'."},
    {"a": "寝る", "b": "歯を磨く", "how": "前に", "en": "I brush my teeth before bed.",
     "accepted": ["寝る前に歯を磨く"], "note": "Dictionary form + 前に, even when the main verb is in the past."},
    {"a": "本を読む", "b": "映画を見る", "how": "たり…たり", "en": "I do things like read books and watch movies.",
     "accepted": ["本を読んだり映画を見たりする"], "note": "Past form + り on each verb, then する: a list of examples, not everything."},
    {"a": "難しい", "b": "面白い", "how": "が", "en": "It's difficult, but interesting.",
     "accepted": ["難しいが面白い"], "note": "が as 'but' is written / formal. It is not the subject marker here."},
    {"a": "ここは安い", "b": "おいしい", "how": "い-adjective て-form", "en": "This place is cheap and tasty.",
     "accepted": ["ここは安くておいしい"], "note": "An い-adjective links with く + て, not with と. Chinese 和 only joins nouns."},
    {"a": "彼は先生だ", "b": "優しい", "how": "で", "en": "He is a teacher, and kind.",
     "accepted": ["彼は先生で優しい"], "note": "A noun (or な-adjective) links with で, the て-form of だ."},
    {"a": "お茶を飲みますか", "b": "コーヒーを飲みますか", "how": "それとも", "en": "Would you like tea, or would you like coffee?",
     "accepted": ["お茶を飲みますかそれともコーヒーを飲みますか"],
     "note": "それとも sits between two questions: 還是. A statement 'A or B' uses または (或者) or か."},
    {"a": "お茶", "b": "コーヒー", "how": "か (or)", "en": "tea or coffee",
     "accepted": ["お茶かコーヒー"], "note": "か between two nouns is 'or' (或者). Question か is a different か."},
    {"a": "りんご", "b": "みかん", "how": "と (and)", "en": "apples and oranges",
     "accepted": ["りんごとみかん"], "note": "と joins nouns: 和. For verbs and adjectives use て-form."},
    {"a": "りんご", "b": "みかん", "how": "や (and so on)", "en": "apples, oranges and so on",
     "accepted": ["りんごやみかん", "りんごやみかんなど"], "note": "や is a partial list: 'things like A and B'. と is the complete list."},
]

_PUNCT = re.compile(r"[、。，．,.!?！？「」『』\s　・…]+")


def _normalize(text: str) -> str:
    return grammar_grade.toKana(_PUNCT.sub("", text or ""))


def _connectorOption(cid: str, correct: bool) -> dict:
    jp, en, zh, note = CONNECTORS[cid]
    return {"text": jp, "correct": correct, "gloss": f"{en} · {zh}", "why": note}


# What was asked lately (one learner, one process). Questions are drawn link by link, skipping these, so the biggest buckets of the
# bank (たら, ば, が...) cannot crowd out the rest.
RECENT_LINKS = 4
RECENT_KEYS = 40
_recentLinks: list = []
_recentKeys: list = []


def remember(question: dict) -> dict:
    """Note a question as asked (its link and key) so the next draws steer away from them."""
    link = question.get("link")
    if link:
        if link in _recentLinks:
            _recentLinks.remove(link)
        _recentLinks.append(link)
        del _recentLinks[:-RECENT_LINKS]
    _recentKeys.append(question.get("key"))
    del _recentKeys[:-RECENT_KEYS]
    return question


def recentLinks() -> list:
    return list(_recentLinks)


def recentKeys() -> set:
    return set(_recentKeys)


def pickBalanced(items, linkOf, rng, link=None):
    """One of `items`, chosen link-first: with `link`, only that link; otherwise a link that was not asked lately, then an item of
    it. Falls back to anything when everything is recent. None when nothing matches."""
    if link is not None:
        items = [i for i in items if linkOf(i) == link]
    if not items:
        return None
    if link is None:
        fresh = [i for i in items if linkOf(i) not in _recentLinks] or items
        chosen = rng.choice(sorted({linkOf(i) for i in fresh}))
        items = [i for i in fresh if linkOf(i) == chosen]
    return rng.choice(items)


def buildPickQuestion(rng=None, item=None, link=None) -> dict:
    rng = rng or random.Random()
    item = item or pickBalanced(PICK_ITEMS, lambda i: CONNECTORS[i["answer"]][0], rng, link) or rng.choice(PICK_ITEMS)
    ids = [item["answer"]] + list(item["wrong"])
    options = [_connectorOption(cid, cid == item["answer"]) for cid in ids]
    rng.shuffle(options)
    return {"type": "pick", "label": "Which connector fits the blank?", "prompt": f"{item['a']}　＿＿＿　{item['b']}",
            "a": item["a"], "b": item["b"],
            "english": item["en"], "choices": options, "answerIndex": next(i for i, o in enumerate(options) if o["correct"]),
            "note": item.get("note") or "", "key": "pick:" + item["a"] + item["b"],
            "link": CONNECTORS[item["answer"]][0]}


def buildJoinQuestion(rng=None, item=None, link=None) -> dict:
    rng = rng or random.Random()
    item = item or pickBalanced(JOIN_ITEMS, lambda i: i["how"], rng, link) or rng.choice(JOIN_ITEMS)
    return {"type": "join", "label": f"Join the two sentences with: {item['how']}", "prompt": f"{item['a']}\n{item['b']}",
            "a": item["a"], "b": item["b"],
            "english": item["en"], "accepted": list(item["accepted"]), "answer": item["accepted"][0], "note": item["note"],
            "key": "join:" + item["a"] + item["b"] + item["how"], "link": item["how"]}


CORPUS_SHARE = 0.5        # in "mix", how often a question is made from a real Tatoeba sentence (see core/connect_corpus.py)


def buildQuestion(mode: str = "mix", rng=None, source: str = "mix", maxLevel: str = "N3", link=None) -> dict:
    """One Connect question. `mode`: "mix" | "pick" | "join". `source`: "mix" (half real sentences), "hand" (the hand-written
    bank above only), "corpus" (real Tatoeba sentences, up to JLPT `maxLevel`, plus any Gemini ones) or "gemini" (only the
    sentences Gemini wrote from the learner's own words). `link`: ask about this particle / connector (a retry after a miss):
    a different sentence from the lately asked ones, and the other kind of question if the asked kind cannot carry it."""
    from core import connect_corpus
    rng = rng or random.Random()
    kinds = [mode] if mode in ("pick", "join") else rng.sample(("pick", "join"), 2)
    if link:
        kinds = kinds + [k for k in ("pick", "join") if k not in kinds]
    useCorpus = source in ("corpus", "gemini") or (source == "mix" and (bool(link) or rng.random() < CORPUS_SHARE))
    for kind in kinds:
        if useCorpus:
            question = connect_corpus.buildQuestion(kind, maxLevel, rng, only="gemini" if source == "gemini" else None, link=link)
            if question:
                return remember(question)
        if link:
            handItems = PICK_ITEMS if kind == "pick" else JOIN_ITEMS
            linkOf = (lambda i: CONNECTORS[i["answer"]][0]) if kind == "pick" else (lambda i: i["how"])
            if any(linkOf(i) == link for i in handItems):
                build = buildPickQuestion if kind == "pick" else buildJoinQuestion
                return remember(build(rng, link=link))
        elif not useCorpus:
            return remember(buildPickQuestion(rng) if kind == "pick" else buildJoinQuestion(rng))
    if link:                                  # nothing carries this link in the chosen source: an ordinary question
        return buildQuestion(mode, rng, source, maxLevel)
    return remember(buildPickQuestion(rng) if kinds[0] == "pick" else buildJoinQuestion(rng))


def isCorrect(accepted, typed: str) -> bool:
    """True when `typed` reads the same as any accepted sentence (kanji / kana and punctuation do not matter)."""
    got = _normalize(typed)
    return bool(got) and any(got == _normalize(a) for a in accepted)
