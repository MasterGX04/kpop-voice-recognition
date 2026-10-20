// Run with: node gui/web/vocab_review/choice_quiz.test.js
const assert = require("assert");
const { grade, keyAction, optionNote, quizKind } = require("./choice_quiz.js");

const card = { answerIndex: 2, choices: [{}, {}, {}, {}] };

// correct pick -> Good; wrong pick -> Again; the right index is always reported so the page can colour it
assert.deepStrictEqual(grade(card, 2), { correct: true, correctIndex: 2, suggestedRating: "good" });
assert.deepStrictEqual(grade(card, 0), { correct: false, correctIndex: 2, suggestedRating: "again" });
assert.strictEqual(grade({ answerIndex: 0 }, 0).correct, true);   // index 0 is a valid answer, not "no answer"

// before answering: 1-4 pick options 0-3; keys past the option count and non-digits do nothing
assert.deepStrictEqual(keyAction("1", { optionCount: 4, answered: false }), { type: "pick", index: 0 });
assert.deepStrictEqual(keyAction("4", { optionCount: 4, answered: false }), { type: "pick", index: 3 });
assert.strictEqual(keyAction("4", { optionCount: 3, answered: false }), null);   // a 3-option card has no key 4
assert.strictEqual(keyAction("0", { optionCount: 4, answered: false }), null);
assert.strictEqual(keyAction("Enter", { optionCount: 4, answered: false }), null);   // can't accept an unanswered card
assert.strictEqual(keyAction("a", { optionCount: 4, answered: false }), null);

// after answering: digits no longer re-pick; Enter or Space accepts the suggested rating
assert.strictEqual(keyAction("2", { optionCount: 4, answered: true }), null);
assert.deepStrictEqual(keyAction("Enter", { optionCount: 4, answered: true }), { type: "accept" });
assert.deepStrictEqual(keyAction(" ", { optionCount: 4, answered: true }), { type: "accept" });
assert.strictEqual(keyAction("x", { optionCount: 4, answered: true }), null);

// option notes skip missing parts and mark the right answer
assert.strictEqual(optionNote({ reading: "いどむ", gloss: "to challenge", why: "correct", correct: true }),
  "いどむ · to challenge · ✓ correct");
assert.strictEqual(optionNote({ reading: "たのむ", gloss: "to ask", why: "same type of word, around N4", correct: false }),
  "たのむ · to ask · same type of word, around N4");
assert.strictEqual(optionNote({ gloss: "", why: "also uses 上", correct: false }), "also uses 上");

// which tracks get a quiz: cloze and reading, Japanese only, only while the toggle is on
assert.strictEqual(quizKind("cloze", "Japanese", true), "cloze");
assert.strictEqual(quizKind("reading", "Japanese", true), "reading");
assert.strictEqual(quizKind("meaning", "Japanese", true), null);
assert.strictEqual(quizKind("reading", "Korean", true), null);
assert.strictEqual(quizKind("reading", "Japanese", false), null);
assert.strictEqual(quizKind("cloze", "Korean", true), null);

// the Grammar track is always a quiz (no toggle), Japanese only
assert.strictEqual(quizKind("grammar", "Japanese", false), "drill");
assert.strictEqual(quizKind("grammar", "Japanese", true), "drill");
assert.strictEqual(quizKind("grammar", "Korean", true), null);

console.log("choice_quiz tests passed");
