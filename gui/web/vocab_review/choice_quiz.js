// Pure helpers for the multiple-choice cloze (.claude/QUIZ_SUITE_PLAN.md, M2): grading a pick, what a key press means,
// and the note shown under an option once the answer is known. No DOM access, so they run under node
// (choice_quiz.test.js). `card` is core/cloze.py's buildClozeChoiceCard() result: {choices: [{text, reading, gloss,
// why, correct}], answerIndex, ...}.
(function (root) {
  "use strict";

  // Correct -> Good, wrong -> Again, per the plan (M0). Easy is never auto-assigned; the rating row stays available
  // so the user can still pick Hard/Easy by hand.
  function grade(card, pickedIndex) {
    const correct = pickedIndex === card.answerIndex;
    return { correct, correctIndex: card.answerIndex, suggestedRating: correct ? "good" : "again" };
  }

  // What a key press means. `quiz` = {optionCount, answered}. Digits pick an option before the answer is known;
  // Enter/Space accepts the suggested rating afterwards. Anything else (and anything out of range) is ignored.
  function keyAction(key, quiz) {
    if (!quiz.answered) {
      if (/^[1-9]$/.test(key)) {
        const index = Number(key) - 1;
        return index < quiz.optionCount ? { type: "pick", index } : null;
      }
      return null;
    }
    return key === "Enter" || key === " " ? { type: "accept" } : null;
  }

  // "ちょう · to challenge · also uses 挑" - the reading, meaning and why-it-was-offered for one option.
  function optionNote(option) {
    return [option.reading, option.gloss, option.correct ? "✓ correct" : option.why].filter(Boolean).join(" · ");
  }

  // Which quiz (if any) is on screen: the Cloze and Reading tracks have a multiple-choice mode behind the page's toggle
  // (`choiceOn`); the Grammar track is always a quiz. Japanese only (Korean has no distractor or conjugation data yet).
  function quizKind(track, language, choiceOn) {
    if (language !== "Japanese") return null;
    if (track === "grammar") return "drill";           // the Grammar quiz has no toggle: it is always multiple choice
    if (!choiceOn) return null;
    return track === "cloze" ? "cloze" : track === "reading" ? "reading" : null;
  }

  const api = { grade, keyAction, optionNote, quizKind };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.ChoiceQuiz = api;
})(typeof window !== "undefined" ? window : globalThis);
