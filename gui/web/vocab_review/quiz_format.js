// Pure helpers for the translation quiz's "have I tried this line?" display: the heading text, the badge on the
// flashcard, and the score trend. No DOM access, so they can be unit-tested under node (quiz_format.test.js).
// `summary` is core/translation_log.py's {attempts, first, last, best} (best/last/first are null when never tried).
(function (root) {
  "use strict";

  // Green / amber / red bands, the same ones the quiz result uses.
  function scoreClass(score) {
    return score >= 8 ? "high" : score >= 5 ? "mid" : "low";
  }

  function tried(summary) {
    return !!(summary && summary.attempts > 0);
  }

  // Heading of the quiz panel: "✓ tried 3× · best 9.0 · last 7.5 (first 5.5)", or a nudge when untried.
  function headingText(summary) {
    if (!tried(summary)) return "translate this line yourself (not tried yet)";
    let text = `✓ tried ${summary.attempts}× · best ${summary.best.toFixed(1)} · last ${summary.last.toFixed(1)}`;
    if (summary.attempts >= 2) text += ` (first ${summary.first.toFixed(1)})`;
    return text;
  }

  // The small badge on the flashcard itself: always says whether the line has been translated, coloured by best score.
  function badgeInfo(summary) {
    if (!tried(summary)) {
      return { text: "○ not translated yet", kind: "untried", title: "You have not translated this line yet - click to try" };
    }
    const n = summary.attempts;
    return {
      text: `✓ translated ${n}× · best ${summary.best.toFixed(1)}`,
      kind: scoreClass(summary.best),
      title: `First ${summary.first.toFixed(1)}, latest ${summary.last.toFixed(1)}, best ${summary.best.toFixed(1)} - click to open the quiz`,
    };
  }

  // "5.5 → 7.0 → 9.0" for a line's attempts, oldest first.
  function trendText(history) {
    return (history || []).map((a) => a.score.toFixed(1)).join(" → ");
  }

  const api = { scoreClass, tried, headingText, badgeInfo, trendText };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.QuizFormat = api;
})(typeof window !== "undefined" ? window : globalThis);
