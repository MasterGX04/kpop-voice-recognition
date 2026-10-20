// Run with: node gui/web/vocab_review/quiz_format.test.js
const assert = require("assert");
const { scoreClass, tried, headingText, badgeInfo, trendText } = require("./quiz_format.js");

// score bands: the edges belong to the higher band
assert.strictEqual(scoreClass(10), "high");
assert.strictEqual(scoreClass(8), "high");
assert.strictEqual(scoreClass(7.9), "mid");
assert.strictEqual(scoreClass(5), "mid");
assert.strictEqual(scoreClass(4.9), "low");
assert.strictEqual(scoreClass(0), "low");

// never tried (null summary, or zero attempts as the backend sends it)
const untried = { attempts: 0, first: null, last: null, best: null };
assert.strictEqual(tried(null), false);
assert.strictEqual(tried(untried), false);
assert.ok(headingText(untried).includes("not tried yet"));
assert.strictEqual(badgeInfo(untried).kind, "untried");
assert.ok(badgeInfo(null).text.includes("not translated yet"));

// tried once: no "first" repeated, badge coloured by the single score
const once = { attempts: 1, first: 5.5, last: 5.5, best: 5.5 };
assert.strictEqual(tried(once), true);
assert.strictEqual(headingText(once), "✓ tried 1× · best 5.5 · last 5.5");
assert.strictEqual(badgeInfo(once).text, "✓ translated 1× · best 5.5");
assert.strictEqual(badgeInfo(once).kind, "mid");

// tried several times: heading shows where you started; badge is coloured by the BEST score, not the latest
const many = { attempts: 3, first: 4.0, last: 7.0, best: 9.0 };
assert.strictEqual(headingText(many), "✓ tried 3× · best 9.0 · last 7.0 (first 4.0)");
assert.strictEqual(badgeInfo(many).kind, "high");
assert.ok(badgeInfo(many).title.includes("First 4.0") && badgeInfo(many).title.includes("latest 7.0"));

// a score keeps its decimal even when whole
assert.strictEqual(badgeInfo({ attempts: 2, first: 8, last: 10, best: 10 }).text, "✓ translated 2× · best 10.0");

// trend reads oldest to newest
assert.strictEqual(trendText([{ score: 5.5 }, { score: 7 }, { score: 9.25 }]), "5.5 → 7.0 → 9.3");
assert.strictEqual(trendText([]), "");
assert.strictEqual(trendText(null), "");

console.log("quiz_format.test.js ok");
