// Front end for the PyWebView vocab review screen (Milestone 1 of
// .claude/FLASHCARD_WEB_UPGRADE_PLAN.md). Mirrors the old gui/vocab_review.py's behavior:
// JS holds {cards, index, detailCache, filters} and Prev/Next just move `index` and re-render, no
// round trip to Python - the same "stable list, not a destructively-popped queue" design the old
// screen's own docstring called out. Python (gui/vocab_review_api.py) holds no session state;
// every Api call is a fresh, independent DB call.

const state = {
  cards: [],
  index: 0,
  detailCache: {},
  // "study" = FSRS queue, one card at a time from Python (getNextCard) and re-fetched after every
  // rating so an Again card can return this session. "browse" = the old stable list with
  // prev/next/random/show-all/filters, for editing and looking things up, not for scheduling.
  mode: "study",
  filters: {
    language: "Japanese",
    track: "reading",
    showAll: false,
    missingMeaningOnly: false,
    ambiguousOnly: false,
    shuffle: false,
  },
  // Cloze mode (Milestone 5) only - the currently displayed blanked-line card, and whether its
  // answer has been revealed yet. Deliberately not part of `detailCache` (see renderCloze()'s own
  // comment: a fresh random occurrence every time, never cached/pinned).
  currentCloze: null,
  clozeRevealed: false,
  // Multiple-choice cloze (.claude/QUIZ_SUITE_PLAN.md M2): the toggle, and the index picked on the current card
  // (null until answered). Persisted in localStorage only as a per-viewer convenience.
  clozeChoiceOn: true,
  choicePick: null,
  // Reading-track multiple choice (M3): {choices, answerIndex} for the current Reading card, or null.
  readingQuiz: null,
  // Grammar track ("Parse it", core/verb_chain.py): the question on screen and the session's score. No due queue.
  drill: { question: null, right: 0, total: 0, graded: false },
  kata: { question: null, right: 0, total: 0, graded: false, missed: [], misses: {} },
  conn: { question: null, right: 0, total: 0, graded: false, retryLink: null },
  // Selected {group, song} (null = all songs). Per language - songs differ between Japanese and
  // Korean, so switching language clears it. songs = the picker's data for the current language.
  song: null,
  songs: [],
  pickerGroup: null,
};

// Fisher-Yates - reorders whatever cards listQueue() returned (respecting every existing filter,
// so shuffle "just works" on any current or future range/filter combination, e.g. a later
// struggling-words filter) without needing any backend change.
function shuffleArray(arr) {
  const copy = arr.slice();
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function el(id) {
  return document.getElementById(id);
}

function showError(message) {
  const banner = el("error-banner");
  banner.textContent = message;
  banner.hidden = false;
}

function clearError() {
  el("error-banner").hidden = true;
}

async function callApi(name, ...args) {
  const res = await window.pywebview.api[name](...args);
  if (!res.ok) {
    showError(res.error);
    throw new Error(res.error);
  }
  clearError();
  return res.data;
}

function currentCard() {
  return state.cards[state.index] || null;
}

// Set when this window was opened from the Tk lyric box (right-click > Tap along) for ONE lyric - any language,
// no flashcard: {occurrence}. The tap dialog then works on that lyric instead of the current study card.
let tapOnly = null;

async function currentOccurrenceDetail() {
  if (tapOnly) return { occurrence: tapOnly.occurrence };
  const card = currentCard();
  return card ? await getDetail(card) : null;
}

function hasNoMeaning(card) {
  const meaning = card.meaning || {};
  return meaning.status !== "found";
}

function formatBody(card, detail) {
  const lines = [];
  const meaning = card.meaning || {};
  const language = state.filters.language;

  if (language === "Japanese") {
    lines.push(`Reading: ${card.lemmaReading || ""}`);
    if (meaning.status === "found") {
      lines.push(`Meaning: ${(meaning.gloss || []).slice(0, 3).join("; ")}`);
    }
    if (card.cognateForm) {
      lines.push(`Chinese cognate: ${card.cognateForm} (${card.cognatePinyin || ""})`);
    }
  } else {
    if (meaning.status === "found") {
      lines.push(`Meaning: ${(meaning.gloss || []).slice(0, 3).join("; ")}`);
    }
    for (const h of card.hanjaCandidates || []) {
      const gloss = (h.gloss || []).slice(0, 2).join("; ");
      lines.push(`Hanja: ${h.hanja} (${h.pinyin || ""}) — ${gloss}`);
    }
  }

  if (detail && detail.linked && detail.linked.length) {
    const other = language === "Japanese" ? "Korean" : "Japanese";
    lines.push("");
    lines.push(`${other} cognate cousins: ` + detail.linked.map((l) => l.lemma).join(", "));
  }

  return lines.join("\n");
}

async function getDetail(card) {
  const cacheKey = `${state.filters.language}:${card.vocabId}`;
  if (state.detailCache[cacheKey]) return state.detailCache[cacheKey];
  const detail = await callApi("getCardDetail", card.vocabId, state.filters.language, state.song);
  state.detailCache[cacheKey] = detail;
  return detail;
}

function renderHanjaPicker(card) {
  const container = el("hanjaPicker");
  container.innerHTML = "";
  if (state.filters.language !== "Korean") return;

  const candidates = card.hanjaCandidates || [];
  if (!candidates.length) return;

  if (candidates.length >= 2) {
    const note = document.createElement("div");
    note.textContent = "Multiple Hanja candidates - keep only the right one:";
    container.appendChild(note);

    for (const c of candidates) {
      const row = document.createElement("div");
      row.className = "hanja-candidate-row";

      const label = document.createElement("span");
      const gloss = (c.gloss || []).slice(0, 1).join("; ");
      label.textContent = `${c.hanja} (${c.pinyin || ""}) — ${gloss}`;

      const btn = document.createElement("button");
      btn.textContent = "Keep only this";
      btn.addEventListener("click", () => keepOnlyHanja(c.hanjaId));

      row.appendChild(label);
      row.appendChild(btn);
      container.appendChild(row);
    }
  }

  // Shown even for a single candidate - matches the old Tkinter screen's reasoning: a word with
  // only one (wrong) candidate isn't "ambiguous", it's just wrong, and "keep only this" has
  // nothing to contrast against for that case.
  const removeBtn = document.createElement("button");
  removeBtn.textContent = "Remove Hanja entirely (native word)";
  removeBtn.style.marginTop = "6px";
  removeBtn.addEventListener("click", clearHanja);
  container.appendChild(removeBtn);
}

function setRatingRowVisible(visible) {
  document.querySelector(".rating-row").hidden = !visible;
}

// Labels each rating button with its real outcome ("Again <1m", "Good 10m", "Easy 8d") - what
// makes Easy visibly mean something. Fetched for the current card only; a stale response (card
// changed mid-flight) is dropped.
async function refreshIntervalLabels(card) {
  document.querySelectorAll(".rate-interval").forEach((s) => (s.textContent = ""));
  const preview = await callApi(
    "previewIntervals", card.vocabId, state.filters.language, state.filters.track
  );
  if (currentCard() !== card) return;
  document.querySelectorAll(".rate-btn").forEach((btn) => {
    btn.querySelector(".rate-interval").textContent = preview.labels[btn.dataset.rating] || "";
  });
}

// The clip belongs to the card it was started on - stop it the moment a different card (or the
// empty "done" screen) is shown. Keyed by language/vocabId so re-rendering the SAME card (after an
// Edit Meaning, say) doesn't cut its audio off. Fire-and-forget: a failed stop isn't worth a banner.
let lastRenderedCardKey = null;
function stopAudioIfCardChanged(card) {
  const key = card ? `${state.filters.language}:${card.vocabId}` : null;
  if (key !== lastRenderedCardKey) {
    lastRenderedCardKey = key;
    stopPlayback();
  }
}

async function render() {
  const cards = state.cards;
  stopAudioIfCardChanged(cards[state.index] || null);
  updateChoiceToggle();
  el("connPanel").hidden = state.filters.track !== "connect";
  if (state.filters.track === "connect") {
    el("kataPanel").hidden = true;
    el("drillPanel").hidden = true;
    await renderConnect();
    return;
  }
  if (state.filters.track === "grammar") {
    el("kataPanel").hidden = true;
    await renderDrill();
    return;
  }
  el("drillPanel").hidden = true;
  if (state.filters.track === "katakana") {
    await renderKata();
    return;
  }
  el("kataPanel").hidden = true;
  const prevBtn = el("prevBtn");
  const nextBtn = el("nextBtn");
  const randomBtn = el("randomCardBtn");

  if (!cards.length) {
    el("standardView").hidden = false;
    el("clozePanel").hidden = true;
    el("prompt").textContent = state.mode === "study"
      ? "All done for now 2014 nothing left to study."
      : "No words match these filters";
    el("warning").textContent = "";
    el("answerBody").textContent = "";
    el("positionLabel").textContent = "0 / 0";
    el("queueBadge").textContent = "";
    prevBtn.disabled = true;
    nextBtn.disabled = true;
    randomBtn.disabled = true;
    el("hanjaPicker").innerHTML = "";
    setRatingRowVisible(true);
    return;
  }

  const card = currentCard();
  updateSuspendButton();
  highlightSongWord();
  el("positionLabel").textContent = `${state.index + 1} / ${cards.length}`;
  el("queueBadge").textContent = state.mode === "study" ? (card.queueType || "").toUpperCase() : "";
  prevBtn.disabled = state.index <= 0;
  nextBtn.disabled = state.index >= cards.length - 1;
  randomBtn.disabled = cards.length <= 1;

  if (state.filters.track === "cloze") {
    el("standardView").hidden = true;
    el("clozePanel").hidden = false;
    await renderCloze(card);
  } else {
    el("clozePanel").hidden = true;
    el("standardView").hidden = false;
    setSuggestedRating(null);
    const readingQuiz =
      ChoiceQuiz.quizKind(state.filters.track, state.filters.language, state.clozeChoiceOn) === "reading";
    resetReadingQuiz(readingQuiz);
    setRatingRowVisible(!readingQuiz);
    if (readingQuiz) el("prompt").textContent = "…";   // never flash the word before we know the question type
    // The question and the card body load in parallel; the body stays hidden (data-pending) until a choice is made.
    // Toggle off on a Japanese Reading card: type the reading instead of picking it.
    const typedReading = state.filters.track === "reading" && state.filters.language === "Japanese"
      && !state.clozeChoiceOn && !!card.lemmaReading;
    resetReadingTyped(typedReading);
    const gloss = (card.meaning && card.meaning.gloss) || [];
    const choices = readingQuiz
      ? callApi("getQuizQuestion", state.filters.language, card.lemma, card.lemmaReading || "", gloss,
          el("sometimesKatakana").checked ? 0.3 : 0)
          .catch(() => null)
          .then((question) => showReadingQuiz(card, question))
      : null;
    await Promise.all([renderStandard(card), choices]);
  }
}

// Show the question for a Reading card. Three types (core/word_quiz.py): "reading" (word on screen, pick its reading),
// "word" (kana + meaning on screen INSTEAD of the word, pick the kanji) and "falseFriend" (word on screen, pick its real
// Japanese meaning). `question.prompt` replaces the word when it is set; each type hides what would give it away.
function showReadingQuiz(card, question) {
  if (currentCard() !== card) return;   // Prev/Next was clicked while the question was loading
  state.readingQuiz = question;
  if (question) {
    el("standardView").dataset.pending = question.type;
    el("prompt").textContent = question.prompt || cardWord(card);
    el("questionLabel").textContent = question.label;
    el("questionLabel").hidden = false;
    renderChoices(question, el("readingChoiceList"));
    // Hear-first: a "word" question plays the song line the word comes from (its text is hidden), so the answer can
    // be recognised by ear as well as by meaning. Replay / slow buttons stay until the question is answered.
    el("questionAudio").hidden = question.type !== "word";
    if (question.type === "word") {
      // A line pasted from a magazine / manga has no audio: no replay buttons, no autoplay.
      currentOccurrenceDetail().then((detail) => {
        const occ = detail && detail.occurrence;
        if (currentCard() !== card) return;
        if (occ && occ.startChunk == null) el("questionAudio").hidden = true;
        else if (el("questionAutoplay").checked) playQuestionClip(card, 1);
      });
    }
    return;
  }
  // No believable question for this word: show the plain card.
  el("prompt").textContent = cardWord(card);
  el("readingFallbackNote").hidden = false;
  revealReading();
}

// Play the card's own line for a "word" question. Failures (no audio file for the song, say) already show in the error
// banner via callApi; they must not stop the question from being answered.
async function playQuestionClip(card, rate) {
  if (currentCard() !== card) return;
  try {
    await playOccurrenceAudio(0, false, rate);
  } catch (e) { /* shown in the banner; the question still works without sound */ }
}

function cardWord(card) {
  return card.surface || card.lemma;
}

async function renderStandard(card) {
  // While a quiz question is pending the prompt belongs to the question (it may be kana + meaning, not the word).
  if (!el("standardView").dataset.pending) el("prompt").textContent = cardWord(card);
  el("warning").textContent = hasNoMeaning(card)
    ? "⚠ No meaning found - fill one in with Edit Meaning"
    : "";

  renderHanjaPicker(card);
  refreshIntervalLabels(card);

  const detail = await getDetail(card);
  el("answerBody").textContent = formatBody(card, detail);
  renderOccurrenceRow(detail);

  const bridge = await callApi("getCognateBridge", card.vocabId, state.filters.language);
  renderCognateBridge(bridge);

  const kanjiInfo = await callApi("getKanjiInfo", state.filters.language, card.lemma, card.lemmaReading || null);
  if (currentCard() === card) renderKanjiStrip(kanjiInfo);   // the card may have changed during the awaits
}

// Hepburn romanization of katakana (on'yomi), for katakana practice. Unknown characters pass through.
const KATA_BASE = {
  ア: "a", イ: "i", ウ: "u", エ: "e", オ: "o", カ: "ka", キ: "ki", ク: "ku", ケ: "ke", コ: "ko",
  ガ: "ga", ギ: "gi", グ: "gu", ゲ: "ge", ゴ: "go", サ: "sa", シ: "shi", ス: "su", セ: "se", ソ: "so",
  ザ: "za", ジ: "ji", ズ: "zu", ゼ: "ze", ゾ: "zo", タ: "ta", チ: "chi", ツ: "tsu", テ: "te", ト: "to",
  ダ: "da", ヂ: "ji", ヅ: "zu", デ: "de", ド: "do", ナ: "na", ニ: "ni", ヌ: "nu", ネ: "ne", ノ: "no",
  ハ: "ha", ヒ: "hi", フ: "fu", ヘ: "he", ホ: "ho", バ: "ba", ビ: "bi", ブ: "bu", ベ: "be", ボ: "bo",
  パ: "pa", ピ: "pi", プ: "pu", ペ: "pe", ポ: "po", マ: "ma", ミ: "mi", ム: "mu", メ: "me", モ: "mo",
  ヤ: "ya", ユ: "yu", ヨ: "yo", ラ: "ra", リ: "ri", ル: "ru", レ: "re", ロ: "ro", ワ: "wa", ヲ: "o",
  ン: "n", ヴ: "vu",
};
const KATA_SMALL = { ャ: "ya", ュ: "yu", ョ: "yo" };   // combine with an i-row kana: キ+ャ = kya

function katakanaToRomaji(text) {
  let out = "";
  let doubleNext = false;
  const chars = Array.from(text);
  for (let i = 0; i < chars.length; i++) {
    const c = chars[i];
    if (c === "ッ") { doubleNext = true; continue; }
    if (c === "ー") { const m = out.match(/[aiueo]$/); if (m) out += m[0]; continue; }
    let syl = KATA_BASE[c];
    if (syl === undefined) { out += c; continue; }
    const small = KATA_SMALL[chars[i + 1]];
    if (small && syl.endsWith("i")) {
      // shi/chi/ji + ya -> sha/cha/ja; others keep their consonant: ki+ya -> kya
      syl = /^(sh|ch|j)i$/.test(syl) ? syl.slice(0, -1) + small.slice(1) : syl.slice(0, -1) + small;
      i++;
    }
    if (doubleNext) { out += syl.startsWith("ch") ? "t" : syl[0]; doubleNext = false; }
    out += syl;
  }
  return out;
}

// JLPT level of the word + each kanji's level with its kun'yomi and on'yomi side by side
// (.claude/JLPT_LEVEL_STRIP_PLAN.md, M3). Built with textContent so lyric text can never inject markup.
function renderKanjiStrip(info) {
  const box = el("kanjiStrip");
  box.innerHTML = "";
  const kanji = (info && info.kanji) || [];
  if (!info || (!info.jlptLevel && !kanji.length)) {
    box.hidden = true;
    return;
  }
  box.hidden = false;

  const head = document.createElement("div");
  head.className = "kanji-strip-head";
  head.textContent = info.jlptLevel ? `JLPT ${info.jlptLevel} word` : "Not on a JLPT word list";
  box.appendChild(head);

  for (const k of kanji) {
    const row = document.createElement("div");
    row.className = "kanji-row";
    const add = (cls, text) => {
      const span = document.createElement("span");
      span.className = cls;
      span.textContent = text;
      row.appendChild(span);
    };
    add("kanji-char", k.char);
    add("kanji-level", k.level ? `kanji ${k.level}` : "kanji: no level");
    add("kanji-kun", "kun: " + (k.kun.length ? k.kun.join("、").replace(/\./g, "-") : "—"));
    add("kanji-on", "on: " + (k.on.length ? k.on.map((r) => `${r} (${katakanaToRomaji(r)})`).join("、") : "—"));
    box.appendChild(row);
  }
}

// Cloze (Milestone 5): unlike getCardDetail(), deliberately NOT cached - "a random real
// occurrence each review" (confirmed with the user) means even re-visiting the same card via
// Prev/Next should be free to show a different real line next time, not a pinned one.
async function renderCloze(card) {
  state.clozeRevealed = false;
  state.currentCloze = null;
  state.choicePick = null;
  el("clozeAnswer").hidden = true;
  el("clozeUnavailable").hidden = true;
  el("clozeFallbackNote").hidden = true;
  el("choiceList").hidden = true;
  el("choiceList").innerHTML = "";
  el("clozeLine").textContent = "...";
  setSuggestedRating(null);
  setRatingRowVisible(false);

  // Japanese only for now (Korean has no distractor data yet) - the toggle isn't offered for Korean.
  const wantChoice = ChoiceQuiz.quizKind("cloze", state.filters.language, state.clozeChoiceOn) === "cloze";

  const clozeCard = await callApi(
    "getClozeCardDetail", card.vocabId, state.filters.language, card.lemma, state.song, wantChoice
  );
  // The card may have changed (Prev/Next clicked again) while this await was in flight.
  if (currentCard() !== card) return;

  state.currentCloze = clozeCard;
  if (!clozeCard) {
    el("clozeLine").textContent = "";
    el("clozeUnavailable").hidden = false;
    el("revealBtn").hidden = true;
    return;
  }
  el("clozeLine").textContent = "";
  appendRuby(el("clozeLine"), clozeCard.ruby && clozeCard.ruby.line, clozeCard.focusLine || clozeCard.blankedLine);
  paintClozeHints(clozeCard);
  if (clozeCard.choices) {
    el("revealBtn").hidden = true;
    renderChoices(clozeCard, el("choiceList"));
    return;
  }
  el("clozeFallbackNote").hidden = !wantChoice;
  el("revealBtn").hidden = false;
}

// Clues so the blank is not a blind guess: what the whole line means, and what the missing word means.
function paintClozeHints(card) {
  const on = el("clozeHintToggle").checked;
  el("clozeTranslation").hidden = !(on && card && card.translation);
  el("clozeTranslation").textContent = card && card.translation ? `Line: ${card.translation}` : "";
  el("clozeMeaning").hidden = !(on && card && card.gloss);
  el("clozeMeaning").textContent = card && card.gloss ? `Missing word means: ${card.gloss}` : "";
}

function renderChoices(quiz, list) {
  list.innerHTML = "";
  quiz.choices.forEach((choice, index) => {
    const btn = document.createElement("button");
    btn.className = "choice-btn";
    btn.dataset.index = String(index);
    const key = document.createElement("span");
    key.className = "choice-key";
    key.textContent = String(index + 1);
    btn.appendChild(key);
    const kanaSegments = quiz.ruby && quiz.ruby.choices && quiz.ruby.choices[index];   // cloze options carry furigana
    if (kanaSegments) appendRuby(btn, kanaSegments, choice.text);
    else btn.appendChild(document.createTextNode(choice.text));
    btn.addEventListener("click", () => pickChoice(quiz, index));
    list.appendChild(btn);
  });
  list.hidden = false;
}

function setSuggestedRating(rating) {
  document.querySelectorAll(".rate-btn").forEach((btn) =>
    btn.classList.toggle("suggested", btn.dataset.rating === rating)
  );
}

// The quiz on screen right now, if any: {kind: "cloze" | "reading", quiz: {choices, answerIndex, ...}, list}.
function activeQuiz() {
  const kind = ChoiceQuiz.quizKind(state.filters.track, state.filters.language, state.clozeChoiceOn);
  const quiz = kind === "cloze" ? state.currentCloze
    : kind === "reading" ? state.readingQuiz
    : kind === "drill" ? state.drill.question : null;
  if (!quiz || !quiz.choices) return null;
  const listId = kind === "cloze" ? "choiceList" : kind === "reading" ? "readingChoiceList" : "drillChoices";
  return { kind, quiz, list: el(listId) };
}

// Lock the options, colour the right/wrong ones, show each option's note (reading/meaning/why it was offered), then hand
// over to the track's usual reveal + rating row with the suggested rating (correct -> Good, wrong -> Again) outlined.
function pickChoice(quiz, index) {
  const active = activeQuiz();
  if (!active || active.quiz !== quiz || state.choicePick !== null) return;
  state.choicePick = index;
  const result = ChoiceQuiz.grade(quiz, index);
  active.list.querySelectorAll(".choice-btn").forEach((btn, i) => {
    btn.disabled = true;
    if (i === result.correctIndex) btn.classList.add("correct");
    else if (i === index) btn.classList.add("wrong");
    const note = document.createElement("span");
    note.className = "choice-note";
    note.textContent = ChoiceQuiz.optionNote(quiz.choices[i]);
    btn.appendChild(note);
  });
  if (active.kind === "drill") {
    revealDrill(quiz, result.correct);
    return;
  }
  if (active.kind === "cloze") revealCloze();
  else revealReading();
  setSuggestedRating(result.suggestedRating);
}

// Reading card: the answer (reading, meaning, kanji strip) stays hidden until a choice is made.
function revealReading() {
  delete el("standardView").dataset.pending;
  el("questionLabel").hidden = true;
  el("questionAudio").hidden = true;
  const card = currentCard();
  if (card) el("prompt").textContent = cardWord(card);   // a "word" question hid it; the answer shows it again
  setRatingRowVisible(true);
}

// Typed-reading mode: the answer stays hidden until a reading is submitted, then the card is revealed and the
// suggested rating follows the result (same as a multiple-choice pick).
function resetReadingTyped(on) {
  state.readingTyped = on ? { graded: false } : null;
  el("readingTyped").hidden = !on;
  el("readingResult").hidden = true;
  el("readingInput").value = "";
  el("readingInput").readOnly = false;
  el("readingCheck").disabled = false;
  if (on) {
    el("standardView").dataset.pending = "reading";
    setRatingRowVisible(false);
    el("readingInput").focus();
  }
}

async function submitReadingTyped() {
  const t = state.readingTyped;
  const card = currentCard();
  const typed = el("readingInput").value.trim();
  if (!t || t.graded || !card || !typed) return;
  t.graded = true;
  el("readingInput").readOnly = true;
  el("readingCheck").disabled = true;
  let correct;
  try {
    correct = await callApi("checkReadingAnswer", card.lemmaReading, typed);
  } catch (e) {
    t.graded = false;                       // the banner shows the error; let the learner retry
    el("readingInput").readOnly = false;
    el("readingCheck").disabled = false;
    return;
  }
  if (currentCard() !== card) return;       // Prev/Next while grading
  const result = el("readingResult");
  result.hidden = false;
  result.className = `drill-grade ${correct ? "good" : "bad"}`;
  result.textContent = correct ? `Correct - ${card.lemmaReading}` : `Not quite - it is ${card.lemmaReading} (you typed ${typed})`;
  revealReading();
  setSuggestedRating(correct ? "good" : "again");
}

// Set up (or tear down) the Reading card's quiz state before its content is filled in.
function resetReadingQuiz(pending) {
  state.readingQuiz = null;
  state.choicePick = null;
  el("readingChoiceList").hidden = true;
  el("readingChoiceList").innerHTML = "";
  el("readingFallbackNote").hidden = true;
  el("questionLabel").hidden = true;
  el("questionAudio").hidden = true;
  // Until the question type is known, hide as much as the strictest type ("word") does.
  if (pending) el("standardView").dataset.pending = "word";
  else delete el("standardView").dataset.pending;
}

// ---- Grammar quiz ("Parse it"): conjugation questions about the learner's own verbs and adjectives ----
// ---- Connect: pick the connector / join two sentences (core/connect_quiz.py). No queue, session score only ----

// Append a Japanese string to `node` with small kana over its kanji. `segments` is core/furigana.rubySegments (or missing:
// the plain text is used). The kana are always in the page; the toggle only hides them (CSS), so it never reloads.
function appendRuby(node, segments, fallbackText) {
  if (!segments || !segments.length) {
    node.append(fallbackText || "");
    return;
  }
  segments.forEach((seg) => {
    if (!seg.ruby) {
      node.append(seg.text);
      return;
    }
    const ruby = document.createElement("ruby");
    ruby.append(seg.text);
    const rt = document.createElement("rt");
    rt.textContent = seg.ruby;
    ruby.appendChild(rt);
    node.appendChild(ruby);
  });
}

// One furigana setting for the Connect and Cloze tracks: both panels and both checkboxes follow it.
function setFurigana(on) {
  ["connPanel", "clozePanel"].forEach((id) => el(id).classList.toggle("furigana-off", !on));
  ["connFuriganaToggle", "clozeFuriganaToggle"].forEach((id) => { el(id).checked = on; });
}
async function renderConnect() {
  el("standardView").hidden = true;
  el("clozePanel").hidden = true;
  setRatingRowVisible(false);
  el("positionLabel").textContent = "";
  const japanese = state.filters.language === "Japanese";
  el("connEmpty").hidden = japanese;
  if (!japanese) {
    el("connPrompt").textContent = "";
    el("connLabel").textContent = "";
    el("connEnglish").textContent = "";
    el("connChoices").hidden = true;
    el("connTyped").hidden = true;
    return;
  }
  if (!state.conn.question) await loadConnectQuestion();
}

async function loadConnectQuestion() {
  const c = state.conn;
  c.question = null;
  c.graded = false;
  el("connResult").hidden = true;
  el("connNote").textContent = "";
  el("connNext").hidden = true;
  el("connChoices").hidden = true;
  el("connChoices").innerHTML = "";
  el("connTyped").hidden = true;
  el("connPrompt").textContent = "…";
  el("connLabel").textContent = "";
  el("connEnglish").textContent = "";
  // After a miss the next question is a DIFFERENT sentence with the same particle, so the lesson gets a second look in new clothes.
  const retryLink = c.retryLink;
  c.retryLink = null;
  const question = await callApi("getConnectQuestion", el("connMode").value, el("connSource").value, el("connLevel").value, retryLink);
  if (state.filters.track !== "connect") return;
  c.question = question;
  el("connLabel").textContent = question.label;
  const prompt = el("connPrompt");
  prompt.textContent = "";
  appendRuby(prompt, question.ruby && question.ruby.a, question.a);
  prompt.append(question.type === "pick" ? "　＿＿＿　" : document.createElement("br"));
  appendRuby(prompt, question.ruby && question.ruby.b, question.b);
  el("connEnglish").textContent = question.english;
  if (question.type === "pick") {
    const list = el("connChoices");
    question.choices.forEach((choice, index) => {
      const btn = document.createElement("button");
      btn.className = "choice-btn";
      btn.dataset.index = String(index);
      const key = document.createElement("span");
      key.className = "choice-key";
      key.textContent = String(index + 1);
      btn.append(key, document.createTextNode(choice.text));
      const gloss = document.createElement("span");          // what the option means, hideable once it is learned
      gloss.className = "choice-gloss";
      gloss.textContent = choice.gloss;
      btn.appendChild(gloss);
      btn.addEventListener("click", () => pickConnector(index));
      list.appendChild(btn);
    });
    list.hidden = false;
  } else {
    el("connTyped").hidden = false;
    el("connInput").value = "";
    el("connInput").readOnly = false;
    el("connCheck").disabled = false;
    el("connInput").focus();
  }
}

// Gemini writes sentences from the learner's own not-yet-known words; the local tagger keeps only the ones it can confirm.
async function makeConnectSentences() {
  const btn = el("connMake");
  const status = el("connMakeStatus");
  btn.disabled = true;
  status.textContent = " Asking Gemini… (a few seconds)";
  try {
    const r = await callApi("makeConnectSentences");
    const parts = Object.entries(r.byLink).map(([link, n]) => `${link} ${n}`).join(", ");
    status.textContent = ` Added ${r.added} (${r.rejected} dropped by the checker${parts ? "; " + parts : ""}). ${r.total} stored. Pick "My words (Gemini)" in Sentences to use them.`;
  } catch (e) {
    status.textContent = "";              // callApi already put the reason in the banner (no key, rate limit...)
  } finally {
    btn.disabled = false;
  }
}

function finishConnect(correct, resultText) {
  const c = state.conn;
  c.graded = true;
  c.total += 1;
  if (correct) c.right += 1;
  else c.retryLink = c.question.link || null;
  const result = el("connResult");
  result.hidden = false;
  result.className = `drill-grade ${correct ? "good" : "bad"}`;
  result.textContent = resultText;
  el("connScore").textContent = `Session: ${c.right} / ${c.total}`;
  el("connNext").hidden = false;
  el("connNext").textContent = !correct && c.retryLink ? `Another with ${c.retryLink} (Enter)` : "Next (Enter)";
  el("connNext").focus();
}

function pickConnector(index) {
  const c = state.conn;
  const q = c.question;
  if (!q || c.graded || q.type !== "pick") return;
  const buttons = el("connChoices").querySelectorAll(".choice-btn");
  buttons.forEach((btn, i) => {
    btn.disabled = true;
    btn.classList.toggle("correct", i === q.answerIndex);
    btn.classList.toggle("wrong", i === index && i !== q.answerIndex);
    const note = document.createElement("span");
    note.className = "choice-note";
    note.textContent = q.choices[i].why;                   // the meaning line is already on the button (if shown)
    btn.appendChild(note);
  });
  const right = q.choices[q.answerIndex];
  finishConnect(index === q.answerIndex, index === q.answerIndex ? `Correct - ${right.text}` : `Not quite - it is ${right.text}`);
  el("connNote").textContent = q.note || "";
}

async function submitConnectAnswer() {
  const c = state.conn;
  const q = c.question;
  if (!q || c.graded || q.type !== "join") return;
  const typed = el("connInput").value.trim();
  if (!typed) return;
  el("connInput").readOnly = true;
  el("connCheck").disabled = true;
  let correct;
  try {
    correct = await callApi("checkConnectAnswer", q.accepted, typed);
  } catch (e) {
    el("connInput").readOnly = false;           // the banner shows the error; let the learner retry
    el("connCheck").disabled = false;
    return;
  }
  finishConnect(correct, correct ? "Correct - " : "Not quite - ");
  appendRuby(el("connResult"), q.ruby && q.ruby.answer, q.answer);
  if (!correct) el("connResult").append(` (you typed ${typed})`);
  el("connNote").textContent = q.note || "";
}

// ---- Katakana drill: type the romaji (core/katakana_drill.py). Look-alike characters and lyric words, no multiple choice ----
async function renderKata() {
  el("standardView").hidden = true;
  el("clozePanel").hidden = true;
  el("drillPanel").hidden = true;
  el("kataPanel").hidden = false;
  setRatingRowVisible(false);
  el("positionLabel").textContent = "";
  const japanese = state.filters.language === "Japanese";
  el("kataEmpty").hidden = japanese;
  if (!japanese) {
    el("kataPrompt").textContent = "";
    el("kataLabel").textContent = "";
    return;
  }
  if (!state.kata.question) await loadKataQuestion();
}

async function loadKataQuestion() {
  const k = state.kata;
  k.question = null;
  k.graded = false;
  el("kataResult").hidden = true;
  el("kataNote").textContent = "";
  el("kataNext").hidden = true;
  el("kataPrompt").textContent = "…";
  el("kataLabel").textContent = "";
  let question = null;
  // A missed character or word comes back (not straight away, and not every time).
  if (k.missed.length > 1 && Math.random() < 0.35) question = k.missed.shift();
  if (!question) question = await callApi("getKatakanaQuestion", el("kataMode").value);
  if (state.filters.track !== "katakana") return;
  k.question = question;
  el("kataLabel").textContent = question.type === "char" ? "Which sound is this character?" : "Type the romaji";
  el("kataPrompt").textContent = question.prompt;
  const input = el("kataInput");
  input.value = "";
  input.readOnly = false;
  el("kataCheck").disabled = false;
  input.focus();
}

async function submitKataAnswer() {
  const k = state.kata;
  const question = k.question;
  if (!question || k.graded) return;
  const typed = el("kataInput").value.trim();
  if (!typed) return;
  k.graded = true;
  el("kataInput").readOnly = true;
  el("kataCheck").disabled = true;
  let correct;
  try {
    correct = await callApi("checkKatakanaAnswer", question.answer, typed);
  } catch (e) {
    k.graded = false;                       // the banner shows the error; let the learner retry
    el("kataInput").readOnly = false;
    el("kataCheck").disabled = false;
    return;
  }
  k.total += 1;
  if (correct) {
    k.right += 1;
    k.missed = k.missed.filter((q) => q.prompt !== question.prompt);
  } else {
    k.misses[question.prompt] = (k.misses[question.prompt] || 0) + 1;
    if (!k.missed.some((q) => q.prompt === question.prompt)) k.missed.push(question);
  }
  const result = el("kataResult");
  result.hidden = false;
  result.className = `drill-grade ${correct ? "good" : "bad"}`;
  result.textContent = correct ? `Correct - ${question.answer}` : `Not quite - ${question.prompt} is ${question.answer} (you typed ${typed})`;
  el("kataNote").textContent = [question.lemma && `Word: ${question.lemma}`, question.note].filter(Boolean).join("   ");
  el("kataScore").textContent = `Session: ${k.right} / ${k.total}`;
  const trouble = Object.entries(k.misses).sort((a, b) => b[1] - a[1]).slice(0, 8).map(([c, n]) => `${c} \u00d7${n}`).join("   ");
  el("kataTrouble").textContent = trouble ? `Missed this session: ${trouble}` : "";
  el("kataNext").hidden = false;
  el("kataNext").focus();
}

async function renderDrill() {
  el("standardView").hidden = true;
  el("clozePanel").hidden = true;
  el("drillPanel").hidden = false;
  setRatingRowVisible(false);
  el("positionLabel").textContent = "";
  if (state.filters.language !== "Japanese") {
    el("drillEmpty").textContent = "The Grammar quiz is Japanese only for now.";
    el("drillEmpty").hidden = false;
    el("drillPrompt").textContent = "";
    el("drillLabel").textContent = "";
    el("drillChoices").hidden = true;
    el("drillTyped").hidden = true;
    el("drillSteps").hidden = true;
    return;
  }
  el("drillEmpty").textContent = "No verbs or adjectives in your vocabulary can be conjugated yet.";
  if (!state.drill.question) await loadDrillQuestion();     // re-rendering keeps the question you were looking at
}

async function loadDrillQuestion() {
  const level = el("drillLevel").value;
  state.drill.question = null;
  state.drill.graded = false;
  state.choicePick = null;
  el("drillAnswer").hidden = true;
  el("drillGrade").hidden = true;
  el("drillExplainWrap").hidden = true;
  el("drillExplainBody").innerHTML = "";
  el("drillNext").hidden = true;
  el("drillEmpty").hidden = true;
  el("drillChoices").hidden = true;
  el("drillChoices").innerHTML = "";
  el("drillTyped").hidden = true;
  el("drillSteps").hidden = true;
  el("drillGloss").textContent = "";
  el("drillVerbHint").hidden = true;
  el("drillMeaning").hidden = true;
  el("drillLabel").textContent = "";
  el("drillTier").textContent = "";
  el("drillPrompt").textContent = "…";
  el("drillStar").hidden = true;
  const question = await callApi("getGrammarQuestion", level ? Number(level) : null, el("drillFocus").value);
  if (state.filters.track !== "grammar") return;           // moved to another track while it loaded
  state.drill.question = question;
  if (question) renderDrillStar(question);
  if (!question) {
    el("drillPrompt").textContent = "";
    el("drillEmpty").hidden = false;
    return;
  }
  el("drillLabel").textContent = question.label;
  el("drillTier").textContent = question.tier ? `Tier ${question.tier} · ${question.tierName}` : "";
  el("drillPrompt").textContent = question.prompt;
  el("drillGloss").textContent = question.gloss || "";
  renderVerbHint(question);
  const meaning = el("drillMeaning");
  meaning.hidden = !question.meaning;
  meaning.textContent = question.meaning ? `Means: ${question.meaning}` : "";
  if (question.choices) {
    renderChoices(question, el("drillChoices"));
    return;
  }
  // Typed question: the word, then each step to apply, one per line.
  const steps = el("drillSteps");
  steps.innerHTML = "";
  (question.steps || []).forEach((label) => {
    const li = document.createElement("li");
    li.textContent = label;
    steps.appendChild(li);
  });
  renderDrillSteps(question);
  const input = el("drillInput");
  input.value = "";
  input.readOnly = false;
  el("drillCheck").disabled = false;
  el("drillTyped").hidden = false;
  input.focus();
}

// "English only": hide the step list while a typed question is open, so the "Means: ..." line is all you get. Only when
// the question has that English line (some forms have none) - otherwise hiding the steps would leave nothing to go on.
function renderDrillSteps(question) {
  const hide = el("drillEnglishOnlyToggle").checked && !!question.meaning && !state.drill.graded;
  el("drillSteps").hidden = hide;
}

// The star next to the form name: starred forms come up more often (or alone, per the "Starred forms" setting).
function renderDrillStar(question) {
  const btn = el("drillStar");
  btn.hidden = false;
  btn.textContent = question.starred ? "★ Starred" : "☆ Star this form";
  btn.classList.toggle("on", !!question.starred);
}

async function toggleDrillStar() {
  const q = state.drill.question;
  if (!q) return;
  const want = !q.starred;
  await callApi("setFormStarred", q.ops, q.terminal, want);
  q.starred = want;
  renderDrillStar(q);
  if (el("drillStarred").open) loadStarredForms();
}

async function loadStarredForms() {
  const data = await callApi("getStarredForms");
  const body = el("drillStarredBody");
  body.innerHTML = "";
  if (!data.starred.length) {
    body.textContent = "None yet - star a form while answering, or add one below.";
  }
  data.starred.forEach((f) => {
    const row = document.createElement("div");
    row.className = "drill-stats-row";
    const name = document.createElement("span");
    name.textContent = f.label;
    const rm = document.createElement("button");
    rm.textContent = "Unstar";
    rm.addEventListener("click", async () => {
      await callApi("setFormStarred", f.ops, f.terminal, false);
      const q = state.drill.question;
      if (q && q.formKey === f.key) { q.starred = false; renderDrillStar(q); }
      loadStarredForms();
    });
    row.append(name, rm);
    body.appendChild(row);
  });
  const fill = (id, items, first) => {
    const sel = el(id);
    if (sel.options.length) return;                         // filled once
    if (first) sel.add(new Option(first, ""));
    items.forEach((it) => sel.add(new Option(it.label, it.key)));
  };
  fill("starHelper", data.choices.helpers, "(no helper ending)");
  fill("starEnding", data.choices.endings);
}

async function addStarredForm() {
  const helper = el("starHelper").value;
  const ops = helper ? [helper] : [];
  if (el("starNegative").checked && !["must", "mustnt"].includes(helper)) ops.push("negative");
  await callApi("setFormStarred", ops, el("starEnding").value, true);
  loadStarredForms();
}

// Optional note on the verb's type (godan / ichidan / irregular), hidden unless "Show verb type" is ticked.
function renderVerbHint(question) {
  const box = el("drillVerbHint");
  const hint = question && question.verbHint;
  box.hidden = !(hint && el("drillVerbHintToggle").checked);
  if (box.hidden) return;
  box.innerHTML = "";
  const label = document.createElement("strong");
  label.textContent = hint.label;
  box.append(label, " - " + hint.detail);
}

// Typed answer: the backend scores it (sound slips forgiven, a changed grammar point costs points) and tallies each point.
async function submitDrillAnswer() {
  const question = state.drill.question;
  if (!question || question.choices || state.drill.graded) return;
  const typed = el("drillInput").value.trim();
  if (!typed) return;
  state.drill.graded = true;
  el("drillInput").readOnly = true;
  el("drillCheck").disabled = true;
  let grade;
  try {
    grade = await callApi("gradeGrammarAnswer", question.lemma, question.ops, question.terminal, typed);
  } catch (err) {
    state.drill.graded = false;                 // the banner shows the error; let the learner retry
    el("drillInput").readOnly = false;
    el("drillCheck").disabled = false;
    return;
  }
  if (state.drill.question !== question) return;
  showDrillGrade(question, grade);
  renderDrillSteps(question);                   // graded now: show the steps that were hidden
  revealDrill(question, grade.score >= 90, true);
}

function showDrillGrade(question, grade) {
  const box = el("drillGrade");
  box.innerHTML = "";
  box.className = `drill-grade ${grade.score >= 90 ? "good" : grade.score >= 50 ? "mid" : "bad"}`;
  const score = document.createElement("div");
  score.className = "drill-grade-score";
  score.textContent = `${grade.score}%`;
  const msg = document.createElement("div");
  msg.textContent = grade.message;
  const answer = document.createElement("div");
  answer.className = "drill-grade-answer";
  answer.textContent = grade.score === 100 ? grade.surface : `Answer: ${grade.surface}`;
  box.append(score, msg, answer);
  if (grade.wrongPoints.length && grade.verdict !== "empty") {
    const miss = document.createElement("div");
    miss.className = "control-label";
    miss.textContent = `Missed: ${grade.wrongLabels.join(", ")}`;
    box.appendChild(miss);
  }
  box.hidden = false;
}

function renderConjugationExplanation(data) {
  const body = el("drillExplainBody");
  body.innerHTML = "";
  const add = (cls, text) => {
    const d = document.createElement("div");
    if (cls) d.className = cls;
    d.textContent = text;
    body.appendChild(d);
  };
  add("drill-explain-head", data.meaning_en);
  data.steps.forEach((st) => {
    const row = document.createElement("div");
    row.className = "drill-explain-step";
    for (const text of [st.surface, st.en]) {
      const cell = document.createElement("span");
      cell.textContent = text;
      row.appendChild(cell);
    }
    body.appendChild(row);
  });
  if (data.watch_out_en) add("control-label", data.watch_out_en);
  if (data.example && data.example.ja) {        // Traditional Chinese appears only here, as the example's translation
    add("drill-explain-head", data.example.ja);
    add("", data.example.en);
    add("control-label", data.example.zh);
  }
}

async function explainDrillForm(cacheOnly) {
  const q = state.drill.question;
  if (!q) return;
  const btn = el("drillExplain");
  if (!cacheOnly) { btn.disabled = true; btn.textContent = "Asking Gemini…"; }
  try {
    const data = await callApi("explainGrammarForm", q.lemma, q.ops, q.terminal, !!cacheOnly);
    if (state.drill.question !== q) return;
    if (data) {
      renderConjugationExplanation(data);
      btn.hidden = true;
    }
  } catch (err) {
    /* callApi already put the message in the banner (no key, rate limit...) */
  } finally {
    btn.disabled = false;
    btn.textContent = "Explain this form (Gemini)";
  }
}

// After a pick: the word cut into its pieces with what each piece is, how the form is built, and the running score.
function revealDrill(question, correct, typed) {
  state.drill.total += 1;
  if (correct) state.drill.right += 1;
  el("drillScore").textContent = `Session: ${state.drill.right} / ${state.drill.total}`;

  const box = el("drillAnswer");
  box.innerHTML = "";
  const head = document.createElement("div");
  head.className = "control-label";
  head.textContent = `${question.surface} = ${question.lemma} in this form`;
  box.appendChild(head);
  const pieces = document.createElement("div");
  pieces.className = "drill-pieces";
  question.breakdown.forEach((b, i) => {
    const piece = document.createElement("div");
    piece.className = "drill-piece";
    const text = document.createElement("div");
    text.className = "drill-piece-text";
    text.textContent = b.text;
    const label = document.createElement("div");
    label.className = "drill-piece-label";
    label.textContent = i === 0 && b.label === "verb" ? `form of ${question.lemma}` : b.label;
    piece.appendChild(text);
    piece.appendChild(label);
    pieces.appendChild(piece);
  });
  box.appendChild(pieces);
  if (question.notes && question.notes.length) {
    const notes = document.createElement("ul");
    notes.className = "drill-notes";
    question.notes.forEach((n) => {
      const li = document.createElement("li");
      li.textContent = n;
      notes.appendChild(li);
    });
    box.appendChild(notes);
  }
  box.hidden = false;
  el("drillNext").hidden = false;
  el("drillExplainWrap").hidden = false;
  el("drillExplain").hidden = false;
  el("drillExplainBody").innerHTML = "";
  if (typed) {                                   // already tallied by gradeGrammarAnswer; show a saved explanation for free
    if (el("drillStats").open) loadDrillStats();
    explainDrillForm(true);
    return;
  }

  callApi("recordGrammarAnswer", question.points, correct)
    .then(() => { if (el("drillStats").open) loadDrillStats(); })
    .catch(() => { /* the banner already shows it; the quiz keeps going */ });
}

async function loadDrillStats() {
  const rows = await callApi("getGrammarStats");
  const body = el("drillStatsBody");
  body.innerHTML = "";
  if (!rows.length) {
    body.textContent = "Nothing yet - answer a few questions first.";
    return;
  }
  rows.forEach((r) => {
    const row = document.createElement("div");
    row.className = "drill-stats-row";
    const name = document.createElement("span");
    name.textContent = r.label;
    const score = document.createElement("span");
    score.textContent = `${r.right} / ${r.total}  (${Math.round(100 * r.accuracy)}%)`;
    row.appendChild(name);
    row.appendChild(score);
    body.appendChild(row);
  });
}

// The toggle is offered only where a quiz exists: Japanese, on the Cloze or Reading track.
function updateChoiceToggle() {
  const offered = ["cloze", "reading"].includes(state.filters.track) && state.filters.language === "Japanese";
  el("choiceToggleLabel").hidden = !offered;
}

function revealCloze() {
  const c = state.currentCloze;
  if (!c || state.clozeRevealed) return;
  state.clozeRevealed = true;
  el("revealBtn").hidden = true;

  // Japanese only - Korean's Hangul answer already shows its own pronunciation directly, no
  // separate reading needed. The queue card already carries the word's dictionary-form reading
  // (card.lemmaReading, same field the standard Reading/Meaning cards already show) - reused
  // as-is rather than fetched again. Skipped when it's identical to the answer's own text (a
  // kana-only word has nothing extra to add).
  const card = currentCard();
  const reading = card && card.lemmaReading && card.lemmaReading !== c.answerSurface
    ? ` (${card.lemmaReading})`
    : "";
  const parts = [`Answer: ${c.answerSurface}${reading}`];
  if (c.translation && !el("clozeHintToggle").checked) parts.push(c.translation);
  if (c.gloss) parts.push(c.gloss);
  if (c.group && c.song) parts.push(`From ${c.group} — ${c.song}`);
  el("clozeAnswer").innerHTML = parts.map((p) => `<div>${p}</div>`).join("");
  if (c.blankedLine) {                                 // the whole line again, filled in (with furigana)
    const full = document.createElement("div");
    full.className = "cloze-full-line";
    appendRuby(full, c.ruby && c.ruby.full, c.blankedLine.replace("＿＿＿＿", c.answerSurface));
    el("clozeAnswer").insertBefore(full, el("clozeAnswer").children[1] || null);
  }
  el("clozeAnswer").hidden = false;

  setRatingRowVisible(true);
  refreshIntervalLabels(card);
}

function _legHtml(title, bodyHtml) {
  if (!bodyHtml) {
    return `<div class="cognate-leg empty"><h4>${title}</h4>(none)</div>`;
  }
  return `<div class="cognate-leg"><h4>${title}</h4>${bodyHtml}</div>`;
}

function renderCognateBridge(bridge) {
  const container = el("cognateBridge");
  const kanji = (bridge && bridge.kanjiChinese) || [];
  if (bridge && !bridge.cognateForm && kanji.length) {
    // A native (kun'yomi) word: no Chinese cognate as a whole, but each kanji is a Chinese word on its own.
    container.hidden = false;
    const rows = kanji.map((k) => {
      const form = k.traditional && k.traditional !== k.kanji ? `${k.kanji} (${k.traditional})` : k.kanji;
      const gloss = (k.gloss || []).join("; ");
      return `${form} <span class="control-label">(${k.pinyin || "no reading"})</span> ${gloss ? "— " + gloss : "— not a Chinese word on its own"}`;
    });
    container.innerHTML = _legHtml("Chinese, kanji by kanji", rows.join("<br>"));
    return;
  }
  if (!bridge || !bridge.cognateForm) {
    container.hidden = true;
    container.innerHTML = "";
    return;
  }
  container.hidden = false;

  const ja = bridge.japanese;
  const jaHtml = ja ? `${ja.lemma} <span class="control-label">(${ja.lemmaReading || ""})</span>` : null;

  const ko = bridge.korean;
  let koHtml = null;
  if (ko) {
    const rows = (ko.candidates || []).map((c) => {
      const gloss = (c.gloss || []).slice(0, 2).join("; ");
      const mark = c.linked ? " &#9733;" : "";
      return `${c.hanjaForm} (${c.pinyin || ""})${mark} — ${gloss}`;
    });
    koHtml = `${ko.lemma}<br>` + rows.join("<br>");
  } else if (bridge.predictedKorean) {
    // No real Korean word from the user's own vocab is linked - show the predicted hangul,
    // labelled as such. "plausible" = passed the checks but isn't in Korean Wiktionary, so also
    // flagged unconfirmed. The Korean gloss lets you spot meaning drift (大丈夫 -> 대장부).
    const p = bridge.predictedKorean;
    const gloss = (p.gloss || []).slice(0, 1).join("; ");
    const note = p.tier === "plausible" ? "predicted, unconfirmed" : "predicted";
    koHtml = `${p.hangul} <span class="control-label">(${note} · ${p.hanja})</span>`
      + (gloss ? `<br>${gloss}` : "");
  }

  const zh = bridge.chinese;
  const zhHtml = zh
    ? `${(zh.gloss || []).slice(0, 2).join("; ")} <span class="control-label">(${zh.pinyin || ""})</span>`
      + (zh.status === "not_attested" ? " <em>(not attested - Japan-coined)</em>" : "")
    : null;

  container.innerHTML =
    _legHtml("Japanese", jaHtml) + _legHtml("Chinese source", zhHtml) + _legHtml("Korean", koHtml);
}

let lastShownOccurrence = null;   // guards the async timing redraw against a card change

// Grammar panel: local breakdown (core/grammar_breakdown.py, core/korean_grammar_breakdown.py) of the line on show. Fetched
// only while the panel is open - the first call loads the tagger/Kiwi - and refetched when the card changes.
function grammarPartEl(entry) {
  const row = document.createElement("div");
  row.className = `grammar-part ${entry.role}`;
  const surface = document.createElement("span");
  surface.className = "g-surface";
  surface.textContent = entry.surface;
  const gloss = document.createElement("span");
  gloss.className = entry.gloss ? "g-gloss" : "g-none";
  gloss.textContent = entry.gloss || "no gloss";
  row.append(surface);
  // An inflected stem is not a word on its own (담 is really 담다): show the dictionary form beside it.
  if (entry.role === "content" && entry.lemma && entry.lemma !== entry.surface && !entry.lemma.includes("+")) {
    row.append(spanEl("g-lemma", `(${entry.lemma})`));
  }
  row.append(gloss);
  // Same-spelled words the parser cannot tell apart (말: speech / horse / end ...) - context decides.
  if ((entry.alternates || []).length) {
    const alt = spanEl("g-alt", `also: ${entry.alternates.join(" / ")}`);
    alt.title = "Other dictionary words spelled the same - the sentence decides which one is meant";
    row.append(alt);
  }
  // Conjugation form (verbs/adjectives/auxiliaries): the short name inline, the full explanation on hover.
  if (entry.form) {
    const form = document.createElement("span");
    form.className = "g-kind";
    form.textContent = entry.form.split(" (")[0];
    form.title = entry.form;
    row.append(form);
  }
  return row;
}

function renderGrammarBody(data, target) {
  const body = target || el("grammarBody");
  body.textContent = "";
  if (!data || !data.entries.length) {
    body.textContent = "Nothing to break down for this line.";
    return;
  }
  // Japanese comes pre-grouped into head+tail chunks; Korean is already one entry per written syllable group.
  const chunks = data.chunks || data.entries.map((e) => ({ surface: e.surface, head: e, tail: [], label: null }));
  for (const chunk of chunks) {
    const box = document.createElement("div");
    box.className = "grammar-chunk";
    const surface = document.createElement("div");
    surface.className = "grammar-chunk-surface";
    surface.textContent = chunk.surface;
    const parts = document.createElement("div");
    parts.className = "grammar-parts";
    for (const entry of [chunk.head, ...chunk.tail]) parts.append(grammarPartEl(entry));
    box.append(surface, parts);
    if (chunk.label) {
      const label = document.createElement("div");
      label.className = "grammar-label";
      label.textContent = chunk.label;
      box.append(label);
    }
    body.append(box);
  }
}

function spanEl(className, text) {
  const s = document.createElement("span");
  s.className = className;
  s.textContent = text;
  return s;
}

// Gemini's explanation (core/gemini_client.py): translation, one note per piece, then each whole verb/adjective
// phrase in casual and polite. Built with DOM calls, like the local breakdown - model text is never parsed as HTML.
function renderExplanation(data) {
  const body = el("explainBody");
  body.textContent = "";
  if (!data) return;
  const translation = document.createElement("div");
  translation.className = "explain-translation";
  translation.textContent = data.translation || "";
  body.append(translation);
  for (const c of data.chunks || []) {
    const piece = document.createElement("div");
    piece.className = "explain-piece";
    piece.append(spanEl("e-surface", c.surface || ""), spanEl("e-form", c.form || ""));
    if (c.how_it_works) piece.append(spanEl("e-how", c.how_it_works));
    if (c.nuance) piece.append(spanEl("e-nuance", c.nuance));
    body.append(piece);
  }
  if ((data.phrases || []).length) {
    const phrases = document.createElement("div");
    phrases.className = "explain-phrases";
    for (const p of data.phrases) {
      const row = document.createElement("div");
      row.className = "e-phrase";
      row.append(spanEl("e-surface", p.surface || ""), spanEl("e-label", "casual"), document.createTextNode(p.casual || "-"),
        spanEl("e-label", "polite"), document.createTextNode(p.polite || "-"));
      phrases.append(row);
    }
    body.append(phrases);
  }
  el("explainStatus").textContent = data.cached ? "saved answer (no cost)" : "";
}

async function loadSavedExplanation(occ) {
  el("explainBody").textContent = "";
  el("explainStatus").textContent = "";
  try {
    const data = await callApi("explainGrammar", occ.lyricLine, state.filters.language, true);
    if (occ === lastShownOccurrence) renderExplanation(data);
  } catch (e) { /* cache lookup never errors the user */ }
}

async function explainCurrentLine() {
  const occ = lastShownOccurrence;
  if (!occ) return;
  const btn = el("explainBtn");
  btn.disabled = true;
  el("explainStatus").textContent = "Asking Gemini...";
  try {
    const data = await callApi("explainGrammar", occ.lyricLine, state.filters.language, false);
    if (occ === lastShownOccurrence) renderExplanation(data);
  } catch (e) {
    if (occ === lastShownOccurrence) el("explainStatus").textContent = "";   // callApi already showed the error banner
  } finally {
    btn.disabled = false;
  }
}

// Translation quiz: the learner types an English translation, Gemini grades it out of 10. The panel resets on every
// card (the reference translation is only shown after grading, so nothing is spoiled) and is hidden when the line has
// nothing to translate (all English, or English mode).
// Every graded attempt is saved (core/translation_log.py), so the panel shows whether this line was tried before and
// how the scores moved: "tried 3x - best 9.0 - last 7.5" in the heading and the past attempts under the quiz.
const scoreClass = QuizFormat.scoreClass;   // pure helpers live in quiz_format.js (unit-tested under node)

function shortDate(ts) {
  return new Date(ts * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function setQuizSummary(summary) {
  const label = el("quizSummaryText");
  label.textContent = QuizFormat.headingText(summary);
  label.className = QuizFormat.tried(summary) ? "tried" : "";
}

// The badge on the card itself, next to the song name: always says whether this line has been translated, so it is
// visible without opening the quiz. Clicking it opens the quiz panel. Hidden when the line has no quiz (English).
function showTriedBadge(summary) {
  const badge = el("triedBadge");
  const info = QuizFormat.badgeInfo(summary);
  badge.textContent = info.text;
  badge.className = `tried-badge ${info.kind}`;
  badge.title = info.title;
  badge.hidden = false;
}

function openQuizFromBadge() {
  const panel = el("quizPanel");
  if (panel.hidden) return;
  panel.open = true;
  panel.scrollIntoView({ block: "nearest" });
  el("quizInput").focus();
}

function renderQuizHistory(history, target) {
  const box = target || el("quizHistory");
  box.textContent = "";
  if (!history || !history.length) return;
  const trend = document.createElement("div");
  trend.className = "quiz-trend";
  trend.textContent = "Your scores: " + QuizFormat.trendText(history);
  box.append(trend);
  for (const a of history.slice(-8).reverse()) {            // newest first, the last eight
    const row = document.createElement("div");
    row.className = "quiz-attempt";
    const chip = spanEl(`quiz-chip ${scoreClass(a.score)}`, a.score.toFixed(1));
    const answer = spanEl("answer", a.answer.replace(/\s*\n\s*/g, " / "));
    answer.title = a.answer;
    row.append(spanEl("when", shortDate(a.attemptedTs)), chip, answer);
    box.append(row);
  }
}

async function updateQuizPanel(occ) {
  const panel = el("quizPanel");
  panel.hidden = true;
  el("quizInput").value = "";
  el("quizResult").textContent = "";
  el("quizStatus").textContent = "";
  el("quizHistory").textContent = "";
  el("triedBadge").hidden = true;
  setQuizSummary(null);
  try {
    const ok = await callApi("canQuizTranslation", occ.lyricLine, state.filters.language);
    if (!ok || occ !== lastShownOccurrence) return;
    panel.hidden = false;
    const past = await callApi("getTranslationHistory", occ.lyricLine, state.filters.language, occ.group, occ.song);
    if (occ !== lastShownOccurrence) return;
    setQuizSummary(past.summary);
    showTriedBadge(past.summary);
    renderQuizHistory(past.history);
  } catch (e) { /* leave it hidden / unlabelled; callApi already showed any error */ }
}

async function openQuizProgress() {
  const body = el("quizProgressBody");
  body.textContent = "Loading...";
  el("quizProgressDialog").showModal();
  try {
    const p = await callApi("getTranslationProgress", null);
    body.textContent = "";
    if (!p.linesTried) {
      body.textContent = "No translations graded yet - try the quiz on a line.";
      return;
    }
    const stats = document.createElement("div");
    stats.className = "quiz-progress-stats";
    const stat = (value, label) => {
      const d = document.createElement("div");
      const b = document.createElement("b");
      b.textContent = value;
      d.append(b, document.createTextNode(label));
      return d;
    };
    stats.append(stat(p.linesTried, "lines tried"), stat(p.attempts, "attempts"));
    if (p.avgBest !== null) stats.append(stat(p.avgBest.toFixed(1), "average best score"));
    if (p.retriedLines) {
      stats.append(stat(`${p.avgFirst.toFixed(1)} → ${p.avgLast.toFixed(1)}`,
        `first vs latest attempt (${p.retriedLines} retried line${p.retriedLines === 1 ? "" : "s"})`));
    }
    body.append(stats);

    const table = document.createElement("table");
    table.className = "quiz-progress-table";
    const head = table.createTHead().insertRow();
    for (const h of ["Line", "Tries", "First → last", "Best", "Last tried"]) {
      const th = document.createElement("th");
      th.textContent = h;
      head.append(th);
    }
    const tbody = table.createTBody();
    for (const line of p.lines) {
      const row = tbody.insertRow();
      const lineCell = row.insertCell();
      lineCell.textContent = line.lineText.replace(/\s*\n\s*/g, " / ");
      const song = document.createElement("div");
      song.className = "song";
      song.textContent = `${line.group} — ${line.song}`;
      lineCell.append(song);
      row.insertCell().textContent = line.attempts;
      row.insertCell().textContent = line.attempts > 1 ? `${line.first.toFixed(1)} → ${line.last.toFixed(1)}` : line.last.toFixed(1);
      const best = row.insertCell();
      best.append(spanEl(`quiz-chip ${scoreClass(line.best)}`, line.best.toFixed(1)));
      row.insertCell().textContent = shortDate(line.lastTs);
    }
    body.append(table);
  } catch (e) {
    body.textContent = "";
  }
}

function listEl(className, items) {
  const ul = document.createElement("ul");
  ul.className = `quiz-list ${className}`;
  for (const item of items) {
    const li = document.createElement("li");
    li.textContent = item;
    ul.append(li);
  }
  return ul;
}

function renderQuizResult(r, target) {
  const box = target || el("quizResult");
  box.textContent = "";
  const score = document.createElement("div");
  score.className = "quiz-score " + (r.score >= 8 ? "high" : r.score >= 5 ? "mid" : "low");
  score.append(document.createTextNode(r.score.toFixed(1)), spanEl("quiz-outof", " / 10"));
  const feedback = document.createElement("div");
  feedback.className = "quiz-feedback";
  feedback.textContent = r.feedback;
  box.append(score, feedback);
  if ((r.got_right || []).length) box.append(listEl("right", r.got_right));
  if ((r.missed || []).length) box.append(listEl("wrong", r.missed));
  const ref = document.createElement("div");
  ref.className = "quiz-reference";
  ref.append(spanEl("control-label", "A good translation: "), document.createTextNode(r.reference_translation));
  box.append(ref);
}

async function gradeCurrentTranslation() {
  const occ = lastShownOccurrence;
  const answer = el("quizInput").value;
  if (!occ) return;
  if (!answer.trim()) {
    el("quizStatus").textContent = "Type your translation first.";
    return;
  }
  const btn = el("quizGradeBtn");
  btn.disabled = true;
  el("quizStatus").textContent = "Grading...";
  try {
    const result = await callApi("gradeTranslation", occ.lyricLine, state.filters.language, answer,
      occ.group, occ.song, occ.singers || [], occ.lyricId || null);
    if (occ !== lastShownOccurrence) return;
    renderQuizResult(result);
    if (result.saved) {
      setQuizSummary(result.summary);
      showTriedBadge(result.summary);
      renderQuizHistory(result.history);
      el("quizStatus").textContent = "Saved. Edit your answer and grade again to try a better version.";
    } else {
      el("quizStatus").textContent = "Graded, but this attempt could NOT be saved to your progress.";
    }
  } catch (e) {
    if (occ === lastShownOccurrence) el("quizStatus").textContent = "";   // callApi already showed the error banner
  } finally {
    btn.disabled = false;
  }
}

async function refreshGrammarPanel() {
  const panel = el("grammarPanel");
  const occ = lastShownOccurrence;
  if (!occ || !panel.open) return;
  el("grammarBody").textContent = "Loading...";
  loadSavedExplanation(occ);
  try {
    const data = await callApi("getGrammarBreakdown", occ.lyricLine, state.filters.language);
    if (occ === lastShownOccurrence) renderGrammarBody(data);
  } catch (e) { /* callApi already surfaced the error */ }
}

function renderOccurrenceRow(detail) {
  const row = el("occurrenceRow");
  const occ = detail && detail.occurrence;
  if (!occ) {
    lastShownOccurrence = null;
    row.hidden = true;
    el("grammarPanel").hidden = true;
    el("quizPanel").hidden = true;
    el("triedBadge").hidden = true;
    return;
  }
  row.hidden = false;
  // Example sentences from Tatoeba / the learner's own file carry their English with them (lyrics do not).
  el("occurrenceTranslation").textContent = occ.translation || "";
  el("occurrenceTranslation").hidden = !occ.translation;
  // English lyrics have no breakdown; Japanese and Korean do.
  el("grammarPanel").hidden = state.filters.language === "English";
  const hasAudio = occ.startChunk != null;
  el("occurrenceSource").textContent = hasAudio ? `From ${occ.group} — ${occ.song}` : `Read in ${occ.song} (no audio)`;
  ["playAudioBtn", "playLastWordBtn", "tapAlongBtn", "editPausesBtn"].forEach((id) => { el(id).hidden = !hasAudio; });
  // A line with no song clip (Tatoeba / own sentence / pasted text) is read aloud by a neural voice instead (core/sentence_audio.py).
  const speakable = !hasAudio && state.filters.language === "Japanese";
  ["speakBtn", "speakSlowBtn"].forEach((id) => { el(id).hidden = !speakable; });
  el("speakStatus").textContent = "";
  if (speakable) window.pywebview.api.prefetchSentenceAudio(occ.lyricLine);   // so the first click is instant; never shows an error

  // Full lyric as clickable words. Drawn at once from the plain character-count estimate
  // (karaoke.js), then redrawn from the pause-aware timing (core/karaoke_timing.py: label-row
  // pauses + reading-based beats) as soon as the backend answers. Pieces reassemble to the exact
  // text either way, so line breaks survive (CSS white-space: pre-wrap) and nothing is truncated.
  const locale = { Korean: "ko", English: "en" }[state.filters.language] || "ja";
  drawLyricLine(Karaoke.segmentLine(occ.lyricLine, locale));

  const requested = occ;
  const timingArgs = [occ.group, occ.song, occ.startChunk, occ.endChunk, occ.lyricLine,
    occ.singers || [], state.filters.language, occ.lyricId || null];
  callApi("getLineTiming", ...timingArgs).then(async (timing) => {
    if (!timing || !timing.pieces || requested !== lastShownOccurrence) return;
    let pieces = timing.pieces;
    let estimated = false;
    if (timing.unit !== "syllable") {
      // A syllable take was not applied (no take, or only a word take): still fetch the syllables so the kana row and
      // syllable lighting exist. With no take at all they are the estimate; with a word take the word times stay
      // authoritative and a word's kana light together with it.
      const syl = await callApi("getLineTiming", ...timingArgs, "syllable").catch(() => null);
      if (requested !== lastShownOccurrence) return;
      if (syl && syl.pieces) {
        if (timing.tapStatus === "ok") {
          const byWord = syl.pieces.filter((p) => p.isWord);
          let n = 0;
          pieces = timing.pieces.map((p) => {
            if (!p.isWord) return p;
            const match = byWord[n++];
            return match && match.syllables ? { ...p, kanaLabels: match.syllables.map((x) => x.label) } : p;
          });
        } else {
          pieces = syl.pieces;
          estimated = true;
        }
      }
    }
    drawLyricLine(pieces, estimated);
  }).catch(() => { /* keep the estimate drawn above; callApi already surfaced the error */ });
  lastShownOccurrence = occ;
  refreshGrammarPanel();
  updateQuizPanel(occ);

  // Lit words take the first singer's colour from groups.json (the CSS default blue when unknown).
  el("occurrenceLine").style.removeProperty("--singer-color");
  voiceColors = [];
  callApi("getMemberColors", occ.group, occ.singers || []).then((colors) => {
    if (requested !== lastShownOccurrence) return;
    voiceColors = colors || [];
    applyVoiceColors();
  }).catch(() => {});
  callApi("getMemberColor", occ.group, occ.singers || []).then((color) => {
    if (color && requested === lastShownOccurrence) el("occurrenceLine").style.setProperty("--singer-color", color);
  }).catch(() => {});
}

// Kana above kanji while a clip plays - HIDDEN by default so the line can be used for memorisation; the choice is kept for
// the session. The row always takes its space (visibility, not display), so the line never jumps when a clip starts.
function kanaShown() {
  try { return sessionStorage.getItem("showKana") === "1"; } catch (e) { return false; }
}

function applyKanaToggle() {
  el("occurrenceLine").classList.toggle("kana-on", el("kanaToggle").checked);
}

// Where in the clip (0..1) a syllable starts, for click-to-play (the word's own playFraction covers its first syllable).
function syllableFraction(startChunk) {
  const occ = lastShownOccurrence;
  return occ ? Math.min(1, Math.max(0, (startChunk - occ.startChunk) / Math.max(1, occ.endChunk - occ.startChunk))) : 0;
}

function makeSyllableSpan(label, startChunk, className, endChunk) {
  const syl = document.createElement("span");
  syl.className = className;
  syl.textContent = label;
  karaokeWords.push({ span: syl, startChunk, endChunk, state: "off" });
  return syl;
}

// Parallel voices ("||"): voice N is the Nth singer of the card, so its words light in that singer's colour. The colours
// arrive from groups.json after the line is drawn (or the line is redrawn after they arrive): both paths end here.
let voiceColors = [];
function applyVoiceColors() {
  el("occurrenceLine").querySelectorAll(".tok[data-voice]").forEach((span) => {
    const color = voiceColors[Number(span.dataset.voice)];
    if (color) span.style.setProperty("--singer-color", color); else span.style.removeProperty("--singer-color");
  });
}

function drawLyricLine(pieces, estimated = false) {
  const line = el("occurrenceLine");
  line.title = estimated ? "Syllable times are an estimate - tap along to fix them" : "";
  line.classList.toggle("est", estimated);
  line.textContent = "";
  // The wipe needs a real END time. Estimated syllables only pop: a wipe over a guessed length would look sure of itself.
  const endOf = (x) => (estimated || typeof x.endChunk !== "number" ? undefined : x.endChunk);
  karaokeWords = [];
  let lastFraction = 0;
  let lastExact = false;
  let lastVoice = null;                         // parallel voices (core.lyric_text "||") sit side by side on a line, set apart
  for (const seg of pieces) {
    if (!seg.isWord) {
      line.appendChild(document.createTextNode(seg.text));
      if (seg.text.includes("\n")) lastVoice = null;
      continue;
    }
    if (typeof seg.voice === "number") {
      if (lastVoice !== null && seg.voice !== lastVoice) line.appendChild(document.createTextNode("\u3000"));
      lastVoice = seg.voice;
    }
    const span = document.createElement("span");
    span.className = "tok";
    span.title = "Play from here (estimated position)";
    if (typeof seg.voice === "number") span.dataset.voice = String(seg.voice);
    // Syllables: from a syllable view of the timing (each lights on its own time), or the labels of the same word taken
    // from it while a word take rules the times (they then light together with the word).
    const syls = seg.syllables && seg.syllables.length ? seg.syllables
      : (seg.kanaLabels ? seg.kanaLabels.map((label) => ({ label, startChunk: seg.startChunk })) : null);
    const joined = syls ? syls.map((x) => x.label).join("") : "";
    const splitKana = !!syls && syls.length > 1 && seg.text === joined;      // a kana word: lights syllable by syllable
    const kanaAbove = !!syls && seg.text !== joined && /[\u4e00-\u9fff]/.test(seg.text);   // a kanji word: kana over it
    if (splitKana) {
      span.classList.add("split");
      syls.forEach((x, k) => {
        const syl = makeSyllableSpan(x.label, x.startChunk, "syl", endOf(x));
        syl.addEventListener("click", (event) => {
          if (k === 0 || String(window.getSelection()).length) return;      // the first syllable is the word's own click
          event.stopPropagation();
          playOccurrenceAudio(syllableFraction(x.startChunk), false);
        });
        span.appendChild(syl);
      });
    } else if (kanaAbove) {
      span.classList.add("has-kana", "inner");        // the kana row and the written word light themselves
      const kana = document.createElement("span");
      kana.className = "kana";
      syls.forEach((x) => kana.appendChild(makeSyllableSpan(x.label, x.startChunk, "syl", endOf(x))));
      span.append(kana, makeSyllableSpan(seg.text, seg.startChunk, "syl", endOf(seg)));
    } else {
      span.textContent = seg.text;
    }
    if (splitKana) span.classList.add("inner");
    // playFraction (pause-aware timing) already includes a lead-in that never reaches back into the
    // previous line; the plain-estimate fallback has none, so it gets the default lead.
    const exact = seg.playFraction !== undefined;
    const from = exact ? seg.playFraction : seg.fraction;
    span.addEventListener("click", () => {
      if (String(window.getSelection()).length) return;   // the user is selecting text to copy, not asking to play
      playOccurrenceAudio(from, exact);
    });
    line.appendChild(span);
    // Only words with real chunk info (core/karaoke_timing) can light up; the plain-estimate fallback has none.
    // A kana word that lights syllable by syllable has no word-level light of its own.
    if (!splitKana && !kanaAbove) karaokeWords.push({ span, startChunk: seg.startChunk, endChunk: endOf(seg), state: "off" });
    lastFraction = from;
    lastExact = exact;
  }
  el("playLastWordBtn").dataset.fraction = String(lastFraction);
  el("playLastWordBtn").dataset.exact = lastExact ? "1" : "";
  applyVoiceColors();
  if (karaokePlay) paintKaraoke(currentKaraokeChunk());   // a redraw mid-clip (timing arrived late) keeps the lit state
}

// Copying part of the lyric: every word is its own element (and a kanji word is a flex column with the kana row above
// it), so the browser's own copy puts a line break after each word. Rebuild the text from the selected DOM instead -
// words joined with nothing between them, the kana row left out - so the only line breaks are the ones in the lyric.
function lyricTextOfRange(range) {
  const fragment = range.cloneContents();
  fragment.querySelectorAll(".kana").forEach((node) => node.remove());
  return fragment.textContent;
}

document.addEventListener("copy", (event) => {
  const selection = window.getSelection();
  if (!selection || selection.rangeCount !== 1 || selection.isCollapsed) return;
  const range = selection.getRangeAt(0);
  if (!el("occurrenceLine").contains(range.commonAncestorContainer)) return;   // only a selection inside the lyric
  event.clipboardData.setData("text/plain", lyricTextOfRange(range));
  event.preventDefault();
});

// Karaoke highlight (K1 + K2, .claude/KARAOKE_PLAN.md). The audio plays in the Python process, so the page runs its
// own clock from what playOccurrenceAudio returns (Karaoke.chunkAt). Each word lights when the clock reaches its
// start chunk and stays lit until the clip ends. Row starts are exact (hand-timed labels); a word inside a row is
// an even-tempo estimate - that is what the "Edit pauses" route is for. `?debug` shows the live chunk readout.
const KARAOKE_DEBUG = /[?&]debug\b/.test(location.search);
let karaokeWords = [];         // [{span, startChunk, lit}] for the line on screen
let karaokePlay = null;        // {play, startedAt} while a clip is running
let karaokeFrame = 0;
let karaokeOnFrame = null;     // called with the clock's chunk (null when stopped/over) on every repaint
let karaokeOnEnd = null;       // called once when a clip ends on its own (never when it is stopped)

function currentKaraokeChunk() {
  return karaokePlay ? Karaoke.chunkAt(karaokePlay.play, performance.now() - karaokePlay.startedAt) : null;
}

function paintKaraoke(chunk) {
  for (const w of karaokeWords) {
    // "off" (not sung yet) -> "wipe" (being sung: the fill sweeps across, math in Karaoke.wipeProgress) -> "on" (lit to
    // the end of the clip). Words without an end time (estimates) skip "wipe" and pop.
    const p = Karaoke.wipeProgress(w.startChunk, w.endChunk, chunk);
    const state = p === null ? (Karaoke.isLit(w.startChunk, chunk) ? "on" : "off") : (p >= 1 ? "on" : p > 0 ? "wipe" : "off");
    if (state !== w.state) {                  // toggle only on a state change
      w.state = state;
      w.span.classList.toggle("lit", state === "on");
      w.span.classList.toggle("wiping", state === "wipe");
      if (state !== "wipe") w.span.style.removeProperty("--p");
    }
    if (state === "wipe") w.span.style.setProperty("--p", (p * 100).toFixed(1) + "%");   // the one thing that moves per frame
  }
  if (karaokeOnFrame) karaokeOnFrame(chunk);
  el("occurrenceLine").classList.toggle("playing", chunk !== null);   // unsung words dim only while a clip runs
  const readout = el("karaokeDebug");
  if (readout && KARAOKE_DEBUG) {
    readout.hidden = false;
    readout.textContent = chunk === null ? "chunk -" : `chunk ${chunk.toFixed(1)}`;
  }
}

function karaokeTick() {
  const chunk = currentKaraokeChunk();
  paintKaraoke(chunk);
  if (chunk === null) {                       // clip over
    karaokePlay = null;
    karaokeFrame = 0;
    const done = karaokeOnEnd;                // the clip ran out by itself (not stopped): tell the tap tool
    karaokeOnEnd = null;
    if (done) done();
    return;
  }
  karaokeFrame = requestAnimationFrame(karaokeTick);
}

function startKaraoke(play, roundTripMs) {
  stopKaraoke();
  // When did the audio really start? The server stamped the moment play() ran (same machine, same epoch as
  // Date.now()), so the clock starts exactly there. Without a stamp, assume half the bridge round trip ago.
  const sinceStart = play.startedAtMs ? Math.max(0, Date.now() - play.startedAtMs) : roundTripMs / 2;
  karaokePlay = { play, startedAt: performance.now() - sinceStart };
  karaokeFrame = requestAnimationFrame(karaokeTick);
}

function stopKaraoke() {
  karaokeOnEnd = null;
  if (karaokeFrame) cancelAnimationFrame(karaokeFrame);
  karaokeFrame = 0;
  karaokePlay = null;
  paintKaraoke(null);
}

// Every way a clip can end early (new card, rating, dialog) goes through here.
function stopPlayback() {
  stopKaraoke();
  window.pywebview.api.stopAudio();
}

// Pause editor: add/remove the author's pause markers on the lyric being shown, saved straight to that
// song's lyrics file (core/lyric_file.py) - works for any song, not only the one the Tk app has open. The
// visible stand-in below must match core.lyric_text.EDITOR_PAUSE_GLYPH (the stored marker is invisible).
const PAUSE_GLYPH = String.fromCharCode(0x25BE);

// Live preview: which words land in which label row for the text as currently edited (not saved). A wrong
// guess shows up at once - a word in the wrong row, an empty row - and a ▾ where the singer pauses fixes it.
let pausePreviewTimer = null;

function schedulePausePreview() {
  clearTimeout(pausePreviewTimer);
  pausePreviewTimer = setTimeout(refreshPausePreview, 250);
}

async function refreshPausePreview() {
  const occ = lastShownOccurrence;
  const summary = el("pausePreviewSummary");
  const list = el("pausePreview");
  if (!occ) return;
  const res = await window.pywebview.api.previewPauseEdit(
    occ.group, occ.song, occ.startChunk, occ.endChunk, occ.singers || [], state.filters.language,
    el("pauseEditInput").value);
  list.textContent = "";
  if (!res.ok || !res.data) {
    summary.textContent = "";
    return;
  }
  const { rows, markers, rowCount } = res.data;
  const needed = rowCount - 1;
  const complete = markers === needed;
  summary.className = "pause-summary " + (complete ? "ok" : "guess");
  summary.textContent = complete
    ? `${rowCount} label rows · ${markers} pauses marked - every pause is marked, so these rows are exact.`
    : `${rowCount} label rows · ${markers} of ${needed} pauses marked - unmarked pauses are GUESSED. `
      + "Add a ▾ wherever the singer pauses (or a row boundary the guess missed).";
  rows.forEach((row, i) => {
    const li = document.createElement("li");
    const when = document.createElement("span");
    when.className = "when";
    when.textContent = `${row.start}–${row.end} (${row.seconds}s)  `;
    li.appendChild(when);
    li.appendChild(document.createTextNode(row.words || "(no words in this row)"));
    if (!row.words) li.className = "empty";
    list.appendChild(li);
  });
}

function showPauseEditError(message) {
  const box = el("pauseEditError");
  box.textContent = message || "";
  box.hidden = !message;
}

async function openPauseEditor() {
  const occ = lastShownOccurrence;
  if (!occ) return;
  // Called directly (not callApi): a failure belongs in the dialog, not the page banner behind it.
  const res = await window.pywebview.api.getLyricForPauseEdit(
    occ.group, occ.song, occ.lyricId || null, occ.lyricLine);
  if (!res.ok) {
    showError(res.error);
    return;
  }
  stopPlayback();
  el("pauseEditSource").textContent = `${occ.group} — ${occ.song}`;
  el("pauseEditInput").value = res.data.text;
  showPauseEditError("");
  el("pauseEditDialog").showModal();
  el("pauseEditInput").focus();
  refreshPausePreview();
}

function insertPauseGlyph() {
  const box = el("pauseEditInput");
  box.setRangeText(PAUSE_GLYPH, box.selectionStart, box.selectionEnd, "end");
  box.focus();
  schedulePausePreview();
}

// Tap along (.claude/KARAOKE_PLAN.md Part 5): hit Space as each word is sung. A tap reads the same page clock the
// highlight uses (currentKaraokeChunk), so any constant clock-vs-audio offset cancels out here; the server measures
// and removes the human reaction lag (saveTaps) from the taps on exact row-start words.
const tap = { timing: null, take: null, chips: [], phase: "idle", countTimer: 0, token: 0, unit: "syllable", rate: 1,
              preview: null, replayStarts: null, edit: null };
const LATIN_UNIT = /^[A-Za-z]+(?:['’][A-Za-z]+)*$/;
const HELD_BEAT = /^ー$/;

// With "tap ー っ ん" off, those beats are never asked for: the take steps over them (they keep their estimate).
// Beats the take steps over by itself: っ ん unless "tap っ ん" is ticked, and held vowels (ー, the う of じょう, the い of
// せい) while "held vowels" is ticked - they are sung as the syllable before, not tapped again.
function tapHolds() { return tapEl("tapHolds").checked; }
function foldHeld() { return tapEl("tapHeld").checked; }
function isHoldChip(i) {
  const chip = tap.chips[i];
  return chip !== undefined && ((chip.classList.contains("hold") && !tapHolds()) || (chip.classList.contains("held") && foldHeld()));
}
function autoSkipHolds() {
  while (tap.take && !tap.take.done && isHoldChip(tap.take.next)) tap.take.skip();
}

function tapEl(id) { return el(id); }

function setTapError(message) {
  const box = tapEl("tapError");
  box.textContent = message || "";
  box.hidden = !message;
}

// One chip per tap index, laid out like the lyric (line breaks kept). A split kanji gets a chip per kana part.
function renderTapChips(timing) {
  const line = tapEl("tapLine");
  line.textContent = "";
  tap.chips = [];
  for (const seg of timing.pieces) {
    if (!seg.isWord) {
      line.appendChild(document.createTextNode(seg.text));
      continue;
    }
    if (timing.unit === "syllable" && seg.syllables) {
      // One chip per sung beat (ー and っ count like ひ・と・つ). The written word sits small above its kana when it
      // differs (恋 over こ い); an English word stays ONE wide pill.
      const group = document.createElement("span");
      group.className = "tap-word";
      const joined = seg.syllables.map((x) => x.label).join("");
      if (seg.text && seg.text !== joined) {
        const caption = document.createElement("span");
        caption.className = "tap-kanji";
        caption.textContent = seg.text;
        group.appendChild(caption);
      }
      for (const syl of seg.syllables) {
        const chip = document.createElement("span");
        chip.className = "tap-chip" + (LATIN_UNIT.test(syl.label) ? " word-chip" : "") + (syl.hold || syl.held ? (HELD_BEAT.test(syl.label) || syl.held ? " held" : " hold") : "");
        chip.textContent = syl.label;
        group.appendChild(chip);
        tap.chips.push(chip);
      }
      if (seg.squeeze) {
        const btn = document.createElement("span");
        btn.className = "tap-squeeze" + (seg.squeeze === "on" ? " on" : "");
        btn.dataset.word = seg.text;
        btn.textContent = "∩";
        btn.title = seg.squeeze === "on"
          ? `The last vowel of ${seg.text} is sung squeezed into the syllable before it (listed in data/compressed_words.txt). Click to remove it from the list.`
          : `Click if the last vowel of ${seg.text} is sung squeezed into the syllable before it (nai, tai, ai): it will be skipped when tapping, for every song.`;
        group.appendChild(btn);
      }
      line.appendChild(group);
      continue;
    }
    const parts = seg.parts && seg.parts.length > 1 ? seg.parts : [null];
    parts.forEach((part, k) => {
      const chip = document.createElement("span");
      chip.className = "tap-chip" + (k > 0 ? " sub" : "");
      chip.textContent = k === 0 ? seg.text : `(${part.reading})`;
      line.appendChild(chip);
      tap.chips.push(chip);
    });
  }
}

function paintTapChips() {
  const entries = tap.take ? tap.take.entries() : [];
  tapEl("tapProgress").textContent = tap.take && tap.phase !== "idle"
    ? `${tap.take.tappedCount()} tapped of ${tap.chips.length}` : `${tap.chips.length} taps in this line`;
  tap.chips.forEach((chip, i) => {
    const entry = entries[i];
    chip.classList.toggle("tapped", !!entry && entry.chunk !== null);
    chip.classList.toggle("skipped", !!entry && entry.chunk === null);
    chip.classList.toggle("next", tap.phase === "record" && i === entries.length);
    const slot = editSlots() ? tap.edit.timing.slots[i] : null;       // the fine-tune view: where each beat comes from
    if (slot) chip.dataset.source = slot.source;
    else chip.removeAttribute("data-source");
    chip.classList.toggle("editable", !!slot);
    chip.classList.toggle("selected", !!slot && tap.edit.selected === i);
  });
}

function setTapPhase(phase) {
  tap.phase = phase;
  const recording = phase === "count" || phase === "record";
  tapEl("tapStart").hidden = recording;
  tapEl("tapCancel").hidden = !recording;
  tapEl("tapStart").textContent = phase === "idle" ? "Start take" : "Retake";
  tapEl("tapReplay").hidden = recording || !tap.edit;
  tapEl("tapClear").hidden = !(tap.timing && tap.timing.tapStatus === "ok" && tap.timing.tapUnit === tap.unit) || recording;
  document.querySelectorAll("#tapDialog input[type=radio], #tapDialog input[type=checkbox]").forEach((box) => { box.disabled = recording; });
  if (recording) tapEl("tapDialog").focus();      // so Space taps instead of clicking a button
  updateTapButtons();
  updateNudgeBar();
  paintTapChips();
}

function tapRecording() { return tap.phase === "count" || tap.phase === "record"; }

// The fine-tune pass works on `tap.edit` while a take is finished or a saved take is showing; never while recording.
function editSlots() {
  return tap.edit && !tapRecording() && tap.edit.timing.slots && tap.edit.timing.slots.length === tap.chips.length;
}

function updateTapButtons() {
  tapEl("tapSave").hidden = tapRecording() || !(tap.phase === "done" || (tap.edit && tap.edit.dirty));
  tapEl("tapSave").textContent = tap.phase === "done" ? "Keep & save take" : "Save nudges";
}

// A saved take as an editable state: its corrected anchors, with the raw taps it came from (null for takes saved
// before raw taps were kept). Null when no saved take applies to the unit being viewed.
function savedTakeEdit(timing) {
  if (!timing || timing.tapStatus !== "ok" || timing.tapUnit !== tap.unit || timing.unit !== tap.unit || !timing.anchors) return null;
  return { anchors: { ...timing.anchors }, timing, raw: timing.raw || null, dirty: false, selected: null, start0: 0 };
}

function updateNudgeBar() {
  const show = !!editSlots();
  tapEl("tapNudgeHint").hidden = !show;
  const picked = show && tap.edit.selected !== null;
  tapEl("tapNudge").hidden = !picked;
  if (!picked) return;
  const slot = tap.edit.timing.slots[tap.edit.selected];
  const occ = lastShownOccurrence;
  const locked = slot.source === "row";
  tapEl("tapNudgeBeat").textContent = slot.label;
  tapEl("tapNudge").querySelectorAll("button[data-nudge]").forEach((b) => { b.disabled = locked; });
  tapEl("tapNudgeReset").disabled = slot.source !== "tapped";
  const secs = ((slot.startChunk - occ.startChunk) * 40 / 1000).toFixed(2);
  tapEl("tapNudgeInfo").textContent = locked
    ? `locked to the label row start (${secs} s into the clip) - your labels are exact`
    : `${slot.source === "tapped" ? "tapped" : "estimated"}, ${secs} s into the clip`;
}

function describeSavedTake(timing) {
  if (timing.tapStatus === "ok") {
    const other = timing.tapUnit !== tap.unit ? ` (it is a ${timing.tapUnit} take; you are viewing ${tap.unit}s)` : "";
    const edited = timing.tapRemapped ? ` The words were edited since: ${timing.tapDropped} tapped word(s) lost their tap (re-tap them); the rest were carried over.` : "";
    return `A saved ${timing.tapUnit} take is applied to this card${other} - ${Math.round(timing.tapLag * 40)} ms of tap lag was removed.${edited}`;
  }
  if (timing.tapStatus === "stale") return "A saved take exists but the words changed since and none of its tapped words survive, so it is NOT applied. Tap again to replace it.";
  return "No saved take: word times inside a row are an even-tempo estimate.";
}

// (Re)load the card's timing for the chosen tap unit and redraw the chips, pace hint and legend.
async function loadTapTiming() {
  const occ = lastShownOccurrence;
  const res = await window.pywebview.api.getLineTiming(occ.group, occ.song, occ.startChunk, occ.endChunk,
    occ.lyricLine, occ.singers || [], state.filters.language, occ.lyricId || null, tap.unit);
  if (!res.ok || !res.data) {
    showError(res.ok ? "This card has no audio span to tap along to." : res.error);
    return false;
  }
  tap.timing = res.data;
  tap.take = null;
  tap.preview = null;
  tap.edit = savedTakeEdit(res.data);
  renderTapChips(res.data);
  const { fastest, suggestedRate } = res.data.pace;
  tapEl("tapPace").textContent = `Busiest stretch: about ${fastest} taps per second at normal speed (an average - real bursts are faster).`
    + (suggestedRate < 1 ? ` Suggested speed: ${suggestedRate}x.` : " Normal speed should be fine.");
  tapEl("tapLegend").textContent = res.data.unit === "syllable"
    ? "Round chips = one syllable each. Small chips are held vowels (ー, the う of じょう) and っ / ん: they are skipped for you unless you tick 'tap っ ん' / untick 'held vowels count as one'. A wide dashed pill = a whole English word, ONE tap."
    : "One tap per word (a kana part of a split kanji counts as its own).";
  tapEl("tapCount").textContent = "";
  tapEl("tapStatus").textContent = describeSavedTake(res.data);
  tapEl("tapResult").textContent = "";
  setTapError("");
  setTapPhase("idle");
  return true;
}

async function openTapAlong() {
  const occ = lastShownOccurrence;
  if (!occ) return;
  stopPlayback();
  tap.rate = 1;
  document.querySelector('#tapDialog input[name=tapRate][value="1"]').checked = true;
  document.querySelector(`#tapDialog input[name=tapUnit][value="${tap.unit}"]`).checked = true;
  tapEl("tapSource").textContent = `${occ.group} — ${occ.song}`;
  tapEl("tapDialog").style.setProperty("--singer-color", el("occurrenceLine").style.getPropertyValue("--singer-color") || "#2e86de");
  if (await loadTapTiming()) tapEl("tapDialog").showModal();
}

function cancelTapTimers() {
  tap.token += 1;                                  // invalidates a pending count-in
  clearTimeout(tap.countTimer);
  clearTimeout(auditionTimer);
  endReplay();
}

// Replay: the chips light syllable by syllable at the NEW times (the take with your lag removed), while the clip
// plays at the speed you tapped at. Chips that were tapped show how far they moved from the old estimate.
function endReplay() {
  tap.replayStarts = null;
  karaokeOnFrame = null;
  tap.chips.forEach((chip) => chip.classList.remove("replay-lit"));
}

function showTapShifts() {
  tap.chips.forEach((chip) => { chip.removeAttribute("data-delta"); chip.classList.remove("big-shift"); });
  if (!tap.preview || !tap.edit || !tap.edit.timing.slots) return;
  const now = Karaoke.unitStarts(tap.edit.timing);
  const before = Karaoke.unitStarts(tap.preview.estimate);
  tap.edit.timing.slots.forEach((slot, i) => {
    if (slot.source !== "tapped" || now[i] === undefined || !tap.chips[i]) return;   // a row start is exact; an estimate is unchanged
    const ms = Math.round((now[i] - before[i]) * 40);
    if (Math.abs(ms) < 5) return;                   // a tap that agrees with the estimate
    tap.chips[i].dataset.delta = (ms > 0 ? "+" : "") + ms;
    tap.chips[i].classList.toggle("big-shift", Math.abs(ms) >= 200);
  });
}

// Plays the line with the chips lighting at the take's CURRENT times (nudges included), from `fraction` of the clip.
async function playTapView(fraction = 0) {
  if (!tap.edit || tapRecording()) return;
  endReplay();
  const token = tap.token;
  tap.replayStarts = Karaoke.unitStarts(tap.edit.timing);
  karaokeOnFrame = (chunk) => {
    tap.chips.forEach((chip, i) => chip.classList.toggle("replay-lit", chunk !== null && Karaoke.isLit(tap.replayStarts[i], chunk)));
  };
  try {
    await playOccurrenceAudio(fraction, fraction > 0, tap.rate);
  } catch (e) {
    endReplay();
    return;
  }
  if (token !== tap.token) endReplay();
}

function replayTake() { return playTapView(0); }

// ---- Fine-tune pass (T6): click a beat, nudge it by 40 ms steps, hear it. Nudges edit the lag-CORRECTED chunks, so
// saving them goes through saveCorrectedTake (no second lag subtraction).
const NUDGE_STEP_CHUNKS = 1;                          // 40 ms
const NUDGE_BIG_CHUNKS = 5;                           // 200 ms
const AUDITION_LEAD_MS = 300;                         // real time before the beat that the audition starts
const AUDITION_DELAY_MS = 300;                        // a held arrow key auditions once, when it settles
let auditionTimer = 0;

function selectBeat(i) {
  if (!editSlots() || i === null || i === undefined || i < 0) return;
  const edit = tap.edit;
  edit.selected = edit.selected === i ? null : i;
  edit.start0 = edit.timing.slots[i].startChunk;
  updateNudgeBar();
  paintTapChips();
  tapEl("tapDialog").focus();                         // keys go to the dialog, never to a button
  if (edit.selected !== null) scheduleAudition(i);
}

function scheduleAudition(index) {
  clearTimeout(auditionTimer);
  auditionTimer = setTimeout(() => auditionBeat(index), AUDITION_DELAY_MS);
}

function auditionBeat(index) {
  const edit = tap.edit;
  const occ = lastShownOccurrence;
  if (!edit || !occ || !editSlots() || !edit.timing.slots[index]) return Promise.resolve();
  const spanLength = Math.max(1, occ.endChunk - occ.startChunk);
  const leadChunks = (AUDITION_LEAD_MS * tap.rate) / 40;
  const fraction = Math.min(1, Math.max(0, (edit.timing.slots[index].startChunk - leadChunks - occ.startChunk) / spanLength));
  return playTapView(fraction);
}

// One nudge at a time, in order: a held arrow key queues them instead of racing the server.
function nudgeSelected(deltaChunks) {
  const edit = tap.edit;
  if (!edit || edit.selected === null) return Promise.resolve();
  const index = edit.selected;
  edit.chain = (edit.chain || Promise.resolve()).then(() => applyNudge(edit, index, deltaChunks)).catch((e) => setTapError(String(e)));
  return edit.chain;
}

function showNudgeNote(text) {
  tapEl("tapNudgeInfo").textContent = text;
}

async function applyNudge(edit, index, deltaChunks) {
  const occ = lastShownOccurrence;
  if (tap.edit !== edit || !occ) return;
  const res = await window.pywebview.api.nudgeTake(occ.group, occ.song, occ.startChunk, occ.endChunk, occ.lyricLine,
    occ.singers || [], state.filters.language, occ.lyricId || null, edit.anchors, tap.unit, index, deltaChunks);
  if (tap.edit !== edit) return;
  if (!res.ok) {
    setTapError(res.error);
    return;
  }
  setTapError("");
  const { status, anchors, timing } = res.data;
  if (status === "moved" || status === "reset") {
    edit.anchors = anchors;
    edit.timing = timing;
    edit.dirty = true;
    showTapShifts();
    updateTapButtons();
    updateNudgeBar();
    paintTapChips();
    const slot = timing.slots[index];
    const moved = Math.round((slot.startChunk - edit.start0) * 40);
    showNudgeNote(status === "reset" ? "back to the estimate"
      : `${moved > 0 ? "+" : ""}${moved} ms from where it was when you picked it, ${((slot.startChunk - occ.startChunk) * 40 / 1000).toFixed(2)} s into the clip`);
    scheduleAudition(index);
  } else if (status === "locked") {
    showNudgeNote("locked to the label row start - your labels are exact, so this beat does not move");
  } else {
    showNudgeNote(deltaChunks === null ? "nothing to reset - this beat is already the estimate"
      : "at its limit: a beat stays inside its own label row and never passes the tapped beat next to it");
  }
}

// Keys for the fine-tune pass. Returns true when the key was used.
function handleNudgeKey(event) {
  const edit = tap.edit;
  if (!edit || edit.selected === null || !editSlots()) return false;
  const big = event.shiftKey ? NUDGE_BIG_CHUNKS : NUDGE_STEP_CHUNKS;
  if (event.code === "ArrowLeft") nudgeSelected(-big);
  else if (event.code === "ArrowRight") nudgeSelected(big);
  else if (event.code === "Backspace" || event.code === "Delete") nudgeSelected(null);
  else if (event.code === "Space") auditionBeat(edit.selected);
  else if (event.code === "Escape") selectBeat(edit.selected);
  else return false;
  event.preventDefault();
  event.stopImmediatePropagation();
  return true;
}

// Count-in metronome: 3 low clicks, then a higher one on GO, which is when the clip starts. Scheduled on the audio
// clock up front (a setTimeout per click would wobble by tens of ms); the popup numbers follow on setTimeout.
const COUNT_BEAT_MS = 650;
let clickAudio = null;

function scheduleCountInClicks() {
  if (!tapEl("tapClicks").checked) return;
  try {
    clickAudio = clickAudio || new AudioContext();
    if (clickAudio.state === "suspended") clickAudio.resume();
    const t0 = clickAudio.currentTime + 0.05;
    [880, 880, 880, 1320].forEach((freq, k) => {
      const osc = clickAudio.createOscillator();
      const gain = clickAudio.createGain();
      const at = t0 + (k * COUNT_BEAT_MS) / 1000;
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.0001, at);
      gain.gain.exponentialRampToValueAtTime(0.6, at + 0.005);
      gain.gain.exponentialRampToValueAtTime(0.0001, at + 0.09);
      osc.connect(gain).connect(clickAudio.destination);
      osc.start(at);
      osc.stop(at + 0.1);
    });
  } catch (e) {
    // No audio device or the browser refused: the visual count-in still works.
  }
}

function showCountBeat(text) {
  const box = tapEl("tapCount");
  box.textContent = text;
  box.classList.remove("beat");
  void box.offsetWidth;                            // restart the pop animation
  box.classList.add("beat");
}

async function beginTake() {
  if (!guardUnsavedTake("retake")) return;                        // a new take would replace the unsaved one
  cancelTapTimers();
  stopPlayback();
  const token = tap.token;
  tap.take = Karaoke.newTake(tap.chips.length);
  tap.preview = null;
  tap.edit = null;                                   // a new take replaces whatever was being fine-tuned
  showTapShifts();                                   // clears the last take's shift marks
  autoSkipHolds();
  tapEl("tapResult").textContent = "";
  setTapError("");
  setTapPhase("count");
  if (tap.rate < 1) {                                // build the slowed clip now, not after the count-in
    const occ = lastShownOccurrence;
    tapEl("tapCount").textContent = "…";
    const prepared = await window.pywebview.api.prepareSlowClip(occ.group, occ.song, occ.startChunk, occ.endChunk, tap.rate);
    if (token !== tap.token) return;
    if (!prepared.ok) {
      setTapError(prepared.error);
      setTapPhase("idle");
      tapEl("tapCount").textContent = "";
      return;
    }
  }
  scheduleCountInClicks();
  for (const n of [3, 2, 1]) {
    showCountBeat(String(n));
    await new Promise((resolve) => { tap.countTimer = setTimeout(resolve, COUNT_BEAT_MS); });
    if (token !== tap.token) return;               // restarted or closed during the count-in
  }
  showCountBeat("GO");
  setTapPhase("record");
  try {
    await playOccurrenceAudio(0, false, tap.rate);
  } catch (e) {
    setTapPhase("idle");
    return;
  }
  if (token !== tap.token) return;
  karaokeOnEnd = () => finishTake();               // the clip ran out: whatever was not tapped stays estimated
  setTimeout(() => { if (token === tap.token && tap.phase === "record") tapEl("tapCount").textContent = ""; }, 500);
}

// Throw a take away mid-way (count-in or recording): nothing is saved, the audio stops, and the dialog goes back to
// where it was before Start take - a saved take, if any, is shown again - ready for an instant retry.
async function cancelTake() {
  if (!tapRecording()) return;
  cancelTapTimers();
  stopPlayback();
  tapEl("tapCount").textContent = "";
  tap.take = null;
  await loadTapTiming();
  tapEl("tapResult").textContent = "Take cancelled - nothing was saved.";
}

// Does the take agree with the label rows? Each row's first beat should land on the row start (gap ~0 once your
// reaction lag is removed). The red +/- numbers on the chips are something else: how far a beat moved from the ESTIMATE.
function describeRowCheck(gaps) {
  if (!gaps || gaps.length < 2) return "";
  const worstMs = Math.round(Math.max(...gaps.map((g) => Math.abs(g))) * 40);
  const list = gaps.map((g) => `${Math.round(g * 40)}`).join(", ");
  return `Row check: your taps agree with the labelled row starts to within ${worstMs} ms (per row: ${list} ms).`
    + (worstMs > 400 ? " That is more than a reaction time - the taps and the labels disagree." : "");
}

async function finishTake() {
  if (tap.phase !== "record") return;
  cancelTapTimers();
  stopPlayback();
  tapEl("tapCount").textContent = "";
  const tapped = tap.take.tappedCount();
  tap.preview = null;
  tapEl("tapResult").textContent = `${tapped} of ${tap.chips.length} tapped.` +
    (tapped ? " Replaying it now - keep it, or Retake." : " Nothing was tapped - Retake.");
  setTapPhase(tapped ? "done" : "idle");
  tapEl("tapStart").textContent = "Retake";
  if (!tapped) return;
  const occ = lastShownOccurrence;
  const token = tap.token;
  const res = await window.pywebview.api.previewTaps(occ.group, occ.song, occ.startChunk, occ.endChunk,
    occ.lyricLine, occ.singers || [], state.filters.language, occ.lyricId || null, tap.take.taps(), tap.unit, tap.rate);
  if (token !== tap.token || tap.phase !== "done") return;      // retaken or closed meanwhile
  if (!res.ok) {
    setTapError(res.error);
    return;
  }
  tap.preview = res.data;
  tap.edit = { anchors: res.data.anchors, timing: res.data.timing, raw: tap.take.taps(), lag: res.data.lag, dirty: false,
               selected: null, start0: 0 };
  setTapPhase("done");
  tapEl("tapResult").textContent += " " + describeRowCheck(res.data.rowCheck);
  const moved = res.data.timing.reassigned;
  if (moved) tapEl("tapResult").textContent += ` Your taps put ${moved} beat${moved === 1 ? "" : "s"} in a different label row than your ▾ markers say - the taps win.`;
  showTapShifts();
  replayTake();
}

function onTapKey(event) {
  if (el("tapUnsavedDialog").open) return;                        // the warning has its own buttons and Esc
  if (tapEl("tapDialog").open && !tapRecording() && handleNudgeKey(event)) return;
  if (tapEl("tapDialog").open && event.code === "Escape" && !tapRecording() && tapUnsaved()) {
    event.preventDefault();                                       // Esc must not silently drop a take either
    guardUnsavedTake("close");
    return;
  }
  if (!tapEl("tapDialog").open || (tap.phase !== "record" && tap.phase !== "count")) return;
  if (event.code === "Escape") {                   // Esc while recording = cancel the take, not close the dialog
    event.preventDefault();
    cancelTake();
    return;
  }
  event.preventDefault();
  if (event.repeat || tap.phase !== "record") return;
  if (event.code === "Space") {
    if (tap.take.tap(currentKaraokeChunk())) {
      autoSkipHolds();
      paintTapChips();
      if (tap.take.done) finishTake();
    }
  } else if (event.code === "Tab") {
    if (tap.take.skip()) {
      autoSkipHolds();
      paintTapChips();
      if (tap.take.done) finishTake();
    }
  } else if (event.code === "Backspace") {
    let popped = tap.take.undo();
    // Beats skipped for you are not something to undo: keep stepping back until a real tap is removed.
    while (popped && popped.chunk === null && isHoldChip(popped.index)) popped = tap.take.undo();
    paintTapChips();
  } else if (event.code === "KeyR") {
    beginTake();
  }
}

async function saveNudgedTake() {
  const occ = lastShownOccurrence;
  const edit = tap.edit;
  const fresh = tap.phase === "done" && tap.take && tap.preview;     // a new take keeps ITS raw taps; a saved one keeps its own
  const res = await window.pywebview.api.saveCorrectedTake(occ.group, occ.song, occ.startChunk, occ.endChunk,
    occ.lyricLine, occ.singers || [], state.filters.language, occ.lyricId || null, edit.anchors, tap.unit,
    fresh ? tap.rate : null, fresh ? tap.take.taps() : null, fresh ? tap.preview.lag : null);
  if (!res.ok) {
    setTapError(res.error);
    return;
  }
  setTapError("");
  tap.timing = res.data.timing;
  tap.edit = savedTakeEdit(res.data.timing);
  tapEl("tapStatus").textContent = describeSavedTake(res.data.timing);
  tapEl("tapResult").textContent = "Saved your fine-tuned take (the raw taps are kept beside it).";
  setTapPhase("idle");
  tapEl("tapStart").textContent = "Retake";
  showTapShifts();
  renderOccurrenceRow(await currentOccurrenceDetail());
}

async function saveTapTake() {
  const occ = lastShownOccurrence;
  if (!occ) return;
  if (tap.edit && tap.edit.dirty) return saveNudgedTake();
  if (!tap.take) return;
  const res = await window.pywebview.api.saveTaps(occ.group, occ.song, occ.startChunk, occ.endChunk,
    occ.lyricLine, occ.singers || [], state.filters.language, occ.lyricId || null, tap.take.taps(), tap.unit, tap.rate);
  if (!res.ok) {
    setTapError(res.error);
    return;
  }
  const { lag, spread, measured, timing } = res.data;
  const lagMs = Math.round(lag * 40 / tap.rate);      // real reaction time: song-time lag / playback speed
  const rowStartTaps = Object.keys(tap.timing.rowStarts || {}).filter((i) => tap.take.taps()[i] !== undefined).length;
  tapEl("tapResult").textContent = measured
    ? `Saved. Your tap lag was ${lagMs} ms (measured on ${rowStartTaps} row-start words, steady to within ${Math.round(spread * 40)} ms) and has been removed.`
    : `Saved. Fewer than two row-start words were tapped, so a typical ${lagMs} ms lag was assumed - tap the first word of every row to measure yours.`;
  tap.timing = timing;
  tap.edit = savedTakeEdit(timing);
  tapEl("tapStatus").textContent = describeSavedTake(timing);
  setTapPhase("idle");
  showTapShifts();
  tapEl("tapSave").hidden = true;
  tapEl("tapStart").textContent = "Retake";
  const detail = await currentOccurrenceDetail();
  renderOccurrenceRow(detail);                     // the card behind now highlights from the saved take
}

// Unsaved work in the tap dialog: a finished take that was never kept, or nudges that were never saved. Closing (Close,
// Esc) or starting another take would lose it, so those ask first.
function tapUnsaved() {
  if (tapRecording()) return false;
  if (tap.phase === "done" && tap.take && tap.take.tappedCount() > 0) return true;
  return !!(tap.edit && tap.edit.dirty);
}

function tapUnsavedWhat() {
  return tap.phase === "done" && tap.take && tap.take.tappedCount() > 0
    ? `a finished take (${tap.take.tappedCount()} taps)` : "nudges you made to the saved take";
}

// Returns true when it is fine to go on (nothing to lose); otherwise opens the warning and returns false.
function guardUnsavedTake(afterSave) {
  if (!tapUnsaved()) return true;
  tapEl("tapUnsavedText").textContent = `Not saved yet: ${tapUnsavedWhat()}. Continuing now will lose that work.`
    + " Save it first - or discard it on purpose.";
  tap.afterSave = afterSave;
  el("tapUnsavedDialog").showModal();
  return false;
}

function requestTapClose() {
  if (guardUnsavedTake("close")) el("tapDialog").close();
}

async function clearTapTake() {
  const occ = lastShownOccurrence;
  if (!occ) return;
  const res = await window.pywebview.api.saveTaps(occ.group, occ.song, occ.startChunk, occ.endChunk,
    occ.lyricLine, occ.singers || [], state.filters.language, occ.lyricId || null, {}, tap.unit, tap.rate);
  if (!res.ok) {
    setTapError(res.error);
    return;
  }
  tap.timing = res.data.timing;
  tap.edit = savedTakeEdit(tap.timing);
  tapEl("tapStatus").textContent = describeSavedTake(tap.timing);
  tapEl("tapResult").textContent = "Saved take cleared.";
  setTapPhase("idle");
  const detail = await currentOccurrenceDetail();
  renderOccurrenceRow(detail);
}

// "Split kanji to hiragana": a pause can fall INSIDE a kanji word (Doughnut: Sana sings 恋 as こ ... い across two
// label rows). Select the kanji (or put the cursor in/next to it) and press the button: it appends the kana
// reading as 《こい》 right after the kanji - the lyric text stays 恋, the 《》 part is timing-only (core/lyric_text).
// Then put the cursor between こ and い and insert a pause: 恋《こ▾い》. Saved with the lyric, so it travels with it.
const KANJI_CHARS = "\\u4e00-\\u9fff\\u3005\\u3006\\u30f6";
const KANJI_RUN = new RegExp(`[${KANJI_CHARS}]+`, "g");
const KANJI_ONLY = new RegExp(`^[${KANJI_CHARS}]+$`);
const READING_OPEN_GLYPH = String.fromCharCode(0x300A);
const READING_CLOSE_GLYPH = String.fromCharCode(0x300B);

function kanjiRunToSplit(box) {
  const { selectionStart: a, selectionEnd: b, value } = box;
  if (a === b) {                                   // no selection: the kanji run touching the cursor
    for (const m of value.matchAll(KANJI_RUN)) {
      if (m.index <= a && a <= m.index + m[0].length) return [m.index, m.index + m[0].length];
    }
    return null;
  }
  return KANJI_ONLY.test(value.slice(a, b)) ? [a, b] : null;
}

async function splitKanjiAtCursor() {
  const box = el("pauseEditInput");
  const span = kanjiRunToSplit(box);
  if (!span) {
    showPauseEditError("Select a kanji word (or put the cursor on it) first.");
    return;
  }
  const [a, b] = span;
  if (box.value[b] === READING_OPEN_GLYPH) {
    showPauseEditError("That kanji already has a reading - edit the " + READING_OPEN_GLYPH + "..." + READING_CLOSE_GLYPH + " part directly.");
    return;
  }
  const res = await window.pywebview.api.getKanjiReading(box.value.slice(a, b));
  if (!res.ok || !res.data) {
    showPauseEditError(res.ok ? "No kana reading found for that word." : res.error);
    return;
  }
  showPauseEditError("");
  box.setRangeText(READING_OPEN_GLYPH + res.data + READING_CLOSE_GLYPH, b, b, "end");
  // Park the cursor after the first kana so one Ctrl+Space puts the pause there.
  box.setSelectionRange(b + 2, b + 2);
  box.focus();
  schedulePausePreview();
}

async function savePauseEditor() {
  const occ = lastShownOccurrence;
  if (!occ) return;
  const res = await window.pywebview.api.savePauseMarkers(
    occ.group, occ.song, occ.lyricId || null, occ.lyricLine, el("pauseEditInput").value);
  if (!res.ok) {
    showPauseEditError(res.error);       // keep the dialog open so the edit isn't lost
    return;
  }
  el("pauseEditDialog").close();
  const detail = await currentOccurrenceDetail();
  renderOccurrenceRow(detail);           // re-fetches the timing, which now sees the new markers
}

async function playOccurrenceAudio(startFraction = 0, exact = false, rate = 1) {
  const detail = await currentOccurrenceDetail();
  const occ = detail && detail.occurrence;
  if (!occ || occ.startChunk == null) return;   // a line pasted from a magazine / manga has no audio
  stopKaraoke();
  const sent = performance.now();
  const play = await callApi("playOccurrenceAudio", occ.group, occ.song, occ.startChunk, occ.endChunk,
    startFraction, exact, rate);
  if (play) startKaraoke(play, performance.now() - sent);
}

async function speakOccurrence(slow) {
  const detail = await currentOccurrenceDetail();
  const occ = detail && detail.occurrence;
  if (!occ || occ.startChunk != null) return;
  el("speakStatus").textContent = "Making the audio...";
  try {
    await callApi("speakSentence", occ.lyricLine, slow);
    el("speakStatus").textContent = "";
  } catch (e) { el("speakStatus").textContent = ""; }   // callApi already showed the banner
}

async function loadNextStudyCard() {
  const f = state.filters;
  const card = await callApi("getNextCard", f.language, f.track, state.song, f.shuffle);
  state.cards = card ? [card] : [];
  state.index = 0;
  state.detailCache = {};
  await render();
}

function applyModeVisibility() {
  const browse = state.mode === "browse";
  const triage = state.mode === "triage";
  const addText = state.mode === "addtext";
  const drill = ["grammar", "katakana", "connect"].includes(state.filters.track);     // these quizzes have no queue, so none of the queue chrome applies
  el("browseFilters").hidden = !browse || drill;
  el("browseNav").hidden = !browse || drill;
  el("reshuffleBtn").hidden = !browse || drill;
  if (!browse || drill) el("songWords").hidden = true;
  el("triagePanel").hidden = !triage || drill;
  el("addTextPanel").hidden = !addText || drill;
  // The study-card chrome is meaningless on the triage list, the add-text form and the Grammar quiz.
  el("queueBadge").hidden = triage || addText || drill;
  el("studyActions").hidden = triage || addText || drill;
  if (triage || addText || drill) {
    el("standardView").hidden = true;
    el("clozePanel").hidden = true;
    setRatingRowVisible(false);
  }
}

// ---- Triage: bulk "I already know this" / suspend for the most frequent untouched words ----
async function loadTriage() {
  const rows = await callApi("listTriageCandidates", state.filters.language, 150);
  const list = el("triageList");
  list.innerHTML = "";
  for (const r of rows) {
    const row = document.createElement("label");
    row.className = "triage-row";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.dataset.vocabId = r.vocabId;
    row.appendChild(box);
    const cells = [r.surface || r.lemma, r.reading || "", r.gloss || "", `${r.occurrences}\u00d7`];
    ["lemma", "reading", "gloss", "count"].forEach((cls, i) => {
      const span = document.createElement("span");
      span.className = cls;
      span.textContent = cells[i];
      row.appendChild(span);
    });
    list.appendChild(row);
  }
  el("triageCount").textContent = rows.length ? `${rows.length} words` : "Nothing left to triage.";
}

// ---- Add text: paste magazine / manga / book Japanese, parse it, add the new words as audio-less cards ----
// (.claude/TEXT_INTAKE_PLAN.md M3). Parsing and saving are core.text_intake / core.text_store behind parseText/addText.
let addTextParsed = null;   // the last parseText result for the text now in the box
let addTextManualNames = [];   // names typed in by hand for the text now in the box (not saved until "Save")
let addTextLastText = "";

function initAddText() {
  const jp = state.filters.language === "Japanese";
  el("addTextStatus").textContent = jp ? "" : "Add text is Japanese only - switch Language to Japanese.";
  el("addTextParseBtn").disabled = !jp;
  try { el("addTextSource").value = el("addTextSource").value || localStorage.getItem("addTextSource") || ""; } catch (e) { /* storage unavailable */ }
  if (jp) { loadMyNames(); loadKanaRules(); }
}

function addTextSection(title, count) {
  const h = document.createElement("h3");
  h.textContent = count == null ? title : `${title} (${count})`;
  return h;
}

function addTextChoiceSelect() {
  const select = document.createElement("select");
  for (const [value, label] of [["add", "Add"], ["skip", "Skip card"], ["known", "I know it"]]) {
    const o = document.createElement("option");
    o.value = value;
    o.textContent = label;
    select.appendChild(o);
  }
  return select;
}

// Spelling rules (core/lemma_overrides.py). The tagger wrote a kana word under the wrong lemma (とうとう -> 蕩々, つき -> 突き). "use kana"
// keeps the kana; "spelling..." lists every way to write the sound, each with its own meaning, and the learner picks the one the text
// means. A rule belongs to the lemma the TAGGER produced and only applies to text typed in kana, so homophones are untouched.
// Offered only when that can change anything: the text itself was typed in kana.
function kanaRuleButton(w) {
  const hasKanji = (t) => /[㐀-鿿]/.test(t || "");
  const box = document.createElement("span");
  box.className = "kana-actions";
  if (!w.reading || hasKanji(w.surface)) return box;
  const key = w.overriddenFrom || w.lemma;          // what the tagger produced: the rule's key
  const rerun = async () => { await parseAddText(); loadKanaRules(); };
  const mk = (text, title, onClick) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "kana-btn";
    b.textContent = text;
    b.title = title;
    b.addEventListener("click", async () => { try { await onClick(b); } catch (e) { /* banner shown */ } });
    box.appendChild(b);
    return b;
  };
  if (w.overriddenFrom) {
    mk(`back to ${w.overriddenFrom}`, "Remove the spelling rule for this word", async () => { await callApi("deleteLemmaOverride", key); await rerun(); });
  } else if (hasKanji(w.lemma)) {
    mk("use kana", `Keep ${w.reading} as the card instead of ${w.lemma}. Only affects ${w.lemma}, only when typed in kana.`,
       async () => { await callApi("saveLemmaOverride", key, w.reading); await rerun(); });
  }
  mk("spelling...", "Pick which word this sound means", async (btn) => {
    const row = btn.closest(".add-text-row");
    const open = row.nextElementSibling;
    if (open && open.classList.contains("spelling-options")) { open.remove(); return; }
    const options = await callApi("lemmaOptions", w.lemma, w.reading);
    const panel = document.createElement("div");
    panel.className = "spelling-options";
    panel.appendChild(spanEl("control-label", `Ways to write ${w.reading} (the rule only affects ${key}):`));
    for (const o of options) {
      const opt = document.createElement("button");
      opt.type = "button";
      opt.className = "spelling-opt" + (o.current ? " current" : "") + (o.everyday ? "" : " rare");
      opt.append(spanEl("lemma", o.kana ? `${o.lemma} (kana)` : o.lemma), spanEl("gloss", o.gloss.length ? o.gloss.join("; ") : "(no single meaning)"));
      opt.addEventListener("click", async () => {
        try {
          if (o.current) { panel.remove(); return; }
          if (o.lemma === key) await callApi("deleteLemmaOverride", key); else await callApi("saveLemmaOverride", key, o.lemma);
          await rerun();
        } catch (e) { /* banner shown */ }
      });
      panel.appendChild(opt);
    }
    row.after(panel);
  });
  return box;
}

// "Load a JLPT level": Preview (writes nothing) then Load. Load is only enabled for the level just previewed.
let levelLoadPreviewed = null;
function describeLevelLoad(r, done) {
  const head = done ? `Loaded ${r.added} new ${r.level} cards.` : `${r.level}: ${r.total} words - ${r.added} new, ${r.existing} already have a card.`;
  const miss = r.unresolved.length ? ` Not found in the dictionary (add them with Add text): ${r.unresolved.join(" ")}` : "";
  return head + miss;
}
async function levelLoadRun(apply) {
  const level = el("levelLoadSelect").value;
  el("levelLoadStatus").textContent = apply ? "Loading..." : "Checking...";
  let r;
  try { r = await callApi("levelLoad", level, apply); } catch (e) { el("levelLoadStatus").textContent = ""; return; }
  levelLoadPreviewed = apply ? null : level;
  el("levelLoadApplyBtn").disabled = apply || r.added === 0;
  el("levelLoadStatus").textContent = describeLevelLoad(r, apply);
  if (apply) { try { await loadQueue(); } catch (e) { /* banner shown */ } }
}

async function loadKanaRules() {
  const list = el("addTextKanaRulesList");
  let rows;
  try { rows = await callApi("listLemmaOverrides"); } catch (e) { return; }
  el("addTextKanaRulesSummary").textContent = `Kana rules (${rows.length})`;
  list.textContent = "";
  for (const r of rows) {
    const row = document.createElement("div");
    row.className = "add-text-name-row";
    const del = document.createElement("button");
    del.textContent = "Delete";
    del.addEventListener("click", async () => {
      try { await callApi("deleteLemmaOverride", r.lemma); await loadKanaRules(); } catch (e) { /* banner shown */ }
    });
    row.append(spanEl("lemma", `${r.kana}  (not ${r.lemma})`), del);
    list.appendChild(row);
  }
  if (!rows.length) list.appendChild(spanEl("control-label", "No kana rules yet."));
}

async function parseAddText() {
  const text = el("addTextInput").value;
  el("addTextResult").textContent = "";
  addTextParsed = null;
  if (!text.trim()) { el("addTextStatus").textContent = "Paste some text first."; return; }
  if (text !== addTextLastText) addTextManualNames = [];       // typed-in names belong to one text
  addTextLastText = text;
  el("addTextStatus").textContent = "Parsing...";
  let data;
  try { data = await callApi("parseText", text, addTextManualNames); } catch (e) { el("addTextStatus").textContent = ""; return; }
  addTextParsed = data;
  el("addTextStatus").textContent = "";
  renderAddTextResult(data);
}

function renderAddTextResult(data) {
  const result = el("addTextResult");
  result.textContent = "";
  for (const c of data.changes) {
    const note = document.createElement("div");
    note.className = "add-text-note";
    const hex = (ch) => "U+" + ch.codePointAt(0).toString(16).toUpperCase();
    note.textContent = `Changed ${c.from} (${hex(c.from)}) to ${c.to} (${hex(c.to)}): the Chinese-only form to the Japanese form, so it can be read. They look almost the same but are different characters.`;
    result.appendChild(note);
  }
  result.appendChild(buildAddTextNames(data));

  const words = data.words.filter((w) => w.kind === "word");
  const fresh = words.filter((w) => w.status === "new");
  const inDeck = words.filter((w) => w.status !== "new");
  const others = data.words.filter((w) => w.kind !== "word");

  result.appendChild(addTextSection("New words", fresh.length));
  const list = document.createElement("div");
  list.className = "add-text-list";
  list.id = "addTextNewList";
  for (const w of fresh) {
    const row = document.createElement("div");
    row.className = "add-text-row";
    row.dataset.lemma = w.lemma;
    const lemma = spanEl("lemma", w.lemma + (w.surface !== w.lemma ? ` (${w.surface})` : ""));
    const reading = spanEl("reading", w.reading || "");
    const choice = addTextChoiceSelect();
    const gloss = spanEl(w.meaning ? "gloss" : "gloss missing", w.meaning ? w.meaning.slice(0, 3).join("; ") : "no meaning found");
    const cat = spanEl("cat", w.category || "");
    row.append(lemma, reading, choice, gloss, cat, kanaRuleButton(w));
    list.appendChild(row);
  }
  if (!fresh.length) list.appendChild(spanEl("control-label", words.length ? "Every word is already in your deck." : "No words found."));
  result.appendChild(list);

  if (inDeck.length) {
    result.appendChild(addTextSection("Already in your deck", inDeck.length));
    const box = document.createElement("div");
    for (const w of inDeck) box.appendChild(spanEl(`add-text-chip ${w.status}`, `${w.lemma} ${w.reading || ""} - ${w.status}`));
    result.appendChild(box);
  }
  if (others.length) {
    result.appendChild(addTextSection("Suffixes and other proper nouns (not added)", others.length));
    const box = document.createElement("div");
    for (const w of others) box.appendChild(spanEl("add-text-chip", `${w.surface} ${w.reading || ""} - ${w.kind}`));
    result.appendChild(box);
  }

  const details = document.createElement("details");
  details.open = true;
  const summary = document.createElement("summary");
  summary.textContent = "Grammar breakdown";
  const grammar = document.createElement("div");
  grammar.className = "grammar-body";
  grammar.id = "addTextGrammar";
  details.append(summary, grammar);
  result.appendChild(details);
  renderGrammarBody({ entries: data.chunks || [], chunks: data.chunks }, grammar);

  result.appendChild(buildAddTextQuiz(data));

  const actions = document.createElement("div");
  actions.className = "actions";
  const save = document.createElement("button");
  save.id = "addTextSaveBtn";
  save.textContent = fresh.length ? `Save sentence and add ${fresh.length} new word${fresh.length === 1 ? "" : "s"}` : "Save sentence";
  save.disabled = !words.length;
  save.addEventListener("click", saveAddText);
  actions.appendChild(save);
  result.appendChild(actions);
}

// Names (.claude/TEXT_INTAKE_PLAN.md M5). The tagger's reading of a name is only a guess (名井 is みょうい, not ない), so each row has
// an editable reading; ticked rows are remembered on Save (and recognised in later texts), and a name can get its own reading card.
function nameSourceLabel(n, manual, ranked) {
  if (manual) return "added by you";
  if (n.status === "saved") return "saved";
  if (ranked) return "best guess from JMnedict - check it";
  return n.source === "honorific" ? "guess: written before さん / 様 ..." : "guess: tagger";
}

// A candidate reading as a clickable chip. The tooltip says why it ranks where it does (entry type, how many entries / spellings,
// whether it fits the kanji, whether the tagger agrees).
function nameChip(c, active, onPick) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "name-chip" + (active ? " active" : "");
  chip.textContent = c.reading;
  chip.title = `${c.types.join(", ") || "name"} - ${c.why.join(", ")} - score ${c.score}`;
  chip.addEventListener("click", () => onPick(c.reading));
  return chip;
}

function chipGroup(label, cands, current, onPick, filterText) {
  const group = document.createElement("span");
  group.className = "name-chip-group";
  group.appendChild(spanEl("control-label", label));
  const shown = filterText ? cands.filter((c) => c.reading.startsWith(filterText)) : cands;
  const FIRST = 6;
  const draw = (all) => {
    group.querySelectorAll(".name-chip, .name-more").forEach((x) => x.remove());
    (all ? shown : shown.slice(0, FIRST)).forEach((c) => group.appendChild(nameChip(c, c.reading === current, onPick)));
    if (!all && shown.length > FIRST) {
      const more = document.createElement("button");
      more.type = "button";
      more.className = "name-more";
      more.textContent = `+${shown.length - FIRST} more`;
      more.addEventListener("click", () => draw(true));
      group.appendChild(more);
    }
    if (!shown.length) group.appendChild(spanEl("control-label name-none", filterText ? "none match" : "no entries"));
  };
  draw(!!filterText);
  return group;
}

function buildNameRow(n, manual) {
  const row = document.createElement("div");
  row.className = "add-text-name-row";
  row.dataset.surface = n.surface;
  const remember = document.createElement("input");
  remember.type = "checkbox";
  remember.className = "name-remember";
  remember.checked = true;
  remember.title = "Remember this name";
  const surfaceEl = spanEl("lemma", n.surface);
  const splitSel = document.createElement("select");
  splitSel.className = "name-split";
  splitSel.title = "Where the name cuts surname | given name";
  splitSel.hidden = true;
  const reading = document.createElement("input");
  reading.type = "text";
  reading.className = "name-reading";
  reading.value = n.reading || "";
  reading.placeholder = "reading (romaji ok)";
  const note = document.createElement("input");
  note.type = "text";
  note.className = "name-note";
  note.value = n.note || "";
  note.placeholder = "note (e.g. classmate)";
  const tag = spanEl(`name-tag ${n.status === "guess" && !manual ? "guess" : ""}`, nameSourceLabel(n, manual, false));
  const cardLabel = document.createElement("label");
  cardLabel.className = "control-label";
  cardLabel.title = "Also make a reading card, to learn how this name is read";
  const card = document.createElement("input");
  card.type = "checkbox";
  card.className = "name-card";
  cardLabel.append(card, document.createTextNode(" reading card"));
  const head = document.createElement("div");
  head.className = "name-head";
  head.append(remember, surfaceEl, splitSel, reading, note, tag, cardLabel);

  const candRow = document.createElement("div");
  candRow.className = "name-cands";
  const filter = document.createElement("input");
  filter.type = "text";
  filter.className = "name-filter";
  filter.placeholder = "filter readings (romaji ok)";
  filter.hidden = true;
  row.append(head, candRow);

  // state: the options from JMnedict, the chosen cut, and the reading of each half
  const st = { opts: [], idx: 0, left: "", right: "", filter: "" };
  const current = () => st.opts[st.idx];
  const composeReading = () => {
    const o = current();
    reading.value = o && o.split == null ? st.left : [st.left, st.right].filter(Boolean).join(" ");
  };
  const drawCands = () => {
    candRow.textContent = "";
    const o = current();
    if (!o) return;
    if (o.split == null) {
      candRow.appendChild(chipGroup(`${o.surname}:`, o.surnameCandidates, st.left, (r) => { st.left = r; composeReading(); drawCands(); }, st.filter));
    } else {
      candRow.appendChild(chipGroup(`${o.surname} (surname):`, o.surnameCandidates, st.left, (r) => { st.left = r; composeReading(); drawCands(); }, st.filter));
      candRow.appendChild(chipGroup(`${o.given} (given):`, o.givenCandidates, st.right, (r) => { st.right = r; composeReading(); drawCands(); }, st.filter));
    }
    candRow.appendChild(filter);
  };
  const chooseOption = (idx, keepReading) => {
    st.idx = idx;
    const o = current();
    if (!o) return;
    surfaceEl.textContent = o.split == null ? n.surface : `${o.surname} | ${o.given}`;
    if (!keepReading) {
      const parts = (o.reading || "").split(" ");
      st.left = parts[0] || "";
      st.right = o.split == null ? "" : (parts[1] || "");
      composeReading();
    } else {
      const parts = reading.value.trim().split(/\s+/);
      st.left = parts[0] || "";
      st.right = o.split == null ? "" : (parts[1] || "");
    }
    drawCands();
  };
  splitSel.addEventListener("change", () => chooseOption(Number(splitSel.value), false));
  // a typed reading: romaji becomes hiragana when you leave the box; the chips follow what you typed
  const convertTyped = async (box) => {
    const v = box.value;
    if (!/[A-Za-z]/.test(v)) return v;
    try { box.value = await callApi("kanaFromRomaji", v); } catch (e) { /* banner shown */ }
    return box.value;
  };
  reading.addEventListener("change", async () => {
    await convertTyped(reading);
    const o = current();
    if (o) { chooseOption(st.idx, true); }
    tag.textContent = "typed by you";
    tag.className = "name-tag";
  });
  let filterTimer = null;
  filter.addEventListener("input", () => {
    clearTimeout(filterTimer);
    filterTimer = setTimeout(async () => {
      st.filter = filter.value.trim() ? (await callApi("kanaFromRomaji", filter.value.trim())).replace(/\s+/g, "") : "";
      drawCands();
      candRow.querySelector(".name-filter").focus();
    }, 250);
  });

  callApi("lookupName", n.surface, n.parts || [], n.split == null ? null : n.split).then((res) => {
    if (!res.available || !res.options.length) return;
    st.opts = res.options;
    splitSel.textContent = "";
    res.options.forEach((o, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = (o.split == null ? "no split" : `${o.surname} | ${o.given}`) + (i === 0 ? "  (best)" : "");
      splitSel.appendChild(opt);
    });
    splitSel.hidden = res.options.length < 2;
    filter.hidden = false;
    // the saved / typed reading stays; a guess becomes JMnedict's best-ranked reading for the best cut
    let idx = 0;
    if (n.split != null) {
      const found = res.options.findIndex((o) => o.split === n.split);
      if (found >= 0) idx = found;
    }
    splitSel.value = String(idx);
    const keep = n.status === "saved" || manual;
    chooseOption(idx, keep);
    if (!keep && st.opts[idx].reading) {
      tag.textContent = nameSourceLabel(n, manual, true);
      tag.className = "name-tag guess";
    }
  }).catch(() => {});
  row.readSplit = () => (current() ? current().split : null);
  return row;
}

function buildAddTextNames(data) {
  const box = document.createElement("div");
  const names = data.names || [];
  box.appendChild(addTextSection("Names", names.length));
  const list = document.createElement("div");
  list.className = "add-text-list";
  list.id = "addTextNamesList";
  const manualSet = new Set(addTextManualNames.map((m) => m.surface));
  for (const n of names) list.appendChild(buildNameRow(n, manualSet.has(n.surface)));
  if (!names.length) list.appendChild(spanEl("control-label", "No names found."));
  box.appendChild(list);

  const manual = document.createElement("div");
  manual.className = "add-text-manual";
  const surface = document.createElement("input");
  surface.type = "text";
  surface.id = "addTextManualSurface";
  surface.placeholder = "a name the parser missed (as written)";
  const reading = document.createElement("input");
  reading.type = "text";
  reading.id = "addTextManualReading";
  reading.placeholder = "reading (romaji ok)";
  const add = document.createElement("button");
  add.id = "addTextManualBtn";
  add.textContent = "Add this name";
  add.addEventListener("click", async () => {
    const s = surface.value.trim();
    let r = reading.value.trim();
    if (/[A-Za-z]/.test(r)) r = await callApi("kanaFromRomaji", r);
    if (!s) { el("addTextStatus").textContent = "Type the name as it is written."; return; }
    if (!el("addTextInput").value.includes(s)) { el("addTextStatus").textContent = `"${s}" is not in the pasted text.`; return; }
    if (!r) {                                   // no reading typed: take JMnedict's best for it
      const res = await callApi("lookupName", s, [], null);
      r = res.available && res.options.length ? res.options[0].reading : "";
      if (!r) { el("addTextStatus").textContent = "No reading found for it - type one."; return; }
    }
    addTextManualNames = addTextManualNames.filter((m) => m.surface !== s).concat([{ surface: s, reading: r, note: "" }]);
    parseAddText();
  });
  manual.append(spanEl("control-label", "Missing one?"), surface, reading, add);
  box.appendChild(manual);
  return box;
}

function collectAddTextNames() {
  const out = [];
  document.querySelectorAll("#addTextNamesList .add-text-name-row").forEach((row) => {
    if (!row.querySelector(".name-remember").checked) return;
    out.push({
      surface: row.dataset.surface,
      reading: row.querySelector(".name-reading").value.trim(),
      note: row.querySelector(".name-note").value.trim(),
      card: row.querySelector(".name-card").checked,
      split: row.readSplit ? row.readSplit() : null,
    });
  });
  return out;
}

// The name lookup box: romaji / hiragana -> which written names are read that way; kanji -> its ranked readings and surname | given cuts.
async function runNameLookup() {
  const q = el("nameLookupInput").value.trim();
  const out = el("nameLookupResult");
  out.textContent = "";
  if (!q) return;
  let res;
  try { res = await callApi("searchNames", q); } catch (e) { return; }
  if (!res.available) { out.appendChild(spanEl("control-label", "The name dictionary (data/jmnedict/names.sqlite) is not built.")); return; }
  if (res.kind === "reading") {
    out.appendChild(spanEl("control-label", `Names read "${res.hiragana}":`));
    if (!res.results.length) out.appendChild(spanEl("control-label", " none found."));
    for (const r of res.results) {
      const row = document.createElement("div");
      row.className = "add-text-name-row";
      const kanjiEl = spanEl("lemma", r.kanji);
      kanjiEl.style.cursor = "pointer";
      kanjiEl.title = "Look this name up to pick readings and save it";
      kanjiEl.addEventListener("click", () => { el("nameLookupInput").value = r.kanji; runNameLookup(); });
      row.append(kanjiEl, spanEl("control-label", r.reading), spanEl("name-tag", r.types.join(", ")),
        spanEl("name-tag", r.exact ? `${r.n} entr${r.n === 1 ? "y" : "ies"}` : "starts with it"));
      out.appendChild(row);
    }
    return;
  }
  if (!res.options.length) out.appendChild(spanEl("control-label", "Not in the name dictionary."));
  for (const o of res.options) {
    const row = document.createElement("div");
    row.className = "add-text-name-row";
    // pick one reading per half (starts on the best-ranked one), see the combined reading, and save it to My names
    const parts = (o.reading || "").split(" ");
    const st = { left: parts[0] || "", right: o.split == null ? "" : (parts[1] || "") };
    const preview = spanEl("control-label", "");
    const note = document.createElement("input");
    note.type = "text";
    note.className = "name-note";
    note.placeholder = "note (e.g. classmate)";
    const save = document.createElement("button");
    const combined = () => (o.split == null ? st.left : [st.left, st.right].filter(Boolean).join(" "));
    const cands = document.createElement("div");
    cands.className = "name-cands";
    const draw = () => {
      cands.textContent = "";
      preview.textContent = combined();
      save.textContent = "Save name";
      const pickLeft = (r) => { st.left = r; draw(); };
      const pickRight = (r) => { st.right = r; draw(); };
      cands.appendChild(chipGroup(o.split == null ? "readings:" : `${o.surname}:`, o.surnameCandidates, st.left, pickLeft, ""));
      if (o.split != null) cands.appendChild(chipGroup(`${o.given}:`, o.givenCandidates, st.right, pickRight, ""));
    };
    save.addEventListener("click", async () => {
      const full = o.split == null ? o.surname : o.surname + o.given;
      try {
        const r = await callApi("saveName", full, combined(), note.value.trim(), o.split == null ? null : o.split);
        save.textContent = r && r.isNew === false ? "Updated" : "Saved";
        await loadMyNames();
      } catch (e) { /* banner shown */ }
    });
    row.append(spanEl("lemma", o.split == null ? o.surname : `${o.surname} | ${o.given}`), preview, note, save);
    draw();
    row.appendChild(cands);
    out.appendChild(row);
  }
}

async function loadMyNames() {
  const list = el("addTextMyNamesList");
  let rows;
  try { rows = await callApi("listNames"); } catch (e) { return; }
  el("addTextMyNamesSummary").textContent = `My names (${rows.length})`;
  list.textContent = "";
  for (const n of rows) {
    const row = document.createElement("div");
    row.className = "add-text-name-row";
    const reading = document.createElement("input");
    reading.type = "text";
    reading.className = "name-reading";
    reading.value = n.reading;
    const note = document.createElement("input");
    note.type = "text";
    note.className = "name-note";
    note.value = n.note || "";
    note.placeholder = "note";
    const save = document.createElement("button");
    save.textContent = "Save";
    save.addEventListener("click", async () => {
      try {
        let r = reading.value.trim();
        if (/[A-Za-z]/.test(r)) { r = await callApi("kanaFromRomaji", r); reading.value = r; }
        await callApi("saveName", n.surface, r, note.value, n.split == null ? null : n.split);
        save.textContent = "Saved";
      } catch (e) { /* banner shown */ }
    });
    const del = document.createElement("button");
    del.textContent = "Delete";
    del.addEventListener("click", async () => {
      try { await callApi("deleteName", n.surface); await loadMyNames(); } catch (e) { /* banner shown */ }
    });
    const cut = n.split ? `${n.surface.slice(0, n.split)} | ${n.surface.slice(n.split)}` : n.surface;
    row.append(spanEl("lemma", cut), reading, note, save, del);
    list.appendChild(row);
  }
  if (!rows.length) list.appendChild(spanEl("control-label", "No names saved yet."));
}

// Translate-it-yourself for the pasted text: the same Gemini grader and attempt log as a lyric line (API gradeText), filed under
// group "Reading" + the Source box, so the attempts also show up on the saved card's own quiz panel.
function buildAddTextQuiz(data) {
  const details = document.createElement("details");
  details.open = true;
  details.id = "addTextQuiz";
  details.className = "grammar-panel quiz-panel";
  const summary = document.createElement("summary");
  summary.textContent = "Translation quiz - translate this text yourself";
  const input = document.createElement("textarea");
  input.id = "addTextQuizInput";
  input.className = "quiz-input";
  input.rows = 3;
  input.placeholder = "Type your English translation of the whole text. Ctrl+Enter to grade.";
  const bar = document.createElement("div");
  bar.className = "explain-bar";
  const btn = document.createElement("button");
  btn.id = "addTextGradeBtn";
  btn.textContent = "Grade my translation";
  const status = spanEl("control-label", "");
  status.id = "addTextQuizStatus";
  bar.append(btn, status);
  const resultBox = document.createElement("div");
  resultBox.id = "addTextQuizResult";
  resultBox.className = "quiz-result";
  const history = document.createElement("div");
  history.id = "addTextQuizHistory";
  history.className = "quiz-history";
  details.append(summary, input, bar, resultBox, history);
  btn.addEventListener("click", gradeAddTextTranslation);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); gradeAddTextTranslation(); }
  });
  callApi("getTextTranslationHistory", data.normalized, el("addTextSource").value).then((past) => {
    if (past && past.history && past.history.length) {
      summary.textContent = "Translation quiz - " + QuizFormat.headingText(past.summary);
      renderQuizHistory(past.history, history);
    }
  }).catch(() => {});
  return details;
}

async function gradeAddTextTranslation() {
  if (!addTextParsed) return;
  const input = el("addTextQuizInput"), status = el("addTextQuizStatus"), btn = el("addTextGradeBtn");
  if (!input.value.trim()) { status.textContent = "Type your translation first."; return; }
  btn.disabled = true;
  status.textContent = "Grading...";
  try {
    const result = await callApi("gradeText", el("addTextInput").value, input.value, el("addTextSource").value);
    renderQuizResult(result, el("addTextQuizResult"));
    if (result.saved) {
      renderQuizHistory(result.history, el("addTextQuizHistory"));
      status.textContent = "Saved. Edit your answer and grade again to try a better version.";
    } else {
      status.textContent = "Graded, but this attempt could NOT be saved to your progress.";
    }
  } catch (e) {
    status.textContent = "";            // callApi already showed the error banner
  } finally {
    btn.disabled = false;
  }
}

async function saveAddText() {
  if (!addTextParsed) return;
  const skip = [], known = [];
  document.querySelectorAll("#addTextNewList .add-text-row").forEach((row) => {
    const v = row.querySelector("select").value;
    if (v === "skip") skip.push(row.dataset.lemma);
    if (v === "known") known.push(row.dataset.lemma);
  });
  const source = el("addTextSource").value.trim();
  try { localStorage.setItem("addTextSource", source); } catch (e) { /* storage unavailable */ }
  el("addTextSaveBtn").disabled = true;
  let res;
  const names = collectAddTextNames();
  try { res = await callApi("addText", el("addTextInput").value, source, skip, known, names); } catch (e) { el("addTextSaveBtn").disabled = false; return; }
  const parts = [`Saved to "${res.source}".`];
  if (res.added.length) parts.push(`${res.added.length} new card${res.added.length === 1 ? "" : "s"}: ${res.added.join(", ")}.`);
  if (res.skipped.length) parts.push(`Skipped (suspended): ${res.skipped.join(", ")}.`);
  if (res.markedKnown.length) parts.push(`Marked known: ${res.markedKnown.join(", ")}.`);
  if (res.attached.length) parts.push(`Already had a card, now also linked to this sentence: ${res.attached.join(", ")}.`);
  if (res.namesSaved.length) parts.push(`Names remembered: ${res.namesSaved.join(", ")}.`);
  if (res.nameCards.length) parts.push(`Name reading cards: ${res.nameCards.join(", ")}.`);
  if (res.nameCardsSkipped.length) parts.push(`No name card (a word card already uses that spelling): ${res.nameCardsSkipped.join(", ")}.`);
  const summary = document.createElement("div");
  summary.className = "add-text-summary";
  summary.id = "addTextSummary";
  summary.textContent = parts.join(" ");
  addTextManualNames = [];         // they are saved now, so the next parse sees them as saved names
  await parseAddText();            // rows move to "Already in your deck"; names show as saved
  loadMyNames();
  el("addTextResult").prepend(summary);
}

function triageSelectedIds() {
  return Array.from(document.querySelectorAll("#triageList input:checked"))
    .map((b) => Number(b.dataset.vocabId));
}

async function triageApply(apiName, ...extra) {
  const ids = triageSelectedIds();
  if (!ids.length) return;
  await callApi(apiName, ids, state.filters.language, ...extra);
  await loadTriage();
}

async function markCurrentKnown() {
  const card = currentCard();
  if (!card) return;
  await callApi("markKnown", [card.vocabId], state.filters.language);
  await afterCardHandled(card, false);
}

async function toggleSuspendCurrent() {
  const card = currentCard();
  if (!card) return;
  const suspend = !card.suspended;
  await callApi("setSuspended", [card.vocabId], state.filters.language, suspend);
  await afterCardHandled(card, suspend);
}

// Study: the card is out of the queue either way, so fetch the next one. Browse: keep it on
// screen and just reflect the new flag.
async function afterCardHandled(card, suspended) {
  if (state.mode === "study") {
    await loadNextStudyCard();
  } else {
    card.suspended = suspended;
    if (!suspended) card.known = true;   // markCurrentKnown() passes false; suspend passes true
    updateSuspendButton();
  }
}

function updateSuspendButton() {
  const card = currentCard();
  el("suspendBtn").textContent = card && card.suspended ? "Unsuspend" : "Suspend";
  // Show which words are already marked known (and not yet really reviewed) - otherwise they are
  // indistinguishable from an Easy-rated word, which only waits ~8 days.
  const known = !!(card && card.known);
  const btn = el("knownBtn");
  btn.textContent = known ? "✓ Marked known" : "I already know this";
  btn.classList.toggle("is-known", known);
  btn.title = known ? "Already marked known - it comes back once, in about 2 months, as a check." : "";
}

async function loadQueue() {
  applyModeVisibility();
  if (["grammar", "katakana", "connect"].includes(state.filters.track)) return render();
  if (state.mode === "triage") return loadTriage();
  if (state.mode === "addtext") return initAddText();
  if (state.mode === "study") return loadNextStudyCard();
  const f = state.filters;
  let cards = await callApi(
    "listQueue", f.language, f.track, f.showAll, f.missingMeaningOnly, f.ambiguousOnly, state.song
  );
  if (f.shuffle) {
    cards = shuffleArray(cards);
  }
  state.cards = cards;
  state.index = 0;
  state.detailCache = {};
  renderSongWords();
  await render();
}

// ---- Song picker: Group -> Song ----
function songLabel(s) {
  return `${s.group} — ${s.song}`;
}

function updateSongBar() {
  const s = state.song;
  el("songPickBtn").textContent = s ? `${songLabel(s)} ▾` : "All songs ▾";
  el("songClearBtn").hidden = !s;
}

async function loadSongs() {
  state.songs = await callApi("listSongs", state.filters.language);
  const stillThere = state.song && state.songs.some(
    (s) => s.group === state.song.group && s.song === state.song.song);
  if (!stillThere) state.song = null;
  updateSongBar();
}

function songItem(main, sub, count, active, onClick) {
  const row = document.createElement("div");
  row.className = "song-item" + (active ? " active" : "");
  const left = document.createElement("span");
  left.textContent = main;
  if (sub) {
    const subEl = document.createElement("span");
    subEl.className = "sub";
    subEl.textContent = ` ${sub}`;
    left.appendChild(subEl);
  }
  const cnt = document.createElement("span");
  cnt.className = "count";
  cnt.textContent = count;
  row.append(left, cnt);
  row.addEventListener("click", onClick);
  return row;
}

function renderSongPicker() {
  const query = el("songSearch").value.trim().toLowerCase();
  const groupsEl = el("songGroups");
  const listEl = el("songList");
  groupsEl.textContent = "";
  listEl.textContent = "";

  const groups = new Map();
  for (const s of state.songs) {
    groups.set(s.group, (groups.get(s.group) || 0) + s.wordCount);
  }
  const selectGroup = (g) => {
    state.pickerGroup = g;
    el("songSearch").value = "";
    renderSongPicker();
  };

  groupsEl.appendChild(songItem("All songs", "", "", !state.song && !state.pickerGroup,
    () => chooseSong(null)));
  for (const [g, n] of groups) {
    groupsEl.appendChild(songItem(g, "", `${n}`, !query && state.pickerGroup === g,
      () => selectGroup(g)));
  }

  // Searching spans every group (flat "Group - Song" results); otherwise show the chosen group.
  const matches = query
    ? state.songs.filter((s) => songLabel(s).toLowerCase().includes(query))
    : state.songs.filter((s) => s.group === state.pickerGroup);
  if (!query && !state.pickerGroup) {
    const hint = document.createElement("div");
    hint.className = "song-item sub";
    hint.textContent = "Pick a group, or type to search.";
    listEl.appendChild(hint);
  }
  for (const s of matches) {
    const active = state.song && state.song.group === s.group && state.song.song === s.song;
    listEl.appendChild(songItem(s.song, query ? s.group : "", `${s.wordCount} words`, active,
      () => chooseSong({ group: s.group, song: s.song })));
  }
}

function openSongPicker() {
  state.pickerGroup = state.song ? state.song.group : (state.pickerGroup || null);
  el("songSearch").value = "";
  renderSongPicker();
  el("songDialog").showModal();
  el("songSearch").focus();
}

function chooseSong(song) {
  state.song = song;
  el("songDialog").close();
  updateSongBar();
  loadQueue();
}

// Word index for the selected song (Browse): every word in lyric order; click to jump to it.
function renderSongWords() {
  const box = el("songWords");
  const show = state.mode === "browse" && state.song;
  box.hidden = !show;
  if (!show) return;
  el("songWordsSummary").textContent = `Words in ${state.song.song} (${state.cards.length})`;
  const list = el("songWordsList");
  list.textContent = "";
  state.cards.forEach((card, i) => {
    const chip = document.createElement("span");
    chip.className = "song-chip";
    chip.textContent = card.surface || card.lemma;
    chip.title = card.lemma;
    chip.dataset.index = String(i);
    chip.addEventListener("click", () => { state.index = i; render(); });
    list.appendChild(chip);
  });
}

function highlightSongWord() {
  document.querySelectorAll(".song-chip").forEach((chip) => {
    const current = Number(chip.dataset.index) === state.index;
    chip.classList.toggle("current", current);
    if (current) chip.scrollIntoView({ block: "nearest" });
  });
}

function goPrev() {
  if (state.index > 0) {
    state.index -= 1;
    render();
  }
}

function goNext() {
  if (state.index < state.cards.length - 1) {
    state.index += 1;
    render();
  }
}

function goRandom() {
  const count = state.cards.length;
  if (count <= 1) return;
  // Avoid landing back on the same card twice in a row - a same-index reroll would look broken.
  let next;
  do {
    next = Math.floor(Math.random() * count);
  } while (next === state.index);
  state.index = next;
  render();
}

async function rate(rating) {
  const card = currentCard();
  if (!card) return;
  stopPlayback();  // even if the same card comes straight back (Again)
  await callApi("rate", card.vocabId, state.filters.language, state.filters.track, rating);
  if (state.mode === "study") await loadNextStudyCard();
  else goNext();
}

async function keepOnlyHanja(hanjaId) {
  const card = currentCard();
  await callApi("keepOnlyHanja", card.vocabId, hanjaId);
  const kept = (card.hanjaCandidates || []).find((c) => c.hanjaId === hanjaId);
  card.hanjaCandidates = kept ? [kept] : [];
  render();
}

async function clearHanja() {
  const card = currentCard();
  await callApi("clearHanja", card.vocabId);
  card.hanjaCandidates = [];
  render();
}

function openEditMeaningDialog() {
  const card = currentCard();
  if (!card) return;
  const meaning = card.meaning || {};
  el("editMeaningInput").value = (meaning.gloss || []).join("; ");
  el("editMeaningDialog").showModal();
}

async function saveEditMeaning() {
  const card = currentCard();
  if (!card) return;
  const raw = el("editMeaningInput").value;
  const glossList = raw.split(";").map((s) => s.trim()).filter(Boolean);
  el("editMeaningDialog").close();
  if (!glossList.length) return;

  await callApi("updateMeaning", card.vocabId, state.filters.language, glossList);
  card.meaning = { status: "found", pos: (card.meaning || {}).pos, gloss: glossList };
  delete state.detailCache[`${state.filters.language}:${card.vocabId}`];
  render();
}

function openEditSpellingDialog() {
  const card = currentCard();
  if (!card) return;
  el("editSpellingInput").value = card.surface || card.lemma;
  el("editSpellingDialog").showModal();
}

async function saveEditSpelling() {
  const card = currentCard();
  if (!card) return;
  const value = el("editSpellingInput").value.trim();
  el("editSpellingDialog").close();
  await callApi("updateSurface", card.vocabId, state.filters.language, value);
  card.surface = value || card.lemma;
  render();
}

function openDeleteDialog() {
  const card = currentCard();
  if (!card) return;
  el("deleteConfirmText").textContent = `Permanently delete "${card.surface || card.lemma}"?`;
  el("deleteConfirmDialog").showModal();
}

async function confirmDelete() {
  const card = currentCard();
  el("deleteConfirmDialog").close();
  if (!card) return;

  await callApi("deleteWord", card.vocabId, state.filters.language);
  if (state.mode === "study") {
    await loadNextStudyCard();
    return;
  }
  state.cards.splice(state.index, 1);
  if (state.index >= state.cards.length) {
    state.index = Math.max(0, state.cards.length - 1);
  }
  render();
}

function updateAmbiguousFilterVisibility() {
  el("ambiguousFilterRow").dataset.hidden = state.filters.language !== "Korean";
}

function wireControls() {
  el("grammarPanel").addEventListener("toggle", refreshGrammarPanel);
  el("explainBtn").addEventListener("click", explainCurrentLine);
  el("quizGradeBtn").addEventListener("click", gradeCurrentTranslation);
  el("quizProgressBtn").addEventListener("click", openQuizProgress);
  el("triedBadge").addEventListener("click", openQuizFromBadge);
  el("quizProgressClose").addEventListener("click", () => el("quizProgressDialog").close());
  el("quizInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      gradeCurrentTranslation();
    }
  });
  document.querySelectorAll('input[name="language"]').forEach((r) =>
    r.addEventListener("change", (e) => {
      state.filters.language = e.target.value;
      state.song = null;
      state.pickerGroup = null;
      updateAmbiguousFilterVisibility();
      loadSongs().then(loadQueue);
    })
  );
  document.querySelectorAll('input[name="mode"]').forEach((r) =>
    r.addEventListener("change", (e) => {
      state.mode = e.target.value;
      loadQueue();
    })
  );
  document.querySelectorAll('input[name="track"]').forEach((r) =>
    r.addEventListener("change", (e) => {
      state.filters.track = e.target.value;
      loadQueue();
    })
  );
  el("showAll").addEventListener("change", (e) => {
    state.filters.showAll = e.target.checked;
    loadQueue();
  });
  el("missingMeaningOnly").addEventListener("change", (e) => {
    state.filters.missingMeaningOnly = e.target.checked;
    loadQueue();
  });
  el("ambiguousOnly").addEventListener("change", (e) => {
    state.filters.ambiguousOnly = e.target.checked;
    loadQueue();
  });
  el("shuffleOrder").addEventListener("change", (e) => {
    state.filters.shuffle = e.target.checked;
    loadQueue();
  });

  el("songPickBtn").addEventListener("click", openSongPicker);
  el("songClearBtn").addEventListener("click", () => chooseSong(null));
  el("songDialogClose").addEventListener("click", () => el("songDialog").close());
  el("songSearch").addEventListener("input", renderSongPicker);
  el("songSearch").addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const first = document.querySelector("#songList .song-item:not(.sub)");
    if (first) first.click();
  });
  el("reshuffleBtn").addEventListener("click", loadQueue);

  el("prevBtn").addEventListener("click", goPrev);
  el("nextBtn").addEventListener("click", goNext);
  el("randomCardBtn").addEventListener("click", goRandom);
  document.addEventListener("keydown", (e) => {
    const tag = e.target.tagName;
    if (tag === "TEXTAREA" || tag === "INPUT") return;
    if (document.querySelector("dialog[open]")) return;         // arrows inside a dialog must not change the card behind it
    if (e.key === "ArrowLeft") goPrev();
    if (e.key === "ArrowRight") goNext();
  });

  document.querySelectorAll(".rate-btn").forEach((btn) =>
    btn.addEventListener("click", () => rate(btn.dataset.rating))
  );

  el("editMeaningBtn").addEventListener("click", openEditMeaningDialog);
  el("editMeaningCancel").addEventListener("click", () => el("editMeaningDialog").close());
  el("editMeaningSave").addEventListener("click", saveEditMeaning);
  el("editSpellingBtn").addEventListener("click", openEditSpellingDialog);
  el("editSpellingCancel").addEventListener("click", () => el("editSpellingDialog").close());
  el("editSpellingSave").addEventListener("click", saveEditSpelling);

  el("deleteBtn").addEventListener("click", openDeleteDialog);
  el("deleteCancel").addEventListener("click", () => el("deleteConfirmDialog").close());
  el("deleteConfirm").addEventListener("click", confirmDelete);

  el("reloadBtn").addEventListener("click", loadQueue);

  el("playAudioBtn").addEventListener("click", () => playOccurrenceAudio(0));
  el("speakBtn").addEventListener("click", () => speakOccurrence(false));
  el("speakSlowBtn").addEventListener("click", () => speakOccurrence(true));
  el("kanaToggle").checked = kanaShown();
  applyKanaToggle();
  el("kanaToggle").addEventListener("change", () => {
    try { sessionStorage.setItem("showKana", el("kanaToggle").checked ? "1" : ""); } catch (e) { /* private mode: just this page */ }
    applyKanaToggle();
  });
  const sizeSlider = el("lineSizeSlider");
  const applyLineSize = () => el("occurrenceLine").style.setProperty("--line-size", sizeSlider.value + "em");
  try { const saved = parseFloat(localStorage.getItem("lineSize")); if (saved >= 1 && saved <= 4) sizeSlider.value = saved; } catch (e) { /* default size */ }
  applyLineSize();
  sizeSlider.addEventListener("input", () => {
    applyLineSize();
    try { localStorage.setItem("lineSize", sizeSlider.value); } catch (e) { /* private mode: just this page */ }
  });
  el("editPausesBtn").addEventListener("click", openPauseEditor);
  el("tapAlongBtn").addEventListener("click", openTapAlong);
  el("tapStart").addEventListener("click", beginTake);
  el("tapCancel").addEventListener("click", cancelTake);
  el("tapSave").addEventListener("click", saveTapTake);
  el("tapReplay").addEventListener("click", replayTake);
  el("tapClear").addEventListener("click", clearTapTake);
  el("tapClose").addEventListener("click", requestTapClose);
  el("tapUnsavedKeep").addEventListener("click", () => el("tapUnsavedDialog").close());
  el("tapUnsavedDiscard").addEventListener("click", () => {
    el("tapUnsavedDialog").close();
    tap.take = null;                                    // nothing left to lose: the dialog may close / the next take may start
    if (tap.edit) tap.edit.dirty = false;
    tap.phase = "idle";
    if (tap.afterSave === "retake") loadTapTiming().then(beginTake);
    else el("tapDialog").close();
  });
  el("tapUnsavedSave").addEventListener("click", async () => {
    await saveTapTake();
    if (tapUnsaved()) return;                           // the save failed: its error is showing, stay on the warning
    el("tapUnsavedDialog").close();
    if (tap.afterSave === "retake") beginTake();
    else el("tapDialog").close();
  });
  el("tapLine").addEventListener("click", async (event) => {
    const squeeze = event.target.closest(".tap-squeeze");
    if (squeeze) {
      if (tapRecording()) return;
      if (tapUnsaved()) { setTapError("Save or discard your take first - changing the squeezed words reloads the line."); return; }
      const res = await window.pywebview.api.setCompressedWord(squeeze.dataset.word, !squeeze.classList.contains("on"));
      if (!res.ok) { setTapError(res.error); return; }
      await loadTapTiming();
      return;
    }
    const chip = event.target.closest(".tap-chip");
    if (chip) selectBeat(tap.chips.indexOf(chip));
  });
  el("tapNudge").querySelectorAll("button[data-nudge]").forEach((btn) =>
    btn.addEventListener("click", () => { nudgeSelected(Number(btn.dataset.nudge)); el("tapDialog").focus(); }));
  el("tapNudgeReset").addEventListener("click", () => { nudgeSelected(null); el("tapDialog").focus(); });
  el("tapDialog").addEventListener("cancel", (event) => {     // Esc cancels a take in progress, or deselects a beat, before it closes the dialog
    if (tapRecording()) {
      event.preventDefault();
      cancelTake();
      return;
    }
    if (tap.edit && tap.edit.selected !== null) {
      event.preventDefault();
      selectBeat(tap.edit.selected);
    } else if (tapUnsaved()) {
      event.preventDefault();
      guardUnsavedTake("close");
    }
  });
  document.querySelectorAll('#tapDialog input[name="tapUnit"]').forEach((box) => box.addEventListener("change", () => {
    tap.unit = box.value;
    loadTapTiming();
  }));
  document.querySelectorAll('#tapDialog input[name="tapRate"]').forEach((box) => box.addEventListener("change", () => {
    tap.rate = Number(box.value);
  }));
  el("tapDialog").addEventListener("close", () => {
    cancelTapTimers(); stopPlayback(); tap.phase = "idle";
    if (tapOnly) window.pywebview.api.closeWindow();     // the window exists only for this dialog
  });
  document.addEventListener("keydown", onTapKey, true);
  el("pauseEditInsert").addEventListener("click", insertPauseGlyph);
  el("pauseEditSplitKanji").addEventListener("click", splitKanjiAtCursor);
  el("pauseEditPlay").addEventListener("click", () => playOccurrenceAudio(0));
  el("pauseEditCancel").addEventListener("click", () => el("pauseEditDialog").close());
  el("pauseEditSave").addEventListener("click", savePauseEditor);
  el("pauseEditInput").addEventListener("input", schedulePausePreview);
  el("pauseEditInput").addEventListener("keydown", (event) => {
    if (event.ctrlKey && event.code === "Space") {   // same hotkey as the Tk Lyric Editor
      event.preventDefault();
      insertPauseGlyph();
    }
  });
  el("playLastWordBtn").addEventListener("click",
    () => playOccurrenceAudio(Number(el("playLastWordBtn").dataset.fraction || 0),
                              !!el("playLastWordBtn").dataset.exact));

  el("knownBtn").addEventListener("click", markCurrentKnown);
  el("suspendBtn").addEventListener("click", toggleSuspendCurrent);
  el("addTextParseBtn").addEventListener("click", parseAddText);
  el("nameLookupBtn").addEventListener("click", runNameLookup);
  el("levelLoadPreviewBtn").addEventListener("click", () => levelLoadRun(false));
  el("levelLoadApplyBtn").addEventListener("click", () => { if (levelLoadPreviewed === el("levelLoadSelect").value) levelLoadRun(true); });
  el("levelLoadSelect").addEventListener("change", () => { levelLoadPreviewed = null; el("levelLoadApplyBtn").disabled = true; el("levelLoadStatus").textContent = ""; });
  el("nameLookupInput").addEventListener("keydown", (e) => { if (e.key === "Enter") runNameLookup(); });
  el("addTextInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); parseAddText(); }
  });
  el("triageKnown").addEventListener("click", () => triageApply("markKnown"));
  el("triageSuspend").addEventListener("click", () => triageApply("setSuspended", true));
  const setAllTriage = (v) =>
    document.querySelectorAll("#triageList input").forEach((b) => (b.checked = v));
  el("triageSelectAll").addEventListener("click", () => setAllTriage(true));
  el("triageSelectNone").addEventListener("click", () => setAllTriage(false));

  el("revealBtn").addEventListener("click", revealCloze);

  el("kataNext").addEventListener("click", loadKataQuestion);
  el("kataCheck").addEventListener("click", submitKataAnswer);
  el("kataMode").addEventListener("change", loadKataQuestion);
  let furiganaOn = true;
  try { furiganaOn = localStorage.getItem("connFurigana") !== "off"; } catch (e) { /* default: on */ }
  setFurigana(furiganaOn);
  ["connFuriganaToggle", "clozeFuriganaToggle"].forEach((id) => el(id).addEventListener("change", (e) => {
    setFurigana(e.target.checked);
    try { localStorage.setItem("connFurigana", e.target.checked ? "on" : "off"); } catch (err) { /* this page only */ }
  }));
  let meaningsOn = true;
  try { meaningsOn = localStorage.getItem("connMeanings") !== "off"; } catch (e) { /* default: on */ }
  el("connMeaningToggle").checked = meaningsOn;
  el("connPanel").classList.toggle("meanings-off", !meaningsOn);
  el("connMeaningToggle").addEventListener("change", (e) => {
    el("connPanel").classList.toggle("meanings-off", !e.target.checked);
    try { localStorage.setItem("connMeanings", e.target.checked ? "on" : "off"); } catch (err) { /* this page only */ }
  });
  el("connMake").addEventListener("click", makeConnectSentences);
  el("connNext").addEventListener("click", loadConnectQuestion);
  el("connCheck").addEventListener("click", submitConnectAnswer);
  el("connMode").addEventListener("change", loadConnectQuestion);
  ["connSource", "connLevel"].forEach((id) => {
    try { const saved = localStorage.getItem(id); if (saved) el(id).value = saved; } catch (e) { /* default */ }
    el(id).addEventListener("change", () => {
      try { localStorage.setItem(id, el(id).value); } catch (e) { /* this page only */ }
      state.conn.retryLink = null;                   // a retry was meant for the old settings
      loadConnectQuestion();
    });
  });
  el("connInput").addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.isComposing || e.keyCode === 229) return;
    e.preventDefault();
    if (state.conn.graded) loadConnectQuestion();
    else submitConnectAnswer();
  });
  document.addEventListener("keydown", (e) => {          // 1-4 pick a connector; Enter / Space moves on once answered
    const q = state.conn.question;
    if (state.filters.track !== "connect" || !q || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (q.type === "pick" && !state.conn.graded && /^[1-4]$/.test(e.key)) pickConnector(Number(e.key) - 1);
    else if (state.conn.graded && (e.key === "Enter" || e.key === " ") && e.target.tagName !== "BUTTON") {
      e.preventDefault();
      loadConnectQuestion();
    }
  });
  el("readingCheck").addEventListener("click", submitReadingTyped);
  el("readingInput").addEventListener("keydown", (e) => { if (e.key === "Enter") submitReadingTyped(); });
  el("kataInput").addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.isComposing || e.keyCode === 229) return;
    e.preventDefault();
    if (state.kata.graded) loadKataQuestion();
    else submitKataAnswer();
  });
  el("drillNext").addEventListener("click", loadDrillQuestion);
  el("drillCheck").addEventListener("click", submitDrillAnswer);
  el("drillExplain").addEventListener("click", () => explainDrillForm(false));
  el("drillInput").addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.isComposing || e.keyCode === 229) return;   // Enter that confirms an IME conversion
    e.preventDefault();
    if (state.drill.graded) loadDrillQuestion();
    else submitDrillAnswer();
  });
  el("drillLevel").addEventListener("change", loadDrillQuestion);
  try { el("drillFocus").value = localStorage.getItem("drillFocus") || "favour"; } catch (e) { /* default */ }
  el("drillFocus").addEventListener("change", () => {
    try { localStorage.setItem("drillFocus", el("drillFocus").value); } catch (err) { /* this page only */ }
    loadDrillQuestion();
  });
  el("drillStar").addEventListener("click", toggleDrillStar);
  el("starAdd").addEventListener("click", addStarredForm);
  el("drillStarred").addEventListener("toggle", () => { if (el("drillStarred").open) loadStarredForms(); });
  try { el("drillVerbHintToggle").checked = localStorage.getItem("drillVerbHint") === "on"; } catch (e) { /* default: off */ }
  el("drillVerbHintToggle").addEventListener("change", (e) => {
    try { localStorage.setItem("drillVerbHint", e.target.checked ? "on" : "off"); } catch (err) { /* this page only */ }
    renderVerbHint(state.drill.question);
  });
  try { el("drillEnglishOnlyToggle").checked = localStorage.getItem("drillEnglishOnly") === "on"; } catch (e) { /* default: off */ }
  el("drillEnglishOnlyToggle").addEventListener("change", (e) => {
    try { localStorage.setItem("drillEnglishOnly", e.target.checked ? "on" : "off"); } catch (err) { /* this page only */ }
    const q = state.drill.question;
    if (q && !q.choices) renderDrillSteps(q);
  });
  el("drillStats").addEventListener("toggle", () => { if (el("drillStats").open) loadDrillStats(); });

  el("questionPlayBtn").addEventListener("click", () => playQuestionClip(currentCard(), 1));
  el("questionSlowBtn").addEventListener("click", () => playQuestionClip(currentCard(), 0.7));
  try { el("questionAutoplay").checked = localStorage.getItem("questionAutoplay") !== "off"; } catch (e) { /* default: on */ }
  el("questionAutoplay").addEventListener("change", (e) => {
    try { localStorage.setItem("questionAutoplay", e.target.checked ? "on" : "off"); } catch (err) { /* this page only */ }
  });

  try { el("clozeHintToggle").checked = localStorage.getItem("clozeHints") !== "off"; } catch (e) { /* default: on */ }
  el("clozeHintToggle").addEventListener("change", (e) => {
    try { localStorage.setItem("clozeHints", e.target.checked ? "on" : "off"); } catch (err) { /* this page only */ }
    paintClozeHints(state.currentCloze);
  });
  try { state.clozeChoiceOn = localStorage.getItem("clozeChoice") !== "off"; } catch (e) { /* default: on */ }
  el("clozeChoiceToggle").checked = state.clozeChoiceOn;
  el("clozeChoiceToggle").addEventListener("change", (e) => {
    state.clozeChoiceOn = e.target.checked;
    try { localStorage.setItem("clozeChoice", state.clozeChoiceOn ? "on" : "off"); } catch (err) { /* this page only */ }
    render();
  });
  document.addEventListener("keydown", (e) => {
    const active = activeQuiz();
    if (!active) return;
    const tag = e.target.tagName;
    if (tag === "TEXTAREA" || tag === "INPUT" || tag === "BUTTON" && e.key !== "Enter" && e.key !== " ") return;
    if (document.querySelector("dialog[open]")) return;
    const action = ChoiceQuiz.keyAction(e.key, { optionCount: active.quiz.choices.length, answered: state.choicePick !== null });
    if (!action) return;
    e.preventDefault();
    if (action.type === "pick") pickChoice(active.quiz, action.index);
    else if (active.kind === "drill") loadDrillQuestion();
    else rate(ChoiceQuiz.grade(active.quiz, state.choicePick).suggestedRating);
  });
}

// Tap-only window: show just the tap dialog for the lyric the Tk app asked about.
async function startTapOnly(request) {
  state.filters.language = request.language;
  tapOnly = { occurrence: request.occurrence };
  document.body.classList.add("tap-only");
  document.title = `Tap along - ${request.occurrence.song}`;
  renderOccurrenceRow({ occurrence: request.occurrence });
  await openTapAlong();
  if (!el("tapDialog").open) window.pywebview.api.closeWindow();   // no audio span: nothing to tap
}

window.addEventListener("pywebviewready", async () => {
  wireControls();
  const startup = await window.pywebview.api.getStartupRequest();
  if (startup.ok && startup.data) {
    startTapOnly(startup.data);
    return;
  }
  updateAmbiguousFilterVisibility();
  loadSongs().then(loadQueue);
});
