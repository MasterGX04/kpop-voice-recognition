# Source of `levels.json`

`levels.json` is a compact derivative of the **OpenJLPT** dataset (https://github.com/evanclan/OpenJLPT, version
0.1.0), keeping only `word -> level` for vocabulary and `character -> level` for kanji, built by `build_levels.py`.

- The N5-N1 level assignments come from **Jonathan Waller's JLPT Resources** (https://www.tanos.co.uk/jlpt/),
  licensed CC BY. The JLPT organisation publishes no official vocabulary or kanji lists, so these are community
  approximations of the real (undisclosed) test content.
- OpenJLPT itself, and its use of JMdict/EDICT and KANJIDIC2 (EDRDG), is licensed CC BY-SA 4.0
  (https://creativecommons.org/licenses/by-sa/4.0/). This file is distributed under the same licence.
- Not used: KANJIDIC2's own `jlpt` field (the pre-2010 four-level system).
- Source files are not committed here; re-run `build_levels.py` against a fresh copy to update.

Used by `core/jlpt_levels.py`.
