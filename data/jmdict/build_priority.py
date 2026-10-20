"""
One-time build script: extract JMdict's word-priority tags (not committed - see NOTICE.md) into the compact
data/jmdict/priority.json used by core/word_difficulty.py.

Usage: python build_priority.py /path/to/JMdict_e.gz     (or the unpacked JMdict_e xml)
Download source: http://ftp.edrdg.org/pub/Nihongo/JMdict_e.gz

Every JMdict form (kanji spelling or kana reading) can carry priority tags from the corpora EDRDG scanned:
  ichi1/ichi2 (common-vocabulary list), news1/news2 (newspaper), spec1/spec2, gai1/gai2 (loanwords), and nf01-nf48
  (a frequency band: nf01 = the 500 most frequent words, nf02 = the next 500, ...).
Output maps form -> [best nf band or null, 1 if it has an ichi1/news1/spec1/gai1 "common" tag else 0]. A form with no
tag at all is simply absent (that absence is the signal: it is rare, literary, or an unusual spelling). When one form
belongs to several entries the best (lowest) band and any common tag win.
"""

import gzip
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_NF = re.compile(r"nf(\d\d)")
_COMMON = {"ichi1", "news1", "spec1", "gai1"}


def _tags(elements) -> tuple:
    pris = [e.text for e in elements if e.text]
    nf = min((int(m.group(1)) for p in pris for m in [_NF.fullmatch(p)] if m), default=None)
    return nf, int(bool(set(pris) & _COMMON)), bool(pris)


def buildPriority(jmdictPath: str) -> dict:
    opener = gzip.open if jmdictPath.endswith(".gz") else open
    with opener(jmdictPath, "rb") as f:
        root = ET.parse(f).getroot()

    forms = {}

    def put(form, nf, common):
        old = forms.get(form)
        if old is None:
            forms[form] = [nf, common]
            return
        bands = [b for b in (old[0], nf) if b is not None]
        forms[form] = [min(bands) if bands else None, max(old[1], common)]

    for entry in root.findall("entry"):
        for k in entry.findall("k_ele"):
            nf, common, tagged = _tags(k.findall("ke_pri"))
            if tagged:
                put(k.findtext("keb"), nf, common)
        for r in entry.findall("r_ele"):
            nf, common, tagged = _tags(r.findall("re_pri"))
            if tagged:
                put(r.findtext("reb"), nf, common)
    return forms


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python build_priority.py /path/to/JMdict_e.gz")
        sys.exit(1)

    built = buildPriority(sys.argv[1])
    outPath = Path(__file__).parent / "priority.json"
    outPath.write_text(json.dumps(built, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(built)} tagged forms to {outPath}")
