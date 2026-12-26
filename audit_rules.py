"""Run the reference reader's text rules on the official training triplets."""
from pathlib import Path
import argparse
import json
import re
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from predict198 import marks
from predict212 import cues, voice, style_amount, narrative
from prepare import lang

FIELDS = ("human_written_text", "llm_generated_text", "llm_refined_text")


def summarize(texts, topic_encoder=None):
    cy, ar, quotes, zh = cues(texts).T
    languages = np.asarray([lang(t) for t in texts])
    known = np.isin(languages, ["ar", "zh", "de", "en", "fr", "pt"]) & ~cy
    v = voice(texts)
    style = style_amount(v)
    flags = {
        "hash": np.asarray(["#" in t for t in texts]),
        "adjacent_sentence_marks": np.asarray([bool(re.search(r"[.?!]{2,}", t)) for t in texts]),
        "two_asterisks": np.asarray([t.count("*") >= 2 for t in texts]),
        "two_underscores": np.asarray([t.count("_") >= 2 for t in texts]),
    }
    assert np.array_equal(np.logical_or.reduce(list(flags.values())), marks(texts))
    flags.update(mark_rule=marks(texts), cyrillic=cy, arabic=ar, quotation_cue=quotes,
                 han=zh, six_language_route=known, style_positive=style > 0,
                 style_saturated=style >= 1)
    for k, name in enumerate(["person", "speech_verb", "quotes", "direct_speech",
                              "question_or_exclamation", "digits"]):
        flags[name + "_present"] = v[:, k] > 0
    if topic_encoder:
        story = narrative(topic_encoder(texts))
        flags.update(narrative=story, prose_review=known & story)
    for code in sorted(set(languages)):
        flags["route_" + code] = languages == code
    return dict(n=len(texts), style_mean=float(style.mean()),
                features={k: dict(count=int(x.sum()), rate=float(x.mean()))
                          for k, x in flags.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("train", type=Path)
    cli.add_argument("--topics", action="store_true", help="Also compute the E5 narrative routing flag")
    args = cli.parse_args()
    groups = json.loads(args.train.read_text(encoding="utf-8-sig"))
    if len(groups) != 19200 or len({g["group_id"] for g in groups}) != 19200:
        raise ValueError("Expected 19,200 distinct official training groups")
    model = None
    if args.topics:
        from r199 import topical_model
        model = topical_model("cpu")
    result = {field: summarize([g[field] for g in groups], model) for field in FIELDS}
    print(json.dumps(result, ensure_ascii=True, indent=2))
