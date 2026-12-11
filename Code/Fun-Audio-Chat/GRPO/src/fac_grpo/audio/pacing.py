"""Shared c_x pacing rules for training and offline audits.

Only explicit slow-reading/wordwise wording can select the slower pause budget.
Ambiguous instructions fall back to the normal budget. No emotion or pause-only
keyword grants extra time. This is a conservative lexical rule, not a parser.
"""

import re

CLASSIFIER_VERSION = "cx_pacing_v1"
FLAGS = re.IGNORECASE
SLOW = re.compile(r"\bslow(?:ly|er|est|ing|ed|s)?\b", FLAGS)
SYNONYM = re.compile(r"\b(?:unhurried(?:ly)?|leisurely|unrushed|languid(?:ly)?)\b", FLAGS)
WORDWISE = re.compile(r"\b(?:one word at a time|word[ -]by[ -]word)\b", FLAGS)
DECELERATE = re.compile(r"\bdecelerat(?:e|es|ed|ing|ion)\b", FLAGS)
RATE = re.compile(r"\b(?:pace|pacing|tempo|cadence|rhythm|speed|delivery|"
                  r"articulation|reading|speech|manner)\b", FLAGS)
CLAUSES = re.compile(r"[^.;:!?\n]+")
NEGATION = re.compile(r"\b(?:not|no|never|avoid|without|don't|doesn't|isn't|"
                      r"aren't|shouldn't|mustn't|cannot|can't)\b", FLAGS)
NONSPEECH_AFTER = re.compile(
    r"^[\s,-]*(?:(?:and|a|an|deep|long|gentle|soft|drawn-out)\s+)*"
    r"(?:exhale|inhale|breath|breathing|sigh|yawn)\b", FLAGS)
NONSPEECH_BEFORE = re.compile(
    r"\b(?:breathing|breathes?|fading|diminishing|exhaling|inhaling|sighing|"
    r"yawning)(?:\s+(?:out|in|the|your|its|their|a|tension|into|silence|away)){0,5}\s*$", FLAGS)
FADE_AFTER = re.compile(r"^\s+(?:fading|diminishing|swelling|rising|falling)\b", FLAGS)
VOLUME_PITCH_AFTER = re.compile(
    r"^[\s,-]*(?:changing|raising|lowering|increasing|decreasing|modulating)"
    r"\s+(?:\w+\s+){0,3}(?:pitch|volume)\b", FLAGS)
VOLUME_PITCH_BEFORE = re.compile(
    r"\b(?:pitch|volume)\s+(?:(?:rises?|falls?|fades?|diminishes?)\s+)?$", FLAGS)
STYLE_AFTER = re.compile(
    r"^[\s,-]*(?:warmth|anticipation|joy|clarity|finesse|ease)\b", FLAGS)
METAPHOR = re.compile(r"\b(?:as if|as though|like)\b", FLAGS)
FEATURES = {
    "literal_slow": SLOW,
    "pace_synonym": SYNONYM,
    "word_by_word": WORDWISE,
    "deceleration": DECELERATE,
    "pause_or_hesitation": re.compile(
        r"\b(?:paus\w*|gap\w*|silence|hesitat\w*)\b", FLAGS),
    "elongation_or_drawl": re.compile(
        r"\b(?:drawn[ -]out|drawl\w*|elongat\w*|stretch\w*)\b", FLAGS),
    "ambiguous_measured_deliberate": re.compile(
        r"\b(?:measured|deliberate(?:ly)?|relaxed)\b", FLAGS),
    "emotion_or_softness": re.compile(
        r"\b(?:sad\w*|melanchol\w*|sorrow\w*|somber|cry\w*|sob\w*|"
        r"gentle|calm|soft|breathy|astonish\w*)\b", FLAGS),
}


def normalize(text):
    return text.lower().replace("’", "'").replace("–", "-").replace("—", "-")


def classify(condition):
    """Keep accepted, excluded, and ambiguous evidence separately for review."""
    text = normalize(condition)
    evidence = []
    for clause_match in CLAUSES.finditer(text):
        clause = clause_match.group()
        for rule, pattern in (("literal_slow", SLOW), ("pace_synonym", SYNONYM),
                              ("word_by_word", WORDWISE), ("deceleration", DECELERATE)):
            for match in pattern.finditer(clause):
                before, after = clause[:match.start()], clause[match.end():]
                preceding = " ".join(re.findall(r"[a-z]+(?:'[a-z]+)?", before)[-6:])
                status, reason = "accepted", "explicit slow-reading wording"
                if NEGATION.search(preceding):
                    status, reason = "review", "negation nearby; verify its scope"
                elif (NONSPEECH_AFTER.search(after) or NONSPEECH_BEFORE.search(before)
                      or VOLUME_PITCH_AFTER.search(after) or VOLUME_PITCH_BEFORE.search(before)
                      or (match.group() == "slowly" and FADE_AFTER.search(after))):
                    status, reason = "excluded", "breath, sound effect, pitch, or volume scope"
                elif rule == "pace_synonym":
                    window = (" ".join(before.split()[-5:]) + " " + match.group()
                              + " " + " ".join(after.split()[:5]))
                    if STYLE_AFTER.search(after):
                        status, reason = "excluded", "describes a quality rather than reading speed"
                    elif not RATE.search(window):
                        status, reason = "review", "synonym without nearby speech-rate wording"
                elif rule == "word_by_word":
                    if METAPHOR.search(before):
                        status, reason = "review", "word-by-word occurs inside a comparison"
                    else:
                        reason = "explicit word-by-word delivery"
                elif rule == "deceleration" and not RATE.search(clause):
                    status, reason = "review", "deceleration without an explicit speech-rate target"
                evidence.append({"rule": rule, "match": match.group(),
                                 "span": [clause_match.start() + match.start(),
                                          clause_match.start() + match.end()],
                                 "status": status, "reason": reason})
    accepted = any(e["status"] == "accepted" for e in evidence)
    review = any(e["status"] == "review" for e in evidence)
    # An uncertain synonym does not cancel a separate explicit "speak slowly".
    # Possible negation conflicts still require review even with positive evidence.
    conflict = any(e["reason"].startswith("negation") for e in evidence)
    decision = ("review" if conflict else "explicit_slow_candidate" if accepted
                else "review" if review else "default")
    return {"decision": decision, "evidence": evidence,
            "features": [name for name, pattern in FEATURES.items() if pattern.search(text)]}


