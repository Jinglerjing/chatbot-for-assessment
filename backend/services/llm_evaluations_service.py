# llm_evaluations_service.py
"""
Generate and store leadership evaluation narratives with strict JSON output,
using your unified llm_client.chat(...) interface.

Flow
----
1) Load inputs:
   - Theme catalog from `themes` (theme_id, theme_name, description)
   - Theme scores (pct_i) from `assessment_verdicts.theme_verdicts` by submission_id
   - Participant name from `assessment_submissions` (adjust if needed)

2) Build strict JSON prompts (llm_prompt_json.build_messages).

3) Call LLM via your `llm_client.chat(messages, provider=..., model=..., ...)`
   -> returns (text, meta). We parse the first JSON object from `text`.

4) Validate JSON and write to `llm_evaluations`:
   - generated.overall = {score, level, summary}
   - generated.themes  = [{theme_id, theme_name, score, level, evaluation}, ...]
   - source_snapshot.overall/themes for stable numeric snapshot (charts/tables)
"""

from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from mongo_client import get_db
from llm_prompts import build_messages, LEVELS
from llm_client import chat as llm_chat  # your provider-agnostic client

# --- Canonical theme map & normaliser ---
CANON = {
    "t1": "Current Leadership Status",
    "t2": "Asking Questions & Giving and Receiving Feedback",
    "t3": "Engaging in Complex Business Communications",
    "t4": "🧑Managing as a Boss & as a Coach",
    "t5": "Leading Teams and Managing Projects",
    "t6": "Solving Complex Problems",
    "t7": "Negotiating Complex Situations for Better Business Outcomes",
    "t8": "Managing my Precious Energy",
    "t9": "Sustaining a Successful Mindset",
    "t10": "Diversity in the workplace",
    "t11": "Organisational insight and strategy",
}
EXPECTED = set(CANON.keys())

def _normalise_themes(raw):
    out, seen = [], set()
    for t in (raw or []):
        tid = t.get("theme_id")
        if tid in CANON and tid not in seen:
            seen.add(tid)
            out.append({
                "theme_id": tid,
                "theme_name": CANON[tid],   # enforce canonical name
                "score": int(t.get("score", 0)),
                "level": str(t.get("level", "")),
                "evaluation": str(t.get("evaluation", "")).strip()
            })
    # fill any missing themes with placeholders
    missing = EXPECTED - seen
    for tid in sorted(missing):
        out.append({
            "theme_id": tid,
            "theme_name": CANON[tid],
            "score": 0,
            "level": "",
            "evaluation": ""
        })
    # stable order
    out.sort(key=lambda x: x["theme_id"])
    return out


# -----------------------------
# Mongo helpers
# -----------------------------
def get_participant_name(db, submission_id: str) -> str:
    sub = db["assessment_submissions"].find_one({"submission_id": submission_id}) \
          or db["assessment_submissions"].find_one({"_id": submission_id})
    if sub:
        for k in ("participant_name", "name", "user_name"):
            if sub.get(k):
                return str(sub[k])
        if isinstance(sub.get("participant"), dict) and sub["participant"].get("name"):
            return str(sub["participant"]["name"])
    return "Participant"

def fetch_theme_catalog(db) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for d in db["themes"].find({}):
        tid = d.get("theme_id") or d.get("id") or d.get("_id")
        if not tid:
            continue
        out.append({
            "theme_id": str(tid),
            "theme_name": d.get("name") or d.get("theme_name") or str(tid),
            "description": d.get("description") or d.get("desc") or "",
        })
    return out

# allow level computer
ALLOWED_LEVELS = set(LEVELS)

def compute_level(score: int) -> str:
    if score >= 90: return "Outstanding"
    if score >= 75: return "Advanced"
    if score >= 60: return "High"
    if score >= 45: return "Medium"
    return "Low"



def fetch_theme_scores_and_levels(db, submission_id: str, debug: bool = False):
    """
    Returns:
      - theme_scores: {theme_id: pct_i}
      - theme_levels: {theme_id: level_str}
      - overall_level: str | None
      - overall_score: int | None
    Pulls from assessment_verdicts:
      - theme_verdicts.{tid}.pct_i / .level
      - overall.pct_i / overall.level
    """
    v = db["assessment_verdicts"].find_one({"submission_id": submission_id}) or {}

    if debug:
        print("[debug] assessment_verdicts keys:", list(v.keys()))

    theme_scores, theme_levels = {}, {}
    tv = v.get("theme_verdicts")
    if isinstance(tv, dict) and tv:
        if debug:
            print("[debug] theme_verdicts count:", len(tv))
        for tid, info in tv.items():
            if info is None: 
                continue
            if "pct_i" in info:
                theme_scores[tid] = int(info["pct_i"])
            if "level" in info and isinstance(info["level"], str):
                theme_levels[tid] = info["level"]

    # fallbacks (if you still have old shapes)
    if not theme_scores and isinstance(v.get("themes"), list):
        for t in v["themes"]:
            if t.get("theme_id"):
                theme_scores[t["theme_id"]] = int(t.get("pct_i", 0))
                if "level" in t:
                    theme_levels[t["theme_id"]] = t["level"]

    if not theme_scores and isinstance(v.get("theme_scores"), dict):
        for tid, obj in v["theme_scores"].items():
            theme_scores[tid] = int(obj.get("pct_i", 0))
            if "level" in obj:
                theme_levels[tid] = obj["level"]

    if not theme_scores and isinstance(v.get("verdicts"), dict):
        for tid, val in v["verdicts"].items():
            theme_scores[tid] = int(val)

    overall = v.get("overall") or {}
    overall_score = overall.get("pct_i")
    try:
        overall_score = int(overall_score) if overall_score is not None else None
    except Exception:
        overall_score = None
    overall_level = overall.get("level") if isinstance(overall.get("level"), str) else None

    return theme_scores, theme_levels, overall_score, overall_level


def fetch_overall_score(db, submission_id: str) -> Optional[int]:
    v = db["assessment_verdicts"].find_one({"submission_id": submission_id}, {"overall": 1})
    try:
        return int(v.get("overall", {}).get("pct_i"))
    except Exception:
        return None


def _repair_payload_ids(
    data: Dict[str, Any],
    theme_scores: Dict[str, int],
    theme_levels: Dict[str, str],
    theme_catalog: List[Dict[str, str]],
) -> Dict[str, Any]:
    cat_map = {t["theme_id"]: t for t in theme_catalog}
    want_ids = list(theme_scores.keys())
    want_set = set(want_ids)

    got_list = data.get("themes") or []
    got_map = {t.get("theme_id"): t for t in got_list if isinstance(t, dict) and "theme_id" in t}
    got_set = set(got_map.keys())

    # add missing
    for tid in [tid for tid in want_ids if tid not in got_set]:
        meta = cat_map.get(tid, {"theme_name": tid, "description": ""})
        score = int(theme_scores[tid])
        level = theme_levels.get(tid)
        stub_eval = (
            f"{meta.get('theme_name', tid)}: With a score of {score}"
            + (f" ({level})" if level else "")
            + ", they demonstrate performance consistent with the theme’s description. "
            f"{(meta.get('description') or '').strip()}"
        ).strip()
        got_map[tid] = {
            "theme_id": tid,
            "theme_name": meta.get("theme_name", tid),
            "score": score,
            "level": level if level else "",
            "evaluation": stub_eval,
        }

    # drop extras
    for tid in list(got_set - want_set):
        got_map.pop(tid, None)

    # enforce DB truth + catalog name for ALL themes
    for tid in want_ids:
        if tid in got_map:
            meta = cat_map.get(tid, {"theme_name": tid})
            # score & level from DB
            got_map[tid]["score"] = int(theme_scores[tid])
            if theme_levels.get(tid):
                got_map[tid]["level"] = theme_levels[tid]
            # name from catalog (normalize/strip just in case)
            got_map[tid]["theme_name"] = str(meta.get("theme_name", tid)).strip()

    # rebuild in the exact order
    data["themes"] = [got_map[tid] for tid in want_ids if tid in got_map]
    return data
    

# -----------------------------
# Validation & storage
# -----------------------------


def validate_payload(
    data: Dict[str, Any],
    theme_scores: Dict[str, int],
    theme_levels: Dict[str, str],
    theme_catalog: List[Dict[str, str]],
    overall_level_db: Optional[str] = None,
) -> Dict[str, Any]:
    assert isinstance(data, dict), "LLM response is not a JSON object"
    assert "overall" in data and "themes" in data, "Missing overall/themes keys"
    cat_map = {t["theme_id"]: t for t in theme_catalog}

    # overall
    o = data["overall"]
    assert isinstance(o.get("score"), int) and 0 <= o["score"] <= 100, "Invalid overall.score"
    # overall
    if overall_level_db:
        assert o.get("level") == overall_level_db, f"overall.level must match DB: {overall_level_db}"
    # else (DB has no overall level) you may keep:
    else:
        assert o.get("level") in ALLOWED_LEVELS, "Invalid overall.level"


    # themes
    ids_from_scores = set(theme_scores.keys())
    th_list = data["themes"]
    assert isinstance(th_list, list) and th_list, "themes must be non-empty list"
    ids_from_output = {t.get("theme_id") for t in th_list}
    assert ids_from_output == ids_from_scores, f"Theme IDs mismatch. expected={ids_from_scores} got={ids_from_output}"

    for t in th_list:
        tid = t["theme_id"]
        assert tid in cat_map, f"Unknown theme_id {tid} not in catalog"
        assert t["theme_name"] == cat_map[tid]["theme_name"], "theme_name must match catalog"
        assert t["score"] == int(theme_scores[tid]), "score must match assessment_verdicts"
        # If DB provides a level for this theme, enforce exact match
        lvl_db = theme_levels.get(tid)
        if lvl_db:
            assert t.get("level") == lvl_db, f"theme {tid} level must match DB: {lvl_db}"
        else:
            assert t.get("level") in ALLOWED_LEVELS, f"Invalid level for {tid}"

    return data


def write_llm_evaluation(
    db,
    submission_id: str,
    data: Dict[str, Any],
    theme_catalog: List[Dict[str, str]]
) -> None:
    now = datetime.now(timezone.utc)

    # ---- Canonical map from catalog ----
    cat_map: Dict[str, Dict[str, Any]] = {
        t["theme_id"]: t for t in (theme_catalog or []) if "theme_id" in t
    }
    expected_ids = list(cat_map.keys())

    # ---- Normalise incoming themes: dedupe, enforce names, fill missing ----
    raw_by_id: Dict[str, Dict[str, Any]] = {
        t["theme_id"]: t for t in (data.get("themes") or [])
        if isinstance(t, dict) and t.get("theme_id") in cat_map
    }

    normalised_themes: List[Dict[str, Any]] = []
    for tid in sorted(expected_ids):
        cat = cat_map[tid]
        src = raw_by_id.get(tid, {})
        normalised_themes.append({
            "theme_id": tid,
            "theme_name": cat.get("theme_name", ""),           # enforce canonical name
            "score": int(src.get("score", 0)),
            "level": str(src.get("level", "")),
            "evaluation": str(src.get("evaluation", "")).strip()
        })

    # ---- Snapshot list (human-readable + descriptions from catalog) ----
    snapshot_themes = [{
        "theme_id": t["theme_id"],
        "theme_name": t["theme_name"],
        "description": cat_map[t["theme_id"]].get("description", ""),
        "pct_i": t["score"],
        "level": t["level"],
    } for t in normalised_themes]

    # ---- Build update doc ----
    upd = {
        "generated": {
            "overall": {
                "summary": data["overall"]["evaluation"],
                "score": data["overall"]["score"],
                "level": data["overall"]["level"],
                "bullets": []
            },
            # store the normalised themes (fixed names, complete set)
            "themes": normalised_themes,
            "next_steps_global": [],
            "word_count": None,
            "raw_text": ""  # keep empty; canonical fields above are the source of truth
        },
        "source_snapshot": {
            "overall": {
                "pct_i": data["overall"]["score"],
                "level": data["overall"]["level"],
                "min_pct": 0,
                "max_pct": 100
            },
            "themes": snapshot_themes
        },
        "updated_at": now
    }

    # ---- Upsert and log clearly ----
    res = db["llm_evaluations"].update_one(
        {"submission_id": submission_id},
        {"$set": upd, "$setOnInsert": {"submission_id": submission_id, "created_at": now}},
        upsert=True
    )

    if res.upserted_id:
        print(f"[ok] inserted new evaluation: {res.upserted_id}")
    elif res.matched_count and res.modified_count:
        print(f"[ok] updated existing evaluation for submission_id={submission_id}")
    elif res.matched_count and not res.modified_count:
        print(f"[ok] no changes (already up to date) for submission_id={submission_id}")
    else:
        raise RuntimeError("[error] write failed: no match and no upsert occurred")


# -----------------------------
# LLM output parsing
# -----------------------------
def _extract_first_json(text: str) -> Dict[str, Any]:
    """
    Extracts the first top-level JSON object from possibly noisy text.
    Works across providers that don't guarantee JSON mode.
    """
    start = text.find("{")
    if start == -1:
        raise ValueError("No '{' found in LLM output.")
    depth = 0
    in_string = False
    esc = False
    for i, ch in enumerate(text[start:], start):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i+1])
    raise ValueError("Unbalanced JSON braces in LLM output.")

# -----------------------------
# Orchestrator
# -----------------------------


def generate_and_store_evaluation(
    
    
    submission_id: str,
    provider: str,
    model: Optional[str] = None,
    overall_hints: str = "",
    json_mode: bool = True,  
    temperature: float = 0.0,
    max_new_tokens: int = 2480,
    timeout_s: int = 60,
    debug_scores: bool = False,
) -> str:
    db = get_db()
    participant_name = get_participant_name(db, submission_id)
    theme_catalog = fetch_theme_catalog(db)
    theme_scores, theme_levels, overall_score_db, overall_level_db = fetch_theme_scores_and_levels(
    db, submission_id, debug=debug_scores
)
    if not theme_scores:
        raise RuntimeError(f"No theme scores (pct_i) found for submission {submission_id} in assessment_verdicts")


    messages = build_messages(
        participant_name=participant_name,
        submission_id=submission_id,
        theme_catalog=theme_catalog,
        theme_scores=theme_scores,
        overall_hints=overall_hints,
    )

    # Call your unified client (returns raw text and meta)
    raw_text, meta = llm_chat(
        messages,
        provider=provider,
        model=model,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        timeout_s=timeout_s,
        json_mode=json_mode,
    )

    # ... inside generate_and_store_evaluation(...)

    # Parse JSON
    print("\n=== RAW LLM OUTPUT START ===")
    print(raw_text)
    print("=== RAW LLM OUTPUT END ===\n")

    try:
        data = json.loads(raw_text)
    except Exception:
        data = _extract_first_json(raw_text)
    
    # Normalise themes to ensure all IDs present and canonical names
    data["themes"] = _normalise_themes(data.get("themes"))


    # Overwrite overall from DB if available
    if overall_score_db is not None:
        data.setdefault("overall", {})["score"] = int(overall_score_db)
    if overall_level_db:
        data.setdefault("overall", {})["level"] = overall_level_db

    # Repair themes to include all IDs and enforce DB score/level + catalog names
    data = _repair_payload_ids(data, theme_scores, theme_levels, theme_catalog)
    
    # ----- OPTIONAL DEBUG (put this RIGHT HERE, not at top-level) -----
    cat_map = {t["theme_id"]: t for t in theme_catalog}
    for t in data.get("themes", []):
        exp = str(cat_map[t["theme_id"]]["theme_name"]).strip()
        got = str(t.get("theme_name", "")).strip()
        if exp != got:
            print(f"[debug] name mismatch for {t['theme_id']}: expected='{exp}' got='{got}'")
    # ------------------------------------------------------------------

    # Validate and store
    data = validate_payload(
        data,
        theme_scores=theme_scores,
        theme_levels=theme_levels,
        theme_catalog=theme_catalog,
        overall_level_db=overall_level_db,
    )
    write_llm_evaluation(db, submission_id, data, theme_catalog)


# -----------------------------
# CLI
# -----------------------------
def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission-id", required=True)
    ap.add_argument("--provider", required=True, help="hf | xai | ollama | openai (whatever your client supports)")
    ap.add_argument("--model", default=None, help="Model override for the chosen provider")
    ap.add_argument("--overall-hints", default="")
    ap.add_argument("--json-mode", action="store_true", help="Force strict JSON mode where supported (Ollama/OpenAI).")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--timeout-s", type=int, default=60)
    ap.add_argument("--debug-scores", action="store_true")
    return ap.parse_args()

if __name__ == "__main__":
    args = _parse_args()
    print(f"[run] submission_id={args.submission_id} provider={args.provider} model={args.model}")
    try:
        _id = generate_and_store_evaluation(
            submission_id=args.submission_id,
            provider=args.provider,
            model=args.model,
            overall_hints=args.overall_hints,
            json_mode=bool(args.json_mode),
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            timeout_s=args.timeout_s,
            debug_scores=bool(args.debug_scores),
        )
        print(f"[ok] stored evaluation: {_id}")
    except Exception as e:
        print("[error]", e)
        raise
