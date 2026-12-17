"""transfer/gate/*.csv + script.json -> out/door03_<version>.mp4

The numbers on screen and in the narration come from the gate logs,
so a new replay only needs this script to run again.

In script.json a "|" marks a cut: the picture moves to the next step when the
word after it is spoken. Word times come from the speech engine.

Usage: python build.py <version> [--no-render]      e.g. python build.py v02 --v2 for the SignalV2 design
"""
import asyncio
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import edge_tts
import pandas as pd

ROOT = Path(__file__).resolve().parent
VOICE, RATE, FPS = "en-US-AndrewNeural", "-5%", 30
GAP, SCENE_GAP = 0.45, 1.0  # silence after a beat, and after the last beat of a scene
LEAD = 2                    # frames the picture leads the word

GATE = ROOT.parent / "transfer" / "gate"
log = lambda name: pd.read_csv(GATE / f"{name}.csv")
judged = lambda *names: pd.concat([log(n) for n in names]).dropna(subset=["gain"])
rows = lambda g: [{"name": r.experiment.split("_", 1)[1].replace("_", " "), "gain": r.gain, "lo": r.lo, "hi": r.hi,
                   "run": r.decision == "approve"} for r in g.itertuples()]
replay, live = log("replay").set_index("session"), log("94f9be")
noise, signal = judged("edfc58", "676493"), judged("806daf")
e, f = replay.loc["edfc58"], replay.loc["806daf"]
facts = {
    "n_noise": len(noise), "n_signal": int((signal.decision == "approve").sum()),
    "skipped": int(replay.skipped.sum()), "total": int(replay.experiments.sum()),
    "tokens_skipped": int(replay.tokens_skipped.sum()), "tokens_all": int(replay.tokens_all.sum()),
    "live_written": len(live), "live_skipped": int((live.decision == "skip").sum()),
    "noise_diff": e.tabpfn4_diff, "noise_lo": e.tabpfn4_lo, "noise_hi": e.tabpfn4_hi,
    "flights_run": int(f.experiments - f.skipped), "flights_total": int(f.experiments),
    "flights_gated": f.tabpfn4_gated, "flights_autofit": f.tabpfn4_autofit,
    "flights_diff": f.tabpfn4_diff, "flights_lo": f.tabpfn4_lo, "flights_hi": f.tabpfn4_hi,
    # Measured after the sessions, not in a csv: see the README tables.
    "live_tokens": 108_000, "nogate_tokens": 180_000, "live_runs": 10, "nogate_runs": 15,
    "live_auc": 0.80102, "nogate_auc": 0.80068, "wrong_skip": 0.00229,
}
facts["pct"] = round(100 * facts["tokens_skipped"] / facts["tokens_all"])
# The script makes claims in words. Stop if a new run makes one of them false.
assert (noise.decision == "skip").all() and (noise.lo <= 0).all(), "noise: an attrition column set now passes the gate"
assert e.tabpfn4_lo <= 0 <= e.tabpfn4_hi and f.tabpfn4_lo <= 0 <= f.tabpfn4_hi, "the gated pick no longer scores the same"
assert facts["live_written"] == 16 and facts["live_skipped"] == 7

spoken = facts
data = {"fps": FPS, "facts": {k: float(v) if isinstance(v, float) else v for k, v in facts.items()},
        "decisions": {"noise": rows(noise), "signal": rows(signal)}, "scenes": []}
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())


async def tts(text):
    """Return (file name, duration in s, [[start s, word], ...]), cached by text."""
    base = ROOT / "public" / "audio" / hashlib.sha1(f"{VOICE}{RATE}{text}".encode()).hexdigest()[:16]
    mp3, meta = base.with_suffix(".mp3"), base.with_suffix(".json")
    for attempt in range(6):  # the free speech service drops connections now and then
        if meta.exists():
            break
        try:
            words = []
            with open(mp3, "wb") as out:
                async for c in edge_tts.Communicate(text, VOICE, rate=RATE, boundary="WordBoundary").stream():
                    if c["type"] == "audio":
                        out.write(c["data"])
                    elif c["type"] == "WordBoundary":
                        words.append([c["offset"] / 1e7, c["text"]])
            meta.write_text(json.dumps(words))
        except Exception as e:
            print("speech retry:", type(e).__name__)
            await asyncio.sleep(3 * (attempt + 1))
    secs = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp3)]))
    return mp3.name, secs, json.loads(meta.read_text())


def cut_times(segments, words, secs):
    """Time at which each segment after the first starts to be spoken."""
    total = len(norm("".join(segments)))
    heard = sum(len(norm(w)) for _, w in words)
    times, pos = [], 0
    for seg in segments[:-1]:
        pos += len(norm(seg))
        if abs(heard - total) > 0.1 * total:  # engine spelled things differently: fall back
            times.append(secs * pos / total)
            continue
        seen = 0
        for start, w in words:
            if seen >= pos:
                times.append(start)
                break
            seen += len(norm(w))
        else:
            times.append(secs * pos / total)
    return times


def music():
    """Quiet synthetic bed (A minor drone with a slow pulse), made locally so it has no licence.
    Put your own track at public/music.mp3 and this step leaves it alone."""
    out = ROOT / "public" / "music.mp3"
    if out.exists():
        return
    tone = lambda hz, amp, lfo, ph: f"{amp}*sin(2*PI*{hz}*t)*(0.6+0.4*sin(2*PI*{lfo}*t+{ph}))"
    pad = "+".join([tone(110, 0.22, 0.07, 0), tone(164.81, 0.16, 0.11, 1), tone(220, 0.13, 0.09, 2),
                    tone(246.94, 0.09, 0.13, 3), tone(329.63, 0.07, 0.05, 4)])
    pulse = "0.5*sin(2*PI*55*t)*exp(-9*mod(t\\,0.75))"  # 80 beats per minute
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc={pad}+{pulse}:d=180:s=44100",
                           "-af", "lowpass=f=900,aecho=0.8:0.7:120:0.35,volume=-6dB,aformat=channel_layouts=stereo", str(out)])


async def main():
    (ROOT / "public" / "audio").mkdir(parents=True, exist_ok=True)
    music()
    n_words = 0
    for scene in json.loads((ROOT / "script.json").read_text()):
        at, steps, audio = 0, [], []
        for i, template in enumerate(scene["beats"]):
            segments = [s.strip() for s in template.format(**spoken).split("|")]
            text = " ".join(segments)
            n_words += len(text.split())
            # Spell the model name for the voice: "Tab P F N", letter by letter.
            name, secs, words = await tts(text.replace("TabPFN-", "Tab P F N "))
            audio.append({"file": f"audio/{name}", "from": at})
            steps += [at] + [at + max(0, round(t * FPS) - LEAD) for t in cut_times(segments, words, secs)]
            at += math.ceil((secs + (SCENE_GAP if i == len(scene["beats"]) - 1 else GAP)) * FPS)
        data["scenes"].append({"id": scene["id"], "frames": at, "steps": steps, "audio": audio})
        print(scene["id"], len(steps), "steps", steps)
    (ROOT / "public" / "data.json").write_text(json.dumps(data, indent=1))
    print(f"{n_words} words, {sum(s['frames'] for s in data['scenes']) / FPS:.0f} s")
    if "--no-render" not in sys.argv:
        subprocess.check_call(["npx", "remotion", "render", "SignalV2" if "--v2" in sys.argv else "Main", f"out/door03_{sys.argv[1]}.mp4",
                               "--props=public/data.json", "--log=error"], cwd=ROOT)


asyncio.run(main())
