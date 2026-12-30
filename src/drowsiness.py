"""
Turns eye and mouth states over time into a "drowsy" or "alert" decision.

All thresholds are in seconds, so they do not depend on the frame rate. They are starting values
chosen by hand. Tuning them on the labelled videos gave no clear gain (see report.md).
"""
import csv
import os
from dataclasses import dataclass

from src.config import DATA_DIR

VIDEO_FPS = 30   # frame numbers in the video sessions count frames at this rate
STATES_DIR = os.path.join(DATA_DIR, "video_states")


@dataclass(frozen=True)
class DrowsinessRule:
    window: float = 60.0          # look at the last minute
    min_history: float = 30.0     # do not use the closed share before this much video has been seen
    long_closure: float = 2.0     # eyes closed this long without a break -> drowsy
    closed_share: float = 0.15    # eyes closed for this share of the window (PERCLOS) -> drowsy
    yawns: int = 2                # this many yawns in the window -> drowsy
    min_yawn: float = 1.0         # a shorter open mouth is not counted as a yawn
    max_gap: float = 0.35         # a break this short (one frame at 6 per second) does not end an episode


def decide(times, eyes, mouths, rule=DrowsinessRule()):
    """
    `times` are seconds in ascending order; `eyes` and `mouths` hold 1 for closed / yawning and
    anything else for open / not yawning / unknown.
    Returns one set of reasons per frame, using only that frame and earlier ones. Empty = alert.
    """
    step = min((b - a for a, b in zip(times, times[1:])), default=0.0)   # time one frame stands for
    decisions = []
    closure = None          # [start, last closed frame]
    yawns = []              # [start, last yawning frame] per episode
    first = 0
    for i, now in enumerate(times):
        if eyes[i] == 1:
            if closure is None or now - closure[1] > rule.max_gap + 1e-6:
                closure = [now, now]
            closure[1] = now
        if mouths[i] == 1:
            if not yawns or now - yawns[-1][1] > rule.max_gap + 1e-6:
                yawns.append([now, now])
            yawns[-1][1] = now

        while times[first] <= now - rule.window:
            first += 1

        reasons = set()
        if eyes[i] == 1 and closure[1] - closure[0] + step >= rule.long_closure - 1e-6:
            reasons.add('long closure')
        if now - times[0] >= rule.min_history:
            closed = sum(e == 1 for e in eyes[first:i + 1])
            if closed / (i + 1 - first) >= rule.closed_share:
                reasons.add('closed share')
        recent = [y for y in yawns if y[1] > now - rule.window and y[1] - y[0] + step >= rule.min_yawn - 1e-6]
        if len(recent) >= rule.yawns:
            reasons.add('yawns')
        decisions.append(reasons)
    return decisions


def decide_sessions(states, rule=DrowsinessRule()):
    """{(session, frame_num): (eye, mouth)} -> {session: {frame_num: reasons}}"""
    sessions = {}
    for (session, frame), state in states.items():
        sessions.setdefault(session, []).append((frame, *state))
    out = {}
    for session, rows in sessions.items():
        rows.sort()
        frames, eyes, mouths = zip(*rows)
        out[session] = dict(zip(frames, decide([f / VIDEO_FPS for f in frames], eyes, mouths, rule)))
    return out


def save_states(name, eyes, mouths):
    """Saves one model's per-frame states; `eyes` and `mouths` are {(session, frame_num): 0 or 1}."""
    os.makedirs(STATES_DIR, exist_ok=True)
    with open(os.path.join(STATES_DIR, f"{name}.csv"), 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["session", "frame_num", "eye_closed", "yawning"])
        for key in sorted(set(eyes) | set(mouths)):
            writer.writerow([*key, eyes.get(key, 0), mouths.get(key, 0)])


def load_states(name):
    with open(os.path.join(STATES_DIR, f"{name}.csv"), encoding='utf-8', newline='') as f:
        return {(r["session"], int(r["frame_num"])): (int(r["eye_closed"]), int(r["yawning"]))
                for r in csv.DictReader(f)}
