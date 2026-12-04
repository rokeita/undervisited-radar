#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out:
the eligible games (visits < 25,000) most likely to pass 100,000
total visits within the 30 days after the snapshot, likeliest first,
at most 10 ids. An empty list is written when the week looks like a
nothing-broke-out week.

Method (fitted on the 12 public practice snapshots):
  * Per game, a spike-robust recent level is taken from the last few
    non-zero daily counts, capping any day above 3x the median day
    (one-day spikes that fade must not inflate the level).
  * Log-linear growth slopes over the last 3, 7 and 14 days, the
    favorites share and the session length feed a small linear model
    of log(future 30-day visits). New launches (4 or fewer non-zero
    days) get their own model: their slope is mostly noise, so level,
    favorites, session length and the first-to-last day ratio carry it.
  * A second small model predicts the residual spread, which is much
    wider for launches and for fast growers, so a game's breakout
    probability is the normal tail P(predicted log future visits >
    log visits still needed). Games are ranked by that probability.
  * A week-type gate: the platform-wide trend (log ratio of the last
    three days' total visits to the first three) separates
    nothing-broke-out weeks (at or below ~0.04 in practice) from
    breakout weeks (0.13 and up). Below 0.08 the answer is empty,
    since any pick scores 0 on such a week while an empty list
    scores 1.
  * Otherwise the top games with probability at least 0.05 are
    picked (at most 10), so short lists on quiet weeks and full
    lists on viral weeks.

Only the standard library is used. The program is deterministic:
identical input bytes always produce identical output bytes.
"""

import json
import math
import os

# --- Fitted weights (ordinary least squares on the 12 practice weeks) ---

# Launch model (games with at most 4 non-zero days):
#   mu inputs: [1, log(level+1), favorites share, log(session),
#               week trend, slope14, log(last/first non-zero day)]
LAUNCH_MU = [3.268543, 0.784209, 4.217927, 0.365932, 1.094332,
             -0.397752, 1.25552]
#   log sigma inputs: [1, favorites share, log(session)]
LAUNCH_SIG = [-1.344469, -0.525419, 0.31243]

# Established-game model:
#   mu inputs: [1, log(level+1), slope7, slope14, slope3,
#               favorites share, log(session), log(days since release),
#               log(spike+1), log(acceleration), week trend]
STEADY_MU = [3.355873, 1.021829, -3.994147, 8.392506, 0.75359,
             1.270013, 0.103685, -0.025612, -0.403038, 1.29036,
             0.300635]
#   log sigma inputs: [1, max(0, slope14), log(spike+1),
#                      favorites share, flat-game flag]
STEADY_SIG = [-1.336147, 3.893412, 0.035092, 0.588406, 0.096773]

PICK_MIN = 0.05    # minimum breakout probability to list a game
WEEK_GATE = 0.08   # platform trend below this -> empty list
ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10


def median(values):
    """Median of a non-empty list of numbers (average of the middle two)."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def log_slope(days):
    """Least-squares slope of log(daily visits) against day index,
    using only the days with visits above zero. Zero when fewer
    than two positive days are present."""
    points = [(i, math.log(v)) for i, v in enumerate(days) if v > 0]
    if len(points) < 2:
        return 0.0
    n = len(points)
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    denom = sum((p[0] - mean_x) ** 2 for p in points)
    if denom == 0.0:
        return 0.0
    return sum((p[0] - mean_x) * (p[1] - mean_y) for p in points) / denom


def normal_cdf(z):
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def game_features(game, week_trend):
    """Compute the per-game features used by the fitted models."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    nonzero = [v for v in daily if v > 0]
    nz = len(nonzero)

    # Spike-robust view: cap any day above 3x the median day, so a
    # one-day spike (and its decaying tail) cannot inflate the level.
    med = median(nonzero) if nonzero else 0.0
    if med > 0:
        clean = [min(v, 3.0 * med) for v in daily]
    else:
        clean = list(daily)
    clean_nonzero = [v for v in clean if v > 0]

    if clean_nonzero:
        level = sum(clean_nonzero[-3:]) / len(clean_nonzero[-3:])
        recent7 = clean_nonzero[-7:]
        mean7 = sum(recent7) / len(recent7)
    else:
        level = 0.0
        mean7 = 0.0

    slope3 = log_slope(clean[-3:])
    slope7 = log_slope(clean[-7:])
    slope14 = log_slope(clean)

    if len(clean_nonzero) >= 2 and clean_nonzero[0] > 0:
        last_first = clean_nonzero[-1] / clean_nonzero[0]
    else:
        last_first = 1.0

    favorites = game.get("favorites") or 0
    session = game.get("avg_session_min") or 0.0
    days_since_release = game.get("days_since_release") or 1

    return {
        "level": level,
        "slope3": slope3,
        "slope7": slope7,
        "slope14": slope14,
        "last_first": last_first,
        "accel": (level + 1.0) / (mean7 + 1.0),
        "spike": (max(daily) / med) if (daily and med > 0) else 0.0,
        "fav": favorites / visits if visits > 0 else 0.0,
        "sess": max(session, 0.1),
        "dsr": max(days_since_release, 1),
        "nz": nz,
        "need": BREAKOUT_TARGET - visits,
        "launch": nz <= 4,
        "flat": 1.0 if (abs(slope14) < 0.03 and nz >= 8) else 0.0,
        "week": week_trend,
    }


def breakout_probability(feat):
    """Estimated probability that this game reaches 100,000 visits
    within 30 days, from the fitted log-normal future-visits model."""
    if feat["launch"]:
        mu = (
            LAUNCH_MU[0]
            + LAUNCH_MU[1] * math.log(feat["level"] + 1.0)
            + LAUNCH_MU[2] * feat["fav"]
            + LAUNCH_MU[3] * math.log(feat["sess"])
            + LAUNCH_MU[4] * feat["week"]
            + LAUNCH_MU[5] * feat["slope14"]
            + LAUNCH_MU[6] * math.log(feat["last_first"])
        )
        log_sigma = (
            LAUNCH_SIG[0]
            + LAUNCH_SIG[1] * feat["fav"]
            + LAUNCH_SIG[2] * math.log(feat["sess"])
        )
        sigma = min(1.6, max(0.5, math.exp(log_sigma)))
    else:
        mu = (
            STEADY_MU[0]
            + STEADY_MU[1] * math.log(feat["level"] + 1.0)
            + STEADY_MU[2] * feat["slope7"]
            + STEADY_MU[3] * feat["slope14"]
            + STEADY_MU[4] * feat["slope3"]
            + STEADY_MU[5] * feat["fav"]
            + STEADY_MU[6] * math.log(feat["sess"])
            + STEADY_MU[7] * math.log(feat["dsr"])
            + STEADY_MU[8] * math.log(feat["spike"] + 1.0)
            + STEADY_MU[9] * math.log(feat["accel"])
            + STEADY_MU[10] * feat["week"]
        )
        log_sigma = (
            STEADY_SIG[0]
            + STEADY_SIG[1] * max(0.0, feat["slope14"])
            + STEADY_SIG[2] * math.log(feat["spike"] + 1.0)
            + STEADY_SIG[3] * feat["fav"]
            + STEADY_SIG[4] * feat["flat"]
        )
        sigma = min(1.4, max(0.35, math.exp(log_sigma)))
    return normal_cdf((mu - math.log(feat["need"])) / sigma)


def week_trend(games):
    """Platform-wide trend: log ratio of total daily visits over the
    last three days to the first three days, across all games."""
    if not games:
        return 0.0
    n_days = len(games[0].get("daily_visits") or [])
    if n_days == 0:
        return 0.0
    k = min(3, n_days)
    first = sum(sum(g.get("daily_visits")[:k]) for g in games)
    last = sum(sum(g.get("daily_visits")[-k:]) for g in games)
    return math.log((last + 1.0) / (first + 1.0))


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    trend = week_trend(games)
    if trend < WEEK_GATE:
        # A nothing-broke-out week: any pick scores 0, an empty
        # list scores 1.
        return []
    scored = []
    for game in games:
        visits = game.get("visits") or 0
        if visits >= ELIGIBLE_MAX:
            continue
        game_id = game.get("id")
        if not isinstance(game_id, str):
            continue
        feat = game_features(game, trend)
        prob = breakout_probability(feat)
        scored.append((prob, game_id))
    # Highest probability first; id order breaks ties deterministically.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for prob, gid in scored if prob >= PICK_MIN][:MAX_PICKS]


def find_dirs():
    """Locate the input/output directories the grader mounts.

    The grader mounts one case at /input/<id>.in and reads the answer
    from /output/<id>.out. Its process driver stands in for those
    mounts with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, so those
    environment variables win when set.
    """
    env_in = os.environ.get("MAKEFUN_INPUT_DIR")
    env_out = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if env_in:
        return env_in, env_out or "/output"
    if os.path.isdir("/input"):
        return "/input", "/output"
    if os.path.isdir("input"):
        return "input", "output"
    return ".", "."


def main():
    in_dir, out_dir = find_dirs()
    os.makedirs(out_dir, exist_ok=True)
    try:
        os.chmod(out_dir, 0o755)
    except OSError:
        pass
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
            ranked = rank_snapshot(snapshot)
        except Exception:
            # A malformed snapshot still gets a valid (empty) answer.
            ranked = []
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": ranked}) + "\n")
        # The grader reads /output as another user: keep the file
        # world-readable.
        try:
            os.chmod(out_path, 0o644)
        except OSError:
            pass


if __name__ == "__main__":
    main()
