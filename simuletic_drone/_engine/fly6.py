# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Score present observations from appearance, scene memory, short paths and learned verifiers."""

import numpy as np

from .rank5 import boxes, cues, unit
from .rank5 import grade as vote
from .sequence6 import History
from .sequence6 import grade as learned


def ingredients(X, net, policy):
    if not len(X):
        return
    z = X[:, :38]
    (
        x,
        y,
        w,
        h,
        watch,
        wide,
        sparse,
        day,
        fixed,
        connected,
        recur,
        rigid,
        literal,
        mean,
        vehicle,
        u,
        v,
        width,
        height,
        sky,
        broad,
        detail,
        count,
        light,
        std,
        edge,
        touch,
        contrast,
        dark,
        occupancy,
        now,
        past,
        surprise,
        far,
        prior,
        glide,
        drift,
        stuck,
    ) = z.T
    (
        last,
        earlier,
        peak,
        fixedscore,
        broadmove,
        slow,
        background,
        glide2,
        trail,
        run,
        link,
        velocity,
    ) = X[:, 38:].T
    q = cues(z)
    (
        primary,
        secondary,
        air,
        lift,
        boost,
        consent,
        guard,
        other,
        weak,
        nonair,
        continuity,
        crossing,
        early,
    ) = q.T
    loose = vote(q, policy["wide"])
    safe = vote(q, policy["base"])
    isolated = (
        unit((18.0 - edge) / 13.0)
        * unit((19.0 - touch) / 14.0)
        * unit((0.2 - occupancy) / 0.139)
        * unit((45.0 - std) / 31.0)
    )
    bright = unit((light - 56) / 65.0)
    clean = isolated * bright
    upper = unit(0.53 * sky + 0.63 * broad)
    strong = unit((sparse - 0.39) / 0.44)
    large = unit((width - 10.0) / 18.0)
    minsize = unit((width - 1.6) / 3.0) * unit((height - 1.2) / 2.3)
    dim = unit((contrast - 4.0) / 18.0) * minsize
    grounded = unit(0.77 * fixed + 0.57 * rigid + 0.63 * literal * connected)
    anchor = unit((recur - 0.38) / 0.46) * unit((mean - 0.32) / 0.51)
    static = unit(np.maximum(grounded, anchor * (0.62 + 0.38 * connected)))
    change = unit(np.maximum(0.65 * now + 0.49 * past, 0.83 * surprise + 0.34 * far))
    novelty = unit((1.0 - 0.94 * static) * change)
    moved = unit(0.67 * glide + 0.51 * trail + 0.55 * broadmove + 0.31 * glide2) * unit(
        1.05 - 0.89 * static
    )
    continuity = unit(
        np.maximum(0.56 * last + 0.56 * earlier, 0.65 * link + 0.57 * velocity)
    )
    history = unit(np.maximum(continuity, 2.1 * trail) * (0.7 + 0.41 * run))
    motion = unit(np.maximum(novelty, moved * unit(0.37 + 0.69 * change)))
    static = unit(
        np.maximum(
            guard,
            static * (0.41 + 0.6 * connected + 0.45 * unit((0.63 - sparse) / 0.5)),
        )
    )
    support = unit(0.63 * sky + 0.51 * broad + 0.44 * clean)
    background_risk = unit(connected * 0.72 + (1.0 - isolated) * 0.4)
    reliable = unit(np.maximum(0.75 * strong + 0.33 * large, 0.91 * clean * dim))
    occupant = (
        strong
        * unit(0.37 + 0.77 * large)
        * unit(0.34 + 0.68 * surprise + 0.46 * far + 0.61 * moved + 0.38 * support)
        * unit(1.0 - 0.93 * rigid)
    )
    stable = unit(
        static * unit(1.1 - 0.94 * occupant) + 0.54 * background * (1.0 - clean)
    )
    terrain = unit(
        (1.0 - air) * (0.5 + 0.47 * background_risk + 0.32 * unit((v - 0.45) / 0.33))
    )
    initial = (
        early
        * unit(0.29 + 0.78 * background_risk)
        * unit(1.0 - 0.91 * strong * large)
        * unit(1.0 - 0.88 * air * clean)
    )
    traffic = unit(0.71 * vehicle + 0.47 * unit((vehicle - 0.1) / 0.4))
    road = unit(0.1 + 0.82 * unit((v - 0.4) / 0.34) + 0.45 * traffic) * unit(
        1.0 - 0.9 * air
    )
    gate = unit(np.maximum(0.66 * air + 0.41 * clean, upper))
    orig = net[:, [0, 2, 5]].mean(1)
    time = net[:, [1, 3]].mean(1)
    score = unit(0.38 * orig + 0.33 * time + 0.29 * net[:, 4])
    trust = unit((score - 0.28) / 0.56)
    trusthi = unit((score - 0.6) / 0.31)
    raw = np.maximum.reduce([watch, day, sparse])
    alt = np.maximum.reduce([raw, wide])
    near = unit(0.68 * trust + 0.35 * history + 0.46 * reliable)
    active = unit(0.48 * novelty + 0.44 * moved + 0.42 * trail + 0.24 * near)
    normal = unit(0.27 * history + 0.6 * reliable + 0.47 * trusthi + 0.23 * motion)
    opening = unit(0.84 * air + 0.41 * clean) * unit(0.06 + 0.86 * dim + 0.3 * history)
    continuity = unit(np.maximum(history, prior) * (0.36 + 0.85 * motion))
    dyn = unit(np.maximum(continuity, moved) * unit(0.31 + 0.69 * active))
    bridge = unit(
        np.maximum(dyn, unit(0.61 * history + 0.58 * glide2) * motion)
        * unit(0.41 + 0.66 * trust)
        * unit(0.56 + 0.49 * dim)
    )
    learn = unit(
        score
        * unit(0.38 + 0.65 * dim)
        * unit(0.56 + 0.58 * motion)
        * unit(0.44 + 0.54 * history + 0.17 * trail)
    )
    clue = unit(0.83 * gate + 0.39 * motion + 0.4 * normal)
    color = unit((contrast - 5.0) / 24.0) * minsize
    return np.stack(
        [
            raw,
            alt,
            loose,
            safe,
            gate,
            opening,
            bridge,
            learn,
            trust,
            trusthi,
            motion,
            stable,
            terrain,
            initial,
            traffic,
            road,
            normal,
            history,
            occupant,
            color,
            air,
            score,
            primary,
            wide,
            day,
            sparse,
            reliable,
            large,
            grounded,
            clean,
        ],
        -1,
    )


def rate(a, p):
    (
        raw,
        alt,
        loose,
        safe,
        gate,
        opening,
        bridge,
        learn,
        trust,
        trusthi,
        motion,
        stable,
        terrain,
        initial,
        traffic,
        road,
        normal,
        history,
        occupant,
        color,
        air,
        score,
        primary,
        wide,
        day,
        sparse,
        reliable,
        large,
        grounded,
        clean,
    ) = a.T
    seed = np.maximum(day, sparse)
    base = np.maximum(seed, raw * unit(0.76 + 0.24 * normal))
    evidence = unit(np.maximum(opening, bridge * p["stretch"]))
    basic = np.maximum(base * (0.7 + 0.3 * normal), safe)
    reinforced = np.maximum(alt * unit(0.3 + 0.58 * evidence + 0.26 * trusthi), base)
    chase = reinforced * unit(0.17 + 0.85 * evidence + 0.22 * normal)
    spread = np.maximum(basic, chase)
    q = unit(np.maximum(bridge, learn) * unit(0.54 + trust * 0.61))
    power = 1.0 + p["gain"] * opening + p["follow"] * q * (0.28 + bridge * 0.75)
    raised = power * spread / (1.0 + (power - 1.0) * spread)
    peak = np.maximum(raised, loose * unit(0.11 + p["viewGain"] * gate + 0.61 * bridge))
    recover = (
        learn
        * unit((alt - p["floor"]) / max(0.014, p["floor"]))
        * unit(0.21 + 0.9 * bridge + 0.68 * opening)
    )
    vote = np.maximum(peak, recover * p["rescue"])
    certain = unit(1.0 - 0.54 * normal - 0.23 * trusthi - 0.22 * occupant)
    block = np.maximum.reduce(
        [stable * p["static"], initial * p["cold"], p["car"] * traffic]
    )
    block = np.maximum(block, p["land"] * unit(road + 0.28 * terrain) * certain)
    block = np.maximum(
        block,
        p["fragile"]
        * (1.0 - trusthi)
        * certain
        * unit(0.26 + terrain - 0.75 * opening),
    )
    keep = np.maximum(
        vote * (1.0 - unit(block)), p["backup"] * safe * (1.0 - unit(block * 0.89))
    )
    return np.round(unit(keep), 6)


class Flight:
    def __init__(self, nets, policy, options):
        self.nets = nets
        self.policy = policy
        self.settings = options
        self.links = History()

    def advance(self, z):
        return self.predict(self.links.advance(z))

    def predict(self, X):
        if not len(X):
            return {k: [] for k in self.settings}
        net = np.column_stack([learned(X, m) for m in self.nets])
        v = ingredients(X, net, self.policy)
        return {k: boxes(X, rate(v, p)) for k, p in self.settings.items()}


__all__ = ["History", "boxes", "learned", "unit"]
