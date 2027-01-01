# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Causal second opinions on tiny silhouettes and on attachments to the scene."""

import numpy as np

from .fusion3 import merge, similar
from .geometry8 import Context
from .glint8 import Scan
from .regional7 import Field, History, blend, boxes, learned, pool, refresh, unit
from .small8 import describe, predict


def patches(g, z):
    a, b, c = z[:, :3].T
    (
        center,
        noise,
        polarity,
        contrast,
        clearance,
        volume,
        signal,
        vary,
        body,
        texture,
        near,
        wire,
        extreme,
        scatter,
        density,
        cover,
        border,
        far,
    ) = z[:, 3:21].T
    delta = z[:, 3 + 30 : 3 + 39]
    direct = z[:, 3 + 39 : 3 + 48]
    top, mean, avg, off, scale, focus, gap, enter, crowd = np.maximum(delta, direct).T
    sky, water, street, building, trees, animal, soft, rim, surround, nearby, frac = g.T
    core = unit(np.maximum(sky, 0.77 * soft + 0.23 * surround))
    apparent = unit(1.42 * core)
    quiet = unit((0.14 - far) / 0.115) * unit((8.0 - noise) / 6.0)
    mild = unit((0.28 - far) / 0.24) * unit((28.0 - noise) / 19.0)
    distinct = unit(0.53 * quiet + 0.86 * mild) * unit((clearance - 1.08) / 2.3)
    moved = (
        unit((top - 3) / 12.0) * unit((scale - 0.24) / 0.54) * unit((mean - 0.05) / 3.0)
    )
    borderless = unit(1.14 - 5.0 * far - 1.1 * border) * unit((12.0 - wire) / 10.0)
    dense = unit((density - 0.11) / 0.44) * unit((0.52 - cover) / 0.33)
    ink = unit(0.25 + 0.74 * polarity)
    isolated = unit(0.7 * distinct + 0.31 * borderless + 0.37 * quiet)
    spatial = unit((1.35 + 0.6 * quiet) * apparent) * unit(
        1.04 - 1.2 * water - 0.95 * street - 0.68 * building
    )
    stable = unit((1.0 - moved) * unit(1.4 * borderless + 0.4 * mild))
    contrastOK = unit((contrast - 6.0) / 15.0)
    bright = unit((center - 50) / 76.0)
    coverage = unit((scatter + noise - 5) / 10)
    support = (
        unit((0.46 + 0.53 * ink) * (0.2 + 0.67 * dense + 0.68 * distinct)) * bright
    )
    outer = unit(1.0 - 2.8 * crowd) * unit(0.51 + (focus - 0.6) * 0.24)
    return np.column_stack(
        [
            a,
            b,
            c,
            sky,
            spatial,
            ink,
            isolated,
            moved,
            stable,
            dense,
            distinct,
            bright,
            borderless,
            contrastOK,
            support,
            outer,
            apparent,
            coverage,
        ]
    )


def small_score(v, p):
    (
        a,
        b,
        c,
        sky,
        spatial,
        ink,
        isolated,
        moved,
        stable,
        dense,
        distinct,
        bright,
        borderless,
        contrastOK,
        support,
        outer,
        apparent,
        coverage,
    ) = v.T
    base = [
        c,
        b,
        0.5 * (b + c),
        0.5 * (a + c),
        0.39 * b + 0.39 * c + 0.22 * a,
        np.maximum(0.55 * a + 0.45 * b, c * 0.86),
        np.minimum(c * 1.1, b * 1.25),
    ][p["kind"]]
    confidence = base * unit(p["zone"] * spatial) * unit(p["light"] + bright)
    active = moved * unit(0.37 + 0.64 * outer + 0.22 * isolated)
    still = unit(1.0 - coverage * p["ring"]) * stable * borderless * ink
    motion = unit(np.maximum(active, p["start"] * still) + p["passive"])
    caution = (
        unit(ink + p["white"])
        * unit(0.07 + p["clean"] * isolated)
        * unit(dense + p["mass"])
    )
    rank = confidence * motion * caution
    return np.round(
        rank
        * (1.0 - p["cut"])
        / np.maximum(1e-06, p["cut"] + rank * (1.0 - 2 * p["cut"])),
        6,
    )


def fields(X, g, q, vec, defaults, net=None):
    primary = blend(vec, defaults["horizon"])
    aerial = blend(vec, defaults["aerial"])
    general = blend(vec, defaults["general"])
    clear = blend(vec, defaults["clear"])
    (
        x,
        y,
        w,
        h,
        watch,
        full,
        sp,
        dy,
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
        blue,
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
    ) = X[:, :38].T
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
    sky, water, street, building, trees, animal, soft, rim, surround, near, fraction = (
        g.T
    )
    (
        attached,
        tether,
        alone,
        bright,
        fill,
        ring,
        noise,
        first,
        firstraw,
        fresh,
        freshraw,
        older,
        olderraw,
    ) = q.T
    core = unit(np.maximum(sky, 0.74 * soft + 0.26 * surround) * 1.51)
    possible = unit(0.58 * rim + 0.82 * near + 0.33 * soft)
    enough = unit(0.81 * core + 0.25 * possible)
    fragile = unit((contrast - 6) / 17.0) * unit((dark - 3) / 18.0)
    solid = unit((sp - 0.24) / 0.42)
    size = unit((width - 10) / 23.0) * unit((height - 4) / 8.0)
    texture = unit((std - 8.0) / 19.0) * unit((edge - 4.0) / 13.0) + unit(
        (occupancy - 0.06) / 0.28
    )
    noisehigh = unit(np.maximum(texture, unit((noise - 12) / 32.0) * 0.78))
    plain = (
        unit((25.0 - edge) / 22.0)
        * unit((27.0 - std) / 17.0)
        * unit((0.21 - occupancy) / 0.192)
    )
    separation = unit(0.7 * alone + 0.58 * plain + 0.17 * fragile)
    arrival = unit(first * unit(0.27 + 0.91 * firstraw)) * unit(
        0.58 + 0.65 * surprise + 0.64 * far
    )
    changed = unit(np.maximum.reduce([older * 0.95, fresh * 0.81, arrival]))
    anchor = unit(
        np.maximum.reduce([0.82 * fixed, rigid, literal, mean * 0.67 + recur * 0.47])
    )
    still = unit(np.maximum(1.0 - changed, 0.83 * anchor))
    stale = unit(1.0 - unit(0.86 * first + 0.58 * firstraw + 0.44 * arrival)) * unit(
        0.2 + count * 0.3
    )
    early = unit(1.0 - count * 0.42)
    birth = unit(early + 0.49 * unit(1.36 - count))
    moved = unit(
        np.maximum.reduce(
            [
                glide * 0.9 + trail * 0.7,
                0.81 * surprise + 0.71 * far,
                0.73 * drift + 0.57 * velocity,
            ]
        )
    )
    moving = unit(
        np.maximum(changed, unit(0.73 * now + 0.48 * past) * moved)
        * unit(1.0 - 0.84 * anchor)
    )
    credible = unit(0.59 * solid + 0.78 * size + 0.58 * glide) * unit(
        0.21 + 0.74 * sp + 0.45 * dy + 0.54 * changed + 0.41 * moved
    )
    physical = unit(np.maximum(attached, tether) * 1.36)
    land = unit(1.0 - 0.88 * core - 0.1 * possible)
    onroad = unit(np.maximum(1.52 * street, 1.3 * vehicle))
    ground = unit(0.12 + 1.11 * building + 0.49 * trees + 1.4 * water + 1.15 * street)
    pole = unit(
        physical
        * (0.28 + 0.57 * noisehigh + 0.4 * bright + 0.26 * connected + 0.32 * land)
    )
    fixedrisk = unit(
        np.maximum.reduce(
            [
                anchor,
                stale,
                unit(0.67 * early + 0.54 * still),
                0.45 * still + 0.25 * early,
            ]
        )
    )
    firm = unit(
        fixedrisk
        * unit(
            0.28 * connected
            + 0.46 * physical
            + 0.31 * pole
            + 0.35 * noisehigh
            + 0.81 * unit((9.0 - contrast) / 8.0)
        )
    )
    flat = unit((14.0 - contrast) / 11.0) * unit(0.65 + 0.45 * still)
    gleam = unit(
        bright
        * unit((30.0 - width) / 17.0)
        * unit((0.84 - sp) / 0.72)
        * unit(0.83 + 0.64 * physical + 0.44 * std / 24.0)
    )
    reliable = unit((sp - 0.5) / 0.37) * unit(0.6 + size * 0.81) * unit(1.19 - vehicle)
    silhouette = unit(
        (0.39 * separation + 0.41 * fragile + 0.61 * plain) * (0.42 + 0.74 * core)
    )
    benefit = unit(
        0.58 * silhouette
        + 0.37 * arrival
        + 0.37 * moving
        + 0.38 * credible
        + 0.48 * reliable
    )
    weak = unit(1.0 - 0.69 * reliable - 0.77 * credible - 0.67 * silhouette)
    uncertain = unit(
        np.maximum(
            fixedrisk
            * unit(0.85 * physical + 0.44 * noisehigh + 0.18 * bright + 0.45 * stale),
            flat,
        )
    )
    line = unit(
        physical
        * unit(0.64 + 0.46 * noisehigh + 0.37 * stale)
        * unit(1.0 - 0.76 * moving - 0.35 * credible)
    )
    hot = unit(
        np.maximum(0.83 * firm + 0.33 * pole, uncertain) * unit(1.0 - 0.84 * benefit)
    )
    track = unit(0.52 * moved + 0.61 * changed + 0.53 * glide + 0.51 * trail)
    vehicle_like = unit(
        np.maximum(onroad, street + 0.44 * land * ground) * unit(1.0 - 0.9 * core)
    )
    place = unit(
        0.53 * land
        + 0.71 * unit((0.55 - core) * 1.8) * unit(0.21 + ground + 0.49 * noisehigh)
    )
    clean = unit(0.24 + 0.87 * silhouette + 0.7 * credible + 0.64 * moving)
    return np.column_stack(
        [
            primary,
            aerial,
            general,
            clear,
            core,
            enough,
            possible,
            plain,
            solid,
            sp,
            dy,
            full,
            watch,
            weak,
            stale,
            firm,
            hot,
            line,
            uncertain,
            gleam,
            pole,
            birth,
            arrival,
            track,
            credible,
            benefit,
            weak,
            vehicle_like,
            place,
            clean,
            reliable,
            moving,
            physical,
            flat,
            noisehigh,
            silhouette,
        ]
    )


def broad_score(v, o):
    (
        primary,
        aerial,
        general,
        clear,
        core,
        enough,
        possible,
        plain,
        solid,
        sp,
        dy,
        full,
        watch,
        _,
        stale,
        firm,
        hot,
        line,
        uncertain,
        gleam,
        pole,
        birth,
        arrival,
        track,
        credible,
        benefit,
        weak,
        vehicle_like,
        place,
        clean,
        reliable,
        moving,
        physical,
        flat,
        noisehigh,
        silhouette,
    ) = v.T
    choice = (primary, aerial, clear, general)[o["base"]]
    prop = unit(
        np.maximum(np.maximum(dy, sp), watch * 0.98)
        * unit(0.16 + 1.1 * reliable + 0.98 * credible + 0.21 * arrival)
        * unit(1.04 - vehicle_like * o["road"])
    )
    layer = np.maximum(choice, prop * o["rescue"])
    guard = unit(
        place * o["land"] * unit(1.0 - credible * o["exempt"] - 0.55 * reliable)
    )
    avoid = unit(
        np.maximum(guard, vehicle_like * o["road"] * unit(1.18 - 0.55 * credible))
    )
    benefit2 = unit(1.0 - benefit * o["pardon"])
    trap = unit(
        np.maximum(
            o["fixed"] * np.maximum(hot, firm * benefit2),
            o["links"] * line * unit(1.05 - 0.35 * credible),
        )
    )
    weakness = unit(
        np.maximum(
            o["edge"] * uncertain * benefit2,
            o["glare"] * gleam * unit(1.0 - 0.77 * credible),
        )
    )
    cold = unit(
        birth
        * o["first"]
        * np.maximum(pole, 0.66 * physical)
        * unit(1.0 - 0.71 * credible)
    )
    risk = np.maximum(np.maximum(trap, weakness), np.maximum(avoid, cold))
    rank = layer * unit(1.0 - risk)
    factor = 1.0 + o["gain"] * core * clean * unit(
        0.22 + track + 0.71 * silhouette
    ) * unit(1.0 - risk * 3.4)
    return np.round(unit(factor * rank / (1.0 + (factor - 1.0) * rank)), 6)


def fuse(b, base, m, s, cut=0.001):
    orig = boxes(b, base)
    primary = [b for b in orig if b[0] >= 0.5]
    delta = []
    for p, r in zip(s, m):
        if p < cut:
            continue
        box = [float(p), *map(float, r[:4])]
        if any(
            (
                similar(box, d)
                or (abs(d[1] - r[0]) < 0.58 * d[3] and abs(d[2] - r[1]) < 0.61 * d[4])
                for d in primary
            )
        ):
            continue
        delta.append(box)
    return merge(orig, delta)


class Team:
    def __init__(self, nets, policy, flight, regional, settings, scene, models):
        self.history = History()
        self.field = Field()
        self.scan = Scan()
        self.ctx = Context()
        self.nets = nets
        self.policy = policy
        self.flight = flight
        self.regional = regional
        self.settings = settings
        self.scene = scene
        self.microNets = models

    def predict(self, X, g, q, b, env, z, baseline=None):
        if len(X):
            net = np.column_stack([learned(X, n) for n in self.nets])
            vec = pool(X, g, net, self.policy, self.flight)
            v = fields(X, g, q, vec, self.regional)
        if len(b):
            u = patches(env, z)
        if baseline is not None:
            baseline.update(
                {
                    k: boxes(X, blend(vec, p)) if len(X) else []
                    for k, p in self.regional.items()
                }
            )
        return {
            k: fuse(
                X,
                broad_score(v, p["detail"]) if len(X) else [],
                b,
                small_score(u, p["tiny"]) if len(b) else [],
            )
            for k, p in self.settings.items()
        }

    def advance(self, im, z, baseline=None):
        self.field.update(self.scene.forward(im) if refresh(self.field.step) else None)
        X = self.history.advance(z)
        g = self.field.query(X)
        h, w = im.shape[:2]
        b, p = self.scan.observe(im)
        b = b.astype("float32")
        d = self.ctx.advance(self.scan.mem[-1], h, w, X[:, :4])
        pos = np.column_stack(
            [b, np.zeros((len(b), 11)), b[:, 0] / w, b[:, 1] / h, b[:, 2] * 1280 / w]
        )
        env = self.field.query(pos)
        scores = np.column_stack([predict(self.microNets, p), describe(p)])
        return self.predict(X, g, d, b, env, scores, baseline)


__all__ = ["blend", "boxes", "learned", "pool", "unit"]
