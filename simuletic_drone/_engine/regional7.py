# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Assign recall to the air above each scene without promoting nearby road, sea or roof features."""

import numpy as np

from .fly6 import History, boxes, ingredients, learned, rate, unit
from .precision6 import combine, screen
from .skyview7 import Field, refresh


def pool(X, g, net, policy, specs):
    a = ingredients(X, net, policy)
    b = screen(X, a)
    profiles = {
        k: combine(a, b, rate(a, p["base"]), p)
        for k, p in specs.items()
        if k in ("range", "flight", "shelter")
    }
    sky, water, street, building, trees, animal, soft, rim, surround, near, fraction = (
        g.T
    )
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
    core = unit(np.maximum(sky, 0.79 * soft + 0.21 * surround) * 1.45)
    chance = unit(0.77 * np.maximum(rim, near) + 0.44 * soft + 0.43 * surround)
    signals = unit(0.73 * air + 0.53 * clean)
    boundary = unit(
        chance
        * np.maximum(0.75 * signals, unit(0.53 * large + 0.36 * motion + 0.26 * bridge))
    )
    context = unit(np.maximum(core, 0.42 * chance + 0.68 * boundary))
    active = unit(
        np.maximum.reduce(
            [
                0.69 * motion + 0.53 * bridge,
                0.91 * glide + 0.81 * trail,
                0.81 * surprise + 0.43 * far,
            ]
        )
    )
    texture = unit((contrast - 8) / 18.0) * unit((dark - 3) / 16.0)
    strong = unit((sparse - 0.4) / 0.36)
    size = unit((width - 12) / 17.0) * unit((height - 5) / 10.0)
    tangible = unit(0.52 * strong + 0.57 * size + 0.47 * active) * unit(
        0.42 * history + 0.68 * active + 0.68 * strong
    )
    body = unit(
        (0.14 + 0.92 * strong) * (0.46 + 0.62 * size + 0.52 * active + 0.42 * trusthi)
    )
    independent = unit(
        context * unit(0.34 + 0.68 * signals + 0.48 * active + 0.47 * strong)
    )
    terrain = unit(
        (0.13 + 1.79 * street + 1.98 * water + 0.57 * building) * unit(1.02 - core)
    )
    traffic = unit(np.maximum(traffic, 0.93 * unit(1.2 * street)) * unit(1.02 - core))
    aquatic = unit(water * 2.6) * unit(1.0 - 0.98 * core)
    edgecase = unit((near - core) * 1.47) * unit(
        0.72 * signals + 0.62 * active + 0.7 * strong
    )
    shape = unit(0.39 * tangible + 0.48 * body + 0.32 * size * texture + 0.27 * history)
    birth = unit(1.45 - count) * unit(
        1.03 - 0.85 * strong * size - 0.95 * core * signals
    )
    still = unit(
        np.maximum.reduce(
            [grounded, stable, 0.96 * literal, 0.67 * recur * mean + 0.46 * connected]
        )
    )
    fixedrisk = unit(
        still
        * unit(
            1.0
            - 0.95 * active
            - 0.94 * body * unit(0.57 * size + 0.59 * shape + 0.37 * core)
        )
    )
    risk = unit((0.86 * building + 0.41 * trees) * unit(1.0 - 0.95 * core))
    suspect = unit(0.58 * (1.0 - signals) + 0.64 * (1.0 - texture)) * (
        1.0 - unit(0.86 * active + 0.88 * body + 0.38 * motion)
    )
    uncertain = unit(
        fixedrisk + 0.9 * birth + 0.46 * unit((10.0 - contrast) / 9.0) + 0.36 * suspect
    )
    support = unit(0.78 * active + 0.48 * history + 0.48 * bridge)
    preserve = unit(0.23 + 0.81 * body + 0.65 * support + 0.28 * clean)
    older = np.maximum(day, sparse)
    restore = np.maximum(
        older * preserve, raw * unit(0.28 + 0.74 * support + 0.56 * shape)
    )
    boost = unit(0.85 * context + 0.34 * edgecase) * unit(
        0.24 + 0.54 * texture + 0.38 * support + 0.57 * signals
    )
    unbound = np.maximum.reduce(
        [alt * unit(0.41 + 0.67 * clean + 0.62 * support), profiles["range"], restore]
    )
    realistic = unit(0.15 + 0.8 * strong + 0.7 * size) * unit(
        0.23 + 0.86 * active + 0.61 * shape + 0.63 * history
    )
    cover = unit(np.maximum(context, 0.41 * chance + 0.87 * edgecase))
    avoid = unit(traffic + 0.59 * terrain + 0.38 * building) * unit(
        1.0 - 0.51 * realistic - 0.32 * body * active
    )
    return np.column_stack(
        [
            core,
            context,
            cover,
            chance,
            independent,
            traffic,
            aquatic,
            risk,
            uncertain,
            avoid,
            restore,
            boost,
            unbound,
            preserve,
            realistic,
            profiles["range"],
            profiles["flight"],
            profiles["shelter"],
            fixedrisk,
            birth,
            air,
            signals,
            normal,
            strong,
            texture,
            support,
            older,
        ]
    )


def blend(X, q):
    (
        core,
        context,
        cover,
        chance,
        independent,
        traffic,
        aquatic,
        risk,
        uncertain,
        avoid,
        restore,
        boost,
        unbound,
        preserve,
        realistic,
        bold,
        middle,
        low,
        fixedrisk,
        birth,
        air,
        signals,
        normal,
        strong,
        texture,
        support,
        older,
    ) = X.T
    sky = (core, context, cover, chance, independent)[q["map"]]
    bonus = 1.0 + q["gain"] * boost * unit(
        0.16 + 0.51 * texture + 0.41 * signals + 0.53 * support + 0.29 * normal
    )
    skyraw = np.maximum.reduce(
        [
            bold,
            unbound * unit(0.3 + q["loose"] + 0.46 * support + 0.4 * strong),
            older * unit(0.45 + 0.58 * preserve + 0.22 * signals),
        ]
    )
    expanded = bonus * skyraw / (1.0 + (bonus - 1.0) * skyraw)
    clear = (
        expanded
        * unit(sky * (q["extent"] + 0.18 * signals))
        * unit(1.0 - q["rigid"] * fixedrisk - q["cold"] * birth)
    )
    ground = (low, middle, bold)[q["fallback"]]
    recovery = np.maximum(ground, restore * unit(0.67 + 0.49 * realistic) * q["keep"])
    dry = np.maximum.reduce(
        [
            avoid * q["road"],
            aquatic * q["water"],
            risk * q["clutter"] * (1.0 - realistic * 0.89),
        ]
    )
    guard = unit(
        np.maximum(
            dry, np.maximum(uncertain * q["static"], 0.61 * q["rigid"] * fixedrisk)
        )
    )
    backup = recovery * unit(q["ground"] + q["body"] * realistic) * (1.0 - guard)
    reject = unit(
        1.0
        - q["water"] * aquatic * (1.0 - 0.8 * core)
        - q["block"] * traffic * (1.0 - 0.86 * core)
    )
    return np.round(unit(np.maximum(clear, backup) * reject), 6)


class SkyRank:
    def __init__(self, nets, policy, flight, settings, scene):
        self.links = History()
        self.field = Field()
        self.scene = scene
        self.nets = nets
        self.policy = policy
        self.flight = flight
        self.settings = settings

    def predict(self, X, g):
        if not len(X):
            return {k: [] for k in self.settings}
        net = np.column_stack([learned(X, m) for m in self.nets])
        v = pool(X, g, net, self.policy, self.flight)
        return {k: boxes(X, blend(v, p)) for k, p in self.settings.items()}

    def advance(self, im, z):
        self.field.update(self.scene.forward(im) if refresh(self.field.step) else None)
        x = self.links.advance(z)
        return self.predict(x, self.field.query(x))


__all__ = ["Field", "History", "boxes", "learned", "refresh", "unit"]
