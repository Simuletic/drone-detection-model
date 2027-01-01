# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""A causal two-path detector. Estimate fixture evidence separately from scene category."""

import numpy as np

from .wings8 import (
    Team,
    blend,
    boxes,
    broad_score,
    fields,
    fuse,
    learned,
    patches,
    pool,
    small_score,
    unit,
)


def summarize(X, g, q, v):
    (
        x,
        y,
        w,
        h,
        watch,
        full,
        sp,
        day,
        fixed,
        connected,
        recur,
        rigid,
        literal,
        mean,
        vehicle,
        u,
        vpos,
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
    core = unit(1.52 * np.maximum(sky, 0.77 * soft + 0.23 * surround))
    airy = unit(core + 0.2 * near + 0.2 * rim)
    streetlike = unit(
        np.maximum(vehicle * 1.41, street * 1.42) * unit(1.05 - 0.89 * core)
    )
    maritime = unit(water * 1.68) * unit(1.04 - 0.9 * core)
    edgeview = unit(0.34 * near + 0.5 * rim + 0.28 * sky + 0.4 * surround)
    thin = unit((19.0 - width) / 14.0) * unit((14.0 - height) / 10.0)
    clear = (
        unit((17.0 - edge) / 14.0)
        * unit((0.14 - occupancy) / 0.122)
        * unit((18.0 - noise) / 13.0)
    )
    ink = (
        unit((dark - 5.0) / 18.0)
        * unit((contrast - 8) / 18.0)
        * unit(1.5 * dark / (contrast + 1.0) - 0.18)
    )
    photo = unit((sp - 0.24) / 0.42)
    body = unit((width - 9) / 20.0) * unit((height - 4) / 8.0)
    align = unit(
        np.maximum.reduce(
            [
                literal,
                rigid,
                fixed,
                0.63 * recur + 0.42 * mean,
                0.46 * stuck + 0.37 * recur,
            ]
        )
    )
    ground = unit(
        (1.0 - airy) * unit(0.33 + building + 0.48 * trees + 0.72 * street + water)
    )
    terrain = unit(
        (1.0 - 0.91 * core) * unit(0.23 + 0.91 * building + 0.57 * trees + 0.68 * water)
    )
    locked = unit(0.4 * align + stuck * 0.58 + 0.45 * recur + 0.43 * fixedscore)
    stable = unit(
        1.18
        - 0.88 * np.maximum.reduce([first, older, fresh])
        - 0.54 * np.maximum(firstraw, freshraw)
    )
    hard = unit(np.maximum(align * unit(1.19 - 1.11 * first), stable))
    changed = unit(np.maximum.reduce([first * unit(0.4 + firstraw), older, fresh]))
    appear = unit(np.maximum(far, surprise) * 0.76 + changed * 0.75)
    track = unit(0.74 * glide + 0.73 * trail + 0.46 * drift + 0.36 * velocity)
    arrival = unit(first * unit(0.51 + 0.84 * firstraw)) * unit(0.75 + far)
    flow = unit(
        np.maximum(
            appear * unit(0.49 + 0.66 * track + 0.6 * np.maximum(now, past)), arrival
        )
        * unit(1.14 - 0.78 * align)
    )
    separated = unit(0.5 * clear + 0.67 * alone + 0.33 * ink)
    silhouette = unit((0.75 * clear + 0.4 * separated) * (0.29 + 0.89 * ink))
    solid = (
        unit(0.85 * photo + 0.84 * body)
        * unit(0.49 + 0.76 * photo + 0.28 * body)
        * unit(1.15 - 0.63 * vehicle)
    )
    believable = unit(0.65 * solid + 0.69 * flow + 0.58 * track + 0.68 * silhouette)
    anchor = unit((1.0 - flow) * unit(0.75 * align + 0.46 * locked + 0.74 * stable))
    junction = unit(np.maximum(tether, attached) * 1.47 + 0.28 * connected)
    branch = (
        unit((edge - 4.0) / 13.0)
        * unit(0.26 + occupancy * 5.0)
        * unit((noise - 5) / 16.0)
    )
    hazard = unit(
        np.maximum(
            junction * unit(1.08 - 0.74 * silhouette),
            unit(connected * 0.72 + 0.58 * branch + 0.16 * locked),
        )
    )
    unchanging = unit(
        anchor
        * unit(
            0.22
            + 0.89 * hazard
            + 0.29 * branch
            + 0.35 * ground
            + 0.38 * bright
            + 0.17 * terrain
        )
    )
    cold = (
        unit(1.3 - count)
        * unit(np.maximum(hazard, 0.44 * branch) + 0.29 * ground + 0.22 * bright)
        * unit(1.1 - 0.8 * solid)
    )
    glued = unit(
        hazard * unit(0.29 + 0.76 * hard + 0.36 * locked + 0.27 * branch)
    ) * unit(1.0 - 0.82 * track - 0.68 * arrival - 0.56 * flow)
    age = unit(count * 0.45)
    repeat = unit(
        np.maximum(locked * 0.72, stable)
        * age
        * unit(0.82 * align + 0.7 * hazard + 0.44 * ground + 0.2 * stable)
    ) * unit(1.03 - 0.83 * arrival)
    risk = unit(
        np.maximum.reduce([unchanging, repeat, 0.89 * glued])
        * unit(1.1 - 0.73 * solid - 0.35 * ink * clear)
    )
    glint = unit(
        bright
        * unit(0.46 + 0.99 * thin)
        * unit(1.11 - 0.85 * solid - 0.22 * track)
        * unit(0.42 + 0.64 * thin + 0.53 * hazard)
    )
    foliage = unit(
        np.maximum(trees, branch * 0.95)
        * unit(0.41 + hazard * 0.86 + 0.46 * thin)
        * unit(1.18 - 0.88 * core)
    )
    uncertain = unit(
        np.maximum(
            unit((13.0 - contrast) / 10.0),
            unit(0.54 * thin + 0.41 * glint + 0.34 * hazard) * unit(1.0 - 0.88 * ink),
        )
    ) * unit(1.0 - 0.74 * solid - 0.7 * track)
    weak = unit(
        np.maximum(uncertain * 0.92, foliage * 0.82)
        * unit(1.0 - 0.87 * solid - 0.61 * flow)
    )
    car = unit(np.maximum(streetlike, vehicle * 0.9)) * unit(1.09 - 0.32 * solid)
    wave = unit(maritime * unit(1.0 - 0.68 * solid))
    offered = np.maximum.reduce([day, sp, watch * 0.97])
    comeback = unit(
        offered
        * unit(
            0.09
            + solid * 0.82
            + flow * 0.71
            + photo * 0.4
            + silhouette * 0.28
            + track * 0.3
        )
    )
    second = unit(np.maximum.reduce([v[:, 0], v[:, 1], v[:, 2], v[:, 3]]))
    lift = unit(
        0.71 * silhouette + 0.55 * flow + 0.23 * solid + 0.49 * track + 0.36 * ink
    )
    weakair = unit(
        airy
        * lift
        * unit(0.44 + 0.82 * ink + 0.25 * silhouette)
        * unit(1.0 - 0.86 * uncertain - 0.74 * hazard)
    )
    clue = unit(ground * unit(1.12 - 0.56 * flow - 0.72 * solid - 0.52 * track))
    return np.column_stack(
        [
            v[:, :4],
            second,
            comeback,
            weakair,
            car,
            wave,
            cold,
            risk,
            weak,
            glint,
            clue,
            glued,
            repeat,
            solid,
            flow,
            track,
            hazard,
            anchor,
            bright,
            ink,
        ]
    )


def wide(z, p):
    (
        horizon,
        aerial,
        general,
        clear,
        second,
        comeback,
        lift,
        car,
        wave,
        cold,
        risk,
        weak,
        glint,
        clue,
        glued,
        repeat,
        solid,
        flow,
        track,
        hazard,
        anchor,
        bright,
        ink,
    ) = z.T
    base = [horizon, general, aerial, clear, second][p["base"]]
    support = unit(1.0 - car * p["car"] - 0.8 * wave)
    raw = np.maximum(base, comeback * p["save"] * support)
    hard = unit(np.maximum(car * p["car"], wave * p["wave"]))
    surface = unit(np.maximum(clue * p["floor"], weak * p["unclear"]))
    noflight = unit(np.maximum(glint * p["flare"], cold * p["start"]))
    landmark = unit(
        np.maximum.reduce([risk * p["fixed"], repeat * p["again"], glued * p["line"]])
    )
    preserve = unit(1.0 - p["forgive"] * solid - 0.45 * flow - 0.16 * track)
    veto = np.maximum.reduce(
        [hard, surface, landmark * preserve, noflight * unit(0.99 - 0.63 * solid)]
    )
    factor = 1.0 + p["boost"] * lift * unit(1.0 - veto * 2.7)
    r = unit(raw * (1.0 - veto))
    return np.round(unit(factor * r / (1.0 + r * (factor - 1.0))), 6)


def micromap(g, z, u):
    a, b, c = u[:, :3].T
    (
        med,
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
    ink = unit(polarity)
    solid = unit((density - 0.11) / 0.34) * unit((0.48 - cover) / 0.33)
    bright = unit((med - 47) / 81.0)
    skyline = unit(np.maximum(g[:, 0], 0.77 * g[:, 6] + 0.23 * g[:, 8]) * 1.63) * unit(
        1.07 - 1.4 * g[:, 1] - 1.2 * g[:, 2] - 0.9 * g[:, 3]
    )
    change = (
        unit((top - 4.0) / 14.0)
        * unit((scale - 0.24) / 0.57)
        * unit((mean - 0.28) / 3.0)
    )
    distinct = unit(
        0.89 * unit((clearance - 1.33) / 2.75) + 0.68 * unit((14.0 - noise) / 12.0)
    ) * unit(1.09 - 4.9 * far - 1.36 * border)
    bare = (
        unit(1.09 - 4.8 * far - 2.7 * border)
        * unit((15.0 - wire) / 11.0)
        * unit((13.0 - noise) / 10.0)
    )
    isolation = unit(0.54 * distinct + 0.86 * bare)
    neat = unit((contrast - 7) / 12.0) * unit((med - 52) / 65.0)
    motion = unit(
        (change * 0.78 + 0.32 * unit((top - 12.0) / 19.0)) * unit(1.17 - 2.35 * crowd)
    )
    angle = unit(0.67 * bare + 0.42 * distinct) * unit(1.28 - 2.0 * border)
    return np.column_stack(
        [a, b, c, skyline, ink, solid, bright, neat, isolation, motion, angle]
    )


def little(z, p):
    a, b, c, skyline, ink, solid, bright, neat, isolation, motion, angle = z.T
    base = [
        0.5 * (b + c),
        np.minimum(c * 1.1, b * 1.25),
        c,
        0.38 * b + 0.4 * c + 0.22 * a,
        b,
    ][p["kind"]]
    region = unit(0.085 + p["zone"] * skyline) * unit(0.38 + 0.81 * bright)
    caution = (
        unit(ink + p["white"])
        * unit(0.15 + p["quiet"] * isolation)
        * unit(solid + p["mass"])
    )
    movement = unit(
        np.maximum(motion * p["gain"], p["still"] * angle * ink) + p["margin"]
    )
    rank = unit(base * region * caution * movement * unit(neat + p["visibility"]))
    return np.round(
        unit(
            rank
            * (1.0 - p["cut"])
            / np.maximum(1e-06, p["cut"] + rank * (1.0 - 2 * p["cut"]))
        ),
        6,
    )


class Panel(Team):
    def predict(self, X, g, q, b, env, z, baseline=None):
        if len(X):
            net = np.column_stack([learned(X, n) for n in self.nets])
            vec = pool(X, g, net, self.policy, self.flight)
            metrics = fields(X, g, q, vec, self.regional)
            a = summarize(X, g, q, metrics)
        if len(b):
            cues = patches(env, z)
            u = micromap(env, z, cues)
        if baseline is not None:
            baseline.update(
                {
                    k: boxes(X, blend(vec, p)) if len(X) else []
                    for k, p in self.regional.items()
                }
            )
            baseline.update(
                {
                    k: fuse(
                        X,
                        broad_score(metrics, p["detail"]) if len(X) else [],
                        b,
                        small_score(cues, p["tiny"]) if len(b) else [],
                    )
                    for k, p in self.priors.items()
                }
            )
        return {
            k: fuse(
                X,
                wide(a, p["detail"]) if len(X) else [],
                b,
                little(u, p["tiny"]) if len(b) else [],
            )
            for k, p in self.settings.items()
        }
