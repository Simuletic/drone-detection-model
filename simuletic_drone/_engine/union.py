# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Group boxes in a single frame by geometric agreement. No image labels are accepted."""


def agrees(a, b):
    x, y, w, h = a[-4:]
    u, v, r, t = b[-4:]
    return (
        max(w, r) < 3.7 * max(1.0, min(w, r))
        and max(h, t) < 3.7 * max(1.0, min(h, t))
        and (abs(x - u) < 0.28 * (w + r) + 1)
        and (abs(y - v) < 0.28 * (h + t) + 1)
    )


def pool(parts, power=1, minimum=0.021, top=7, weights=None):
    if weights is None:
        weights = [1.0] * len(parts)
    if len(parts) == 1:
        return [list(b) for b in parts[0][:top] if b[0] >= minimum]
    items = [
        (b[0] * weights[j], j, b)
        for j, p in enumerate(parts)
        for b in p[:top]
        if b[0] >= minimum and min(b[-2:]) >= 1.5
    ]
    items.sort(key=lambda i: -i[0])
    groups = []
    for s, j, b in items:
        for leader, seen, boxes in groups:
            if agrees(b, leader):
                if j not in seen:
                    seen.add(j)
                    boxes.append((s, j, b))
                break
        else:
            groups.append((b, {j}, [(s, j, b)]))
    ans = []
    den = sum(weights)
    for leader, seen, boxes in groups:
        conf = (sum((b[0] ** power * weights[j] for s, j, b in boxes)) / den) ** (
            1 / power
        )
        if len(boxes) == 1:
            g = leader[1:5]
        else:
            n = sum((s * s for s, j, b in boxes))
            g = [
                sum((s * s * b[i] for s, j, b in boxes)) / max(n, 1e-10)
                for i in range(1, 5)
            ]
        ans.append([conf, *g])
    return sorted(ans, reverse=True)[:12]
