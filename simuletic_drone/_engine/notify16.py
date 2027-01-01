# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Optional operator notifications, separate from raw model answers.
All returned indices refer to real current-frame detections. No fabricated boxes.
"""

from math import hypot


class Notices:
    """Pass the output boxes for one profile in order at approximately 5 samples per second.
    linked = another compatible box within two samples.
    moving = linked plus a change in position during recent history.
    Use separate instances per site and per model.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.history = []
        self.width = None
        self.frame = 0

    def apply(self, boxes, width):
        if self.width != width:
            self.reset()
            self.width = width
        now = self.frame
        self.frame += 1
        assigned = {}
        for gap, frame in enumerate(self.history, 1):
            pairs = []
            for i, (_, x, y, w, h) in enumerate(boxes):
                if i in assigned:
                    continue
                for j, (prev, track) in enumerate(frame):
                    _, u, v, r, t = prev
                    a, b = (max(w, h), max(r, t))
                    if min(a, b) <= 0 or max(a, b) > 3.2 * min(a, b):
                        continue
                    span = gap * min(
                        0.1 * width, max(11.0 * width / 1280.0, 2.4 * max(a, b))
                    )
                    diff = hypot(u - x, v - y)
                    if diff <= span:
                        pairs.append((diff / span, i, j))
            used = set()
            for _, i, j in sorted(pairs):
                if j not in used and i not in assigned:
                    assigned[i] = frame[j][1]
                    used.add(j)
        current, moving = ([], [])
        for i, box in enumerate(boxes):
            _, x, y, w, h = box
            past = [(t, b) for t, b in assigned.get(i, ()) if now - t <= 10]
            if any(
                (
                    hypot(x - b[1], y - b[2])
                    >= max(3.0 * width / 1280.0, 0.25 * max(w, h, b[3], b[4]))
                    for t, b in past
                )
            ):
                moving.append(i)
            current.append((tuple(box), past + [(now, tuple(box))]))
        self.history = [current] + self.history[:1]
        return dict(linked=sorted(assigned), moving=moving)
