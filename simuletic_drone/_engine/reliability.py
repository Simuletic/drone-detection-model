# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
from .appearance import Local, clip


def reliability(b, v, params):
    """Discount persistent outlines and soft, cloud-like bright patches."""
    q, x, y, w, h = b
    (
        sky,
        mean,
        texture,
        dark,
        bright,
        edge,
        fine,
        mid,
        fixed,
        change,
        lags,
        res,
        low,
        width,
    ) = v
    span = bright + dark
    soft = clip((0.5 - fine / max(6, span)) / 0.19)
    smooth = clip((91 - edge) / 42)
    weak = clip((40 - fine) / 20)
    size = clip((max(w, h) - 6) / 6)
    light = clip((35 - dark) / 25)
    shaped = max(soft * 0.88, smooth * 0.63)
    hazy = clip(size * light * weak * shaped * 1.35)
    diffuse = clip((102 - edge) / 62) * clip((0.56 - fine / max(7, span)) / 0.24) * size
    fuzzy = clip(max(hazy, diffuse * 0.72) * sky)
    fixedscore = clip((fixed - 0.37) / 0.48) * clip(lags / 2) * (1.0 - 0.91 * sky)
    noise = clip((9.0 - change) / 6) * clip(lags / 2) * clip((width - 6) / 7)
    penalty = params.get("fog", 0) * fuzzy + params.get("fixed", 0) * fixedscore
    penalty += params.get("unchanged", 0) * noise
    fixture = clip((fixed - 0.52) / 0.36) * clip((15.0 - change) / 7.0) * clip(lags)
    penalty += params.get("fixture", 0.0) * fixture * clip((0.87 - q) / 0.21)
    if params.get("open", 0):
        isolated = clip((sky - 0.73) / 0.23) * clip((10 - texture) / 6.0)
        small = clip((params.get("width", 23.0) - width) / 7.0)
        sharp = clip((fine - 6) / 12) * clip((fine / max(span, 5.0) - 0.26) / 0.19)
        sharp = max(sharp, 0.68 * clip((dark - 39) / 52) * clip((edge - 50) / 43))
        sharpen = isolated * small * sharp * (1.0 - fuzzy) * clip(lags)
        q += params["open"] * sharpen * max(0.0, 0.76 - q)
    return round(float(q * (1.0 - clip(penalty))), 7)


class Quality:
    def __init__(self, options):
        self.opt = options
        self.obs = Local()

    def apply(self, image, candidates, still=False):
        self.obs.update(image, still)
        out = []
        for b in candidates:
            sc = b[0]
            if sc >= self.opt.get("minimum", 0.31):
                sc = reliability(b, self.obs.measure(b), self.opt)
            out.append([sc, *b[1:]])
        return sorted(out, reverse=True)
