"""Which nerve and which root feel every point of the skin (increment 183).

Drawn by hand after the usual textbook maps, for the figure of the page. Maps of different atlases do not agree about the
borders, and neighbours overlap: the page says "looks like", never "is". Not checked by a physician.
"""
from __future__ import annotations

import numpy as np

# number -> (key of the nerve in nerve_atlas or None, name); 0 is "no area drawn"
NERVE_AREAS = [["", ""], ["axillary", "Подмышечный"], ["radial", "Лучевой"], ["musculocutaneous", "Мышечно-кожный"], ["medial_forearm", "Внутренний кожный нерв предплечья"], ["", "Внутренний кожный нерв плеча"],
               ["median", "Срединный"], ["ulnar", "Локтевой"], ["femoral", "Бедренный"], ["lateral_cutaneous", "Наружный кожный нерв бедра"], ["obturator", "Запирательный"], ["", "Задний кожный нерв бедра"],
               ["saphenous", "Подкожный нерв голени"], ["fibular", "Малоберцовый"], ["sural", "Икроножный"], ["tibial", "Большеберцовый"], ["trigeminal", "Тройничный, первая ветвь (лоб)"],
               ["trigeminal", "Тройничный, вторая ветвь (щека)"], ["trigeminal", "Тройничный, третья ветвь (подбородок)"], ["pudendal", "Половой"]]
ROOT_AREAS = ["", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5", "S1", "S2", "S3–S5"]
N = {n[1]: i for i, n in enumerate(NERVE_AREAS)}
R = {r: i for i, r in enumerate(ROOT_AREAS)}
# where the test of the examination touches: x, y, z of the left side
POINTS = {"s_shoulder": [.235, 1.31, .0], "s_outer_arm": [.345, 1.0, .02], "s_web": [.385, .835, .035], "s_index": [.398, .728, .065], "s_middle": [.374, .714, .065], "s_little": [.327, .742, .063], "s_inner_arm": [.262, .985, .022],
          "s_thigh": [.09, .72, .07], "s_outer_thigh": [.165, .74, .0], "s_inner_shin": [.058, .30, .0], "s_foot_top": [.110, .062, .055], "s_foot_edge": [.147, .032, .03], "s_sole": [.112, .008, .05], "s_face": [.05, 1.60, .07]}


def areas(v: np.ndarray, n: np.ndarray) -> dict[str, np.ndarray]:
    from build_nerve_page import FINGERS, _arm, _cone, _head, _leg, _trunk

    q = v.copy()
    q[:, 0] = np.abs(q[:, 0])
    x, y, z = q.T
    back = n[:, 2] < 0
    part = np.argmin([_trunk(q), _head(q), _arm(q), _leg(q)], axis=0)
    nerve, root = np.zeros(len(v), int), np.zeros(len(v), int)

    def put(where, a=None, r=None):
        if a:
            nerve[where] = N[a]
        if r:
            root[where] = R[r]

    # ---- trunk: bands T2..L1, the back a little higher than the front
    t = part == 0
    lift = np.where(back, .02, .0)
    for r, (lo, hi) in {"C4": (1.385, 2), "T2": (1.345, 1.385), "T3": (1.305, 1.345), "T4": (1.265, 1.305), "T5": (1.235, 1.265), "T6": (1.205, 1.235), "T7": (1.175, 1.205), "T8": (1.145, 1.175), "T9": (1.115, 1.145),
                        "T10": (1.075, 1.115), "T11": (1.04, 1.075), "T12": (1.0, 1.04), "L1": (.93, 1.0)}.items():
        put(t & (y - lift > lo) & (y - lift <= hi), r=r)
    put(t & (y > 1.44), r="C3")
    low = t & (y <= .93 + lift)
    put(low & ~back, r="L1")
    put(low & back, r="S2")
    put(low & back & (x > .09), r="L2")
    saddle = (part != 1) & (part != 2) & (x < .05) & (y < .90) & (y > .78) & (np.abs(z) < .085) & (n[:, 1] < .3) | (t & back & (x < .04) & (y < .93))
    # ---- head
    h = part == 1
    face = h & (z > .012) & (y > 1.525)
    put(h, r="C2")
    put(h & (y < 1.535), r="C3")
    root[face] = 0
    put(face & (y > 1.652 - .25 * np.abs(x) * (x > .03)), "Тройничный, первая ветвь (лоб)")
    put(face & (y > 1.598) & (x < .016) & (z > .092), "Тройничный, первая ветвь (лоб)")
    cheek = face & (nerve == 0) & (y > 1.572 + .35 * np.maximum(0, x - .03))
    put(cheek, "Тройничный, вторая ветвь (щека)")
    put(face & (nerve == 0), "Тройничный, третья ветвь (подбородок)")
    # ---- arm: the side is taken from the axis of the limb
    a = part == 2
    ax = np.interp(y, [.885, 1.115, 1.375], [.335, .262, .175])
    az = np.interp(y, [.885, 1.115, 1.375], [.035, -.005, -.01])
    out, fwd = (x - ax) / .035, (z - az) / .035                       # outwards, forwards
    up, fore, hand = a & (y > 1.115), a & (y > .885) & (y <= 1.115), a & (y <= .885)
    put(up & (y > 1.255) & (out > -.25), "Подмышечный", "C5")
    put(up & (y <= 1.255) & ((out > .1) | (fwd < -.45)), "Лучевой", "C5")
    put(up & (nerve == 0), "Внутренний кожный нерв плеча", "T2")
    put(up & (y < 1.2) & (out <= .1), r="T1")
    put(a & (y > 1.40), r="C4")
    put(fore & (out > 0), "Мышечно-кожный", "C6")
    put(fore & (out <= 0), "Внутренний кожный нерв предплечья", "T1")
    put(fore & (fwd < -.55) & (np.abs(out) < .55), "Лучевой", "C7")
    put(fore & (out <= 0) & (y < .95), r="C8")
    # hand: the nearest finger, the ring finger is shared
    rays = [_cone(q, (.345 + dx * .55, .875, .043), (.362 + dx * 1.35, fy, .055), .004, r) for dx, fy, r in FINGERS] + [_cone(q, (.362, .872, .046), (.424, .78, .070), .004, .009)]
    f = np.argmin(rays, axis=0)
    ring_out = np.empty(len(v), bool)
    dx, fy, _ = FINGERS[2]
    ring_out[:] = x > np.interp(y, [fy, .795, .875], [.362 + dx * 1.35, .355 + dx, .345 + dx * .55])
    ulnar = (f == 3) | ((f == 2) & ~ring_out)
    put(hand & ulnar, "Локтевой")
    put(hand & ~ulnar & ~back, "Срединный")
    put(hand & ~ulnar & back, "Лучевой")
    put(hand & ~ulnar & back & (y < .765) & (f != 4), "Срединный")     # the last joints on the back side
    put(hand & (f == 4), r="C6")
    put(hand & (f == 0), r="C6")
    put(hand & (f == 1), r="C7")
    put(hand & (f == 0) & back & (y < .79), r="C7")
    put(hand & (f >= 2) & (f < 4), r="C8")
    # ---- leg
    g = part == 3
    gx = np.interp(y, [.10, .50, .87], [.102, .098, .088])
    gz = np.interp(y, [.10, .50, .87], [-.022, .0, -.005])
    ang = np.degrees(np.arctan2(z - gz, x - gx))                      # 0 outwards, 90 forwards, 180 inwards, -90 backwards
    thigh, shin, foot = g & (y > .50), g & (y > .105) & (y <= .50), g & (y <= .105)
    put(thigh, "Задний кожный нерв бедра", "S2")
    put(thigh & (ang > 50) | thigh & (ang < -165), "Бедренный")
    put(thigh & (ang > -40) & (ang <= 50) & (y > .54), "Наружный кожный нерв бедра")
    put(thigh & (ang > -40) & (ang <= 50) & (y <= .54), "Бедренный")
    put(thigh & ((ang > 140) | (ang < -140)) & (y > .60) & (y < .80), "Запирательный")
    front = thigh & ((ang > -30) | (ang < -165))
    put(front, r="L2")
    put(front & (y < .74 + .0009 * (ang - 60)), r="L3")
    put(thigh & (y < .56) & (ang > -30) & (ang < 60), r="L4")
    put(shin & ((ang > 95) | (ang < -130)), "Подкожный нерв голени", "L4")
    put(shin & (ang > -45) & (ang <= 95), "Малоберцовый", "L5")
    put(shin & (ang <= -45) & (ang >= -130), "Икроножный", "S1")
    put(shin & (ang < -90) & (ang >= -130), r="S2")
    sole = foot & (n[:, 1] < np.where(x > .134, -.7, -.35)) & (y < .035)      # the outer edge of a real foot is round
    put(foot, "Малоберцовый", "L5")
    put(foot & (x < .082 + .06 * np.maximum(0, z)) & (z < .04) & (y > .03), "Подкожный нерв голени", "L4")
    put(foot & (x > .134 - .12 * np.maximum(0, .05 - z) * (z < .05)) & (z < .10), "Икроножный", "S1")
    put(foot & (z < -.055), "Большеберцовый", "S1")
    put(sole, "Большеберцовый", "S1")
    put(sole & (x < .109) & (z > -.02), r="L5")
    put(sole & (x < .098) & (z <= .045) & (z > -.02), r="L4")
    put(saddle, "Половой", "S3–S5")
    return {"nerve": nerve, "root": root}
