"""Bust of an elderly scientist, built from LDraw parts through BrickAgent.

Features: wild white hair spreading out on both sides, thick black eyebrows, a bushy
moustache, a dark jacket over the shoulders, and a small stepped pedestal:

    plate 4x4 + round plate + 1x2 brick   -- the small base
    minifig torso (black) + body armour   -- the dark jacket over the shoulders
    minifig head 3626bpc21                 -- thick eyebrows + bushy moustache + open grin
    tousled white hair (25412)            -- wild hair on both sides
"""

from brickagent import Assembly, check, view, write

DARK = "black"
GRAY = "dark bluish gray"
SKIN = "yellow"
HAIR = "white"
TONGUE = "red"


def build() -> Assembly:
    model = Assembly("Elderly Scientist")

    # small pedestal ---------------------------------------------------------
    foot = model.add("3031", color=GRAY)                        # plate 4x4
    cap = model.attach("18674", to=foot.stud[5], by=("hole", 0), color=GRAY)
    stem = model.attach("3004", to=cap.open[0], by=("post", 0), color=GRAY)

    # dark jacket over the shoulders ----------------------------------------
    torso = model.attach("973", to=stem.stud[0], by=("hole", 0), color=DARK)
    collar = model.attach("85961", to=torso.fixed[2], by=("fixed", 0), color=DARK)

    # head and wild white hair ----------------------------------------------
    head = model.attach("3626bpc21", to=torso.pin[0], by=("socket", 0), slide=4, color=SKIN)
    model.attach("25412", to=head.open[0], color=HAIR)

    # tongue poking straight out of the mouth -------------------------------
    jaw = model.attach("4070", to=collar.open[0], by=("hole", 1), color=DARK)
    model.attach("3024", to=jaw.open[0], by=("hole", 0), color=TONGUE)

    return model


if __name__ == "__main__":
    m = build()
    check(m)
    view(m, "preview.png")
    view(m, "front.png", az=0, el=8)
    view(m, "side.png", az=90, el=12)
    write(m, "model.mpd", check=True)
