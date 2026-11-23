from brickagent import Assembly, ID, UP, at, move, spin, check, measure, view


def chest():
    scene = Assembly("Monster Treasure Chest")
    base = scene.add("3001", color="red")

    tongue = scene.attach(
        "3004",
        to=base.stud[2],
        by=("hole", 0),
        orient=spin(UP, 270),
        color="red",
    )

    tongue = scene.attach(
        "3004",
        to=tongue.stud[1],
        by=("hole", 0),
        orient=spin(UP, 270),
        color="red",
    )

    hinge = scene.attach(
        "92582",
        to=base.stud[1],
        by=("hole", 0),
        color="black",
    )
    lid = scene.attach(
        "30387",
        to=hinge.hinge[0],
        by=("hinge", 1),
        flip=True,
        yaw=110,
        color="yellow",
    )
    scene.attach(
        "15332",
        to=lid.stud[2],
        by=("hole", 0),
        yaw=180,
        color="white",
    )

    for stud, jewel in (
        (base.stud[0], "trans orange"),
        (base.stud[4], "red"),
    ):
        scene.attach("6141", to=stud, by=("tube", 0), color=jewel)
    return scene


def sword():
    unit = Assembly("Small Sword")
    guard = unit.add("4081b", color="blue")
    unit.attach("3957b", to=guard.clip[0], by=("bar", 0), color="light bluish gray")
    return unit


def build():
    scene = chest()
    weapon = sword()
    ground = measure(scene)[1][1]
    weapon_bottom = measure(weapon)[1][1]
    scene.add(
        weapon,
        pose=move(180, ground - weapon_bottom, -150),
        color=None,
    )
    return scene


if __name__ == "__main__":
    model = build()
    model.write("model.mpd", check=True)
    view(model, "preview.png")
