from brickagent import Assembly, check, move


def build():
    model = Assembly("crocodile_pirate")

    crocodile = model.add("60671", pose=move(0, -87, 0), color="green")
    model.attach(
        "87846",
        to=crocodile.socket[0],
        by=("axle", 0),
        yaw=90,
        color="dark green",
    )

    coat = model.add("37777c01", pose=move(0, 10, -87), color="reddish brown")
    head = model.attach("3626bpc25", to=coat.pin[0], by=("socket", 0), color="green")
    model.attach("90538", to=head.open[0], by=("tube", 0), color="black")

    model.attach(
        "4095",
        to=coat.clip[0],
        by=("bar", 0),
        flip=True,
        color="reddish brown",
    )
    stock = model.attach(
        "4095",
        to=coat.clip[1],
        by=("bar", 0),
        flip=True,
        color="reddish brown",
    )
    model.attach("98100", to=stock.post[1], by=("open", 0), color="dark bluish gray")

    return model


if __name__ == "__main__":
    model = build()
    check(model)
    model.write("model.mpd", check=True)
