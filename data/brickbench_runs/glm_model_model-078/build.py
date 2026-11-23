from brickagent import Assembly


GRAY = "light bluish gray"
WHITE = "white"


def build():
    model = Assembly("Fat Gray Rabbit")

    body = model.add("3960", color=WHITE)
    for color in (WHITE, WHITE, WHITE, GRAY):
        body = model.attach("3960", to=body.stud[0], by=("tube", 0), color=color)

    shoulders = model.attach("3031", to=body.stud[0], by=("tube", 4), color=GRAY)
    model.attach("66965p01", to=shoulders.stud[5], by=("tube", 0), color=GRAY)
    model.attach("6141", to=shoulders.stud[13], by=("tube", 0), color=WHITE)

    return model


if __name__ == "__main__":
    rabbit = build()
    rabbit.write("model.mpd")
