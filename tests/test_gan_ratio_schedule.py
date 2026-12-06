from tiny_voca.train import gan_ratio_at


def test_constant_without_schedule():
    assert gan_ratio_at({"gan_ratio": 0.7}, 123456) == 0.7


def test_piecewise_linear_and_flat_outside():
    r = {"gan_ratio": 0.7, "gan_ratio_schedule": [[115000, 0.7], [135000, 6.0]]}
    assert gan_ratio_at(r, 100000) == 0.7
    assert abs(gan_ratio_at(r, 125000) - 3.35) < 1e-9
    assert gan_ratio_at(r, 135000) == 6.0 and gan_ratio_at(r, 150000) == 6.0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
