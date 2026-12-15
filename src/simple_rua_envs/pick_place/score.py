"""Private cube lift, release and settling rule."""
from math import dist

from simple_rua.environment import Evaluation


class CubeScore:
    def __init__(self, spec):
        self.spec = spec
        self.floor = spec["table"]["height"] + spec["size"] / 2
        self.lifted = False
        self.stable_since = None
        self.anchor = None

    def update(self, sample, seconds):
        p = sample["poses"]["cube"][:3]
        distance = dist(p[:2], self.spec["goal_xy"])
        self.lifted |= p[2] - self.floor >= .03
        state = sample["state"]
        left, right = state["left_contact"], state["right_contact"]
        released = not left and not right and state["width"] > self.spec["size"] + .005
        placed = (self.lifted and released and distance <= self.spec["tolerance_m"]
                  and abs(p[2] - self.floor) <= .003)
        if not placed:
            self.stable_since = None
        elif self.stable_since is None or dist(p, self.anchor) > .001:
            self.stable_since, self.anchor = seconds, p
        stable = seconds - self.stable_since if self.stable_since is not None else 0
        return Evaluation(success=stable >= self.spec["settle_s"], metrics=dict(
            lifted=self.lifted, target_error_mm=round(distance * 1000, 2), stable_s=round(stable, 3)))
