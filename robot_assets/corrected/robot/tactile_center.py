"""Estimate a spherical target from pad contact positions and encoder geometry."""

import numpy as np


class SphereTracker:
    def __init__(self, center, radius):
        self.center = np.asarray(center, dtype=float)
        self.radius = radius
        self.seen_s = -np.inf
        self.samples = 0

    def update(self, centroids, dt, t):
        estimates = []
        weights = []
        for point, normal_force, vector in centroids:
            if not 0.4 <= normal_force <= 12.0:
                continue
            length = np.linalg.norm(vector)
            if length < 1e-9:
                continue
            radial = self.radius * vector / length
            choices = [point - radial, point + radial]
            candidate = min(choices, key=lambda c: np.linalg.norm(c - self.center))
            distance = np.linalg.norm(candidate - self.center)
            if distance < 0.038:
                estimates.append(candidate)
                weights.append(
                    min(normal_force, 4) * np.exp(-0.5 * (distance / 0.02) ** 2)
                )
        if estimates:
            self.center += (1 - np.exp(-dt / 0.065)) * (
                np.average(estimates, axis=0, weights=weights) - self.center
            )
            self.seen_s = t
            self.samples += 1

    def correction_rate(self, palm_center, t):
        return (
            1.8 * (self.center - palm_center) if t - self.seen_s < 0.18 else np.zeros(3)
        )
