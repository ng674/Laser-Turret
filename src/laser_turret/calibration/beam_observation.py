"""Bounded manual calibration observations, image registration and flash detection."""

from __future__ import annotations

import time

import cv2
import numpy as np


def register_rectangle(reference, current, corners):
    if reference.shape != current.shape:
        raise ValueError("target image size changed")
    mask = np.zeros(reference.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.asarray(corners, dtype=np.int32), 255)
    mask = cv2.erode(mask, np.ones((15, 15), dtype=np.uint8))
    sift = cv2.SIFT_create(nfeatures=800)
    first, desc_first = sift.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), mask)
    second, desc_second = sift.detectAndCompute(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), None)
    if desc_first is None or desc_second is None:
        raise ValueError("target texture cannot be matched")
    matches = cv2.BFMatcher().knnMatch(desc_first, desc_second, k=2)
    good = [
        pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance
    ]
    if len(good) < 15:
        raise ValueError("not enough matching target features; keep plate visible")
    old = np.array([first[m.queryIdx].pt for m in good], dtype=np.float32)
    new = np.array([second[m.trainIdx].pt for m in good], dtype=np.float32)
    transform, inliers = cv2.findHomography(old, new, cv2.RANSAC, 2.0)
    if (
        transform is None
        or not np.isfinite(transform).all()
        or int(inliers.sum()) < 15
        or float(inliers.mean()) < 0.5
    ):
        raise ValueError("target registration is ambiguous")
    projected = cv2.perspectiveTransform(old.reshape(-1, 1, 2), transform).reshape(-1, 2)
    errors = np.linalg.norm(projected - new, axis=1)[inliers.ravel().astype(bool)]
    if float(np.median(errors)) > 1.0:
        raise ValueError("target registration error too large")
    quad = cv2.perspectiveTransform(
        np.asarray(corners, dtype=float).reshape(4, 1, 2), transform
    ).reshape(4, 2)
    return quad, {
        "matches": len(good),
        "inliers": int(inliers.sum()),
        "median_error_px": float(np.median(errors)),
    }


def require_target_still(reference, current, corners, max_motion_px=1.5):
    mask = np.zeros(reference.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.asarray(corners, dtype=np.int32), 255)
    mask = cv2.erode(mask, np.ones((15, 15), dtype=np.uint8))
    before = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    features = cv2.goodFeaturesToTrack(
        before, maxCorners=100, qualityLevel=0.02, minDistance=7, mask=mask
    )
    if features is None or len(features) < 15:
        raise ValueError("insufficient target texture for a stability check")
    located, status, _ = cv2.calcOpticalFlowPyrLK(
        before, after, features, None, winSize=(15, 15), maxLevel=2
    )
    if located is None or status.sum() < 15:
        raise ValueError("target stability could not be confirmed")
    moved = np.linalg.norm((located - features).reshape(-1, 2), axis=1)[status.ravel().astype(bool)]
    if not np.isfinite(moved).all():
        raise ValueError("invalid target stability readings")
    median = float(np.median(moved))
    if median > max_motion_px or float(np.percentile(moved, 80)) > 2 * max_motion_px:
        raise ValueError(f"target/camera moved ({median:.1f} px); keep both fixed")
    return median


def find_red_flash(baseline, frames, corners, min_score=18.0):
    mask = np.zeros(baseline.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.asarray(corners, dtype=np.int32), 1)
    mask = cv2.erode(mask, np.ones((11, 11), dtype=np.uint8)).astype(bool)
    if not mask.any():
        raise ValueError("target region is empty")
    baseline = baseline.astype(np.float32)
    groups = []
    for frame_index, image in enumerate(frames):
        delta = image.astype(np.float32) - baseline
        score = delta[:, :, 2] - 0.5 * delta[:, :, 1] - 0.5 * delta[:, :, 0]
        score -= float(np.median(score[mask]))
        red = image[:, :, 2].astype(float)
        positive = (
            mask
            & (score >= min_score)
            & (delta[:, :, 2] >= 20)
            & (red > image[:, :, 1].astype(float) + 12)
            & (red > image[:, :, 0].astype(float) + 12)
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(positive.astype(np.uint8))
        for label in range(1, count):
            if not 1 <= stats[label, cv2.CC_STAT_AREA] <= 80:
                continue
            ys, xs = np.where(labels == label)
            weights = score[ys, xs]
            point = np.array([np.average(xs, weights=weights), np.average(ys, weights=weights)])
            peak = float(weights.max())
            group = next((g for g in groups if np.linalg.norm(g["pixel"] - point) <= 3), None)
            if group is None:
                groups.append({"pixel": point, "frames": {frame_index}, "peak": peak})
            else:
                group["frames"].add(frame_index)
                if peak > group["peak"]:
                    group["pixel"], group["peak"] = point, peak
    valid = [g for g in groups if 2 <= len(g["frames"]) < 0.8 * len(frames)]
    if not valid:
        return None
    best = max(valid, key=lambda g: (g["peak"], len(g["frames"])))
    return {
        "pixel": best["pixel"].tolist(),
        "visible_frames": len(best["frames"]),
        "peak_score": best["peak"],
    }


def pulse_and_observe(light, read_packet, guard, *, clock=time.monotonic, duration_s=0.45):
    """One deliberate bounded pulse. No background heartbeat can prolong arming."""

    def fresh(packet):
        if packet is None:
            raise RuntimeError("camera did not provide a fresh frame")
        age = clock() - packet.received_monotonic_s
        if not 0 <= age <= 0.150:
            raise RuntimeError("camera frame stale before pulse/capture")

    frames = []
    try:
        packet = read_packet()
        fresh(packet)
        guard(packet)
        fresh(packet)  # guard inference may stall
        light.arm()
        light.heartbeat()
        fresh(packet)
        light.pulse()
        began = clock()
        while clock() - began < duration_s:
            packet = read_packet()
            fresh(packet)
            guard(packet)
            fresh(packet)
            frames.append(packet.image.copy())
    finally:
        light.off()
    return frames
