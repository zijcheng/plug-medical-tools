"""The crop of a fundus photograph to its round field, as AutoMorph's step M0 makes it.

    field(pixels)       8-bit pixels [height, width, 3] -> [side, side, 3], black around the field

THIS FILE IS FOR NON-COMMERCIAL USE ONLY. The rest of the repository is under the MIT licence; this file is under
CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/), because its steps and their numbers come from
    EyeQ        Fu et al., MICCAI 2019. github.com/HzFu/EyeQ, EyeQ_preprocess/fundus_prep.py, under that licence. Its authors
                want to be asked for permission before any commercial use
    AutoMorph   Zhou et al., Translational Vision Science & Technology 2022. github.com/rmaphoh/AutoMorph,
                M0_Preprocess/fundus_prep.py, taken from EyeQ; under the Apache License 2.0 (AUTOMORPH_LICENSE beside this file)
Changed here: the code is written anew, and a picture in which no round field is found is taken whole.
"""
import cv2
import numpy as np


def bright_part(grey):
    """1 where the photograph shows something, 0 for the dark around it. Dark spots inside the field (a haemorrhage, the
    fovea) belong to the field: only what is dark and joined to a corner is outside."""
    mask = (grey > max(5, grey.mean() / 3 - 5)).astype(np.uint8)
    dark = 1 - mask
    for corner in ((0, 0), (grey.shape[1] - 1, grey.shape[0] - 1)):
        cv2.floodFill(dark, None, corner, 0)
    square = np.ones((20, 20), np.uint8)
    return cv2.dilate(cv2.erode(mask + dark, square), square)          # thin things at the rim go: a label, a reflection


def circle(mask):
    """(row, column, radius) of the round field, or None where there is no edge to find it by. The centre lies in the
    middle of the longest rows and columns; the radius is the distance from it at which most of the edge lies."""
    if not mask.any():
        return None
    row, column = (np.flatnonzero(along > 0.95 * along.max()).mean() for along in (mask.sum(1), mask.sum(0)))
    size = max(mask.shape[1] // 400 * 2 + 1, 3)
    edge = np.nonzero(cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))))
    if not len(edge[0]):
        return None
    counts = np.bincount(np.ceil(np.hypot(edge[0] - row, edge[1] - column)).astype(int))
    return row, column, int(np.flatnonzero(counts > 0.995 * counts.max()).max())


def field(pixels):
    """[height, width, 3] 8-bit pixels -> [side, side, 3]: the round field of the photograph, black around it. A picture
    without a dark surround has no edge to find the field by: it is taken whole."""
    pixels = np.ascontiguousarray(pixels)
    mask = bright_part(cv2.normalize(cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY), None, 0, 255, cv2.NORM_MINMAX))
    found = circle(mask)
    if found:
        row, column, radius = found
        disc = cv2.circle(np.zeros(mask.shape, np.uint8), (int(column), int(row)), radius, 1, -1)
        top, left = max(0, int(row - radius)), max(0, int(column - radius))
        pixels = (pixels * disc[:, :, None])[top:top + 2 * radius, left:left + 2 * radius]
    height, width = pixels.shape[:2]
    side = max(height, width)
    out = np.zeros((side, side, 3), np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    out[top:top + height, left:left + width] = pixels
    return out
