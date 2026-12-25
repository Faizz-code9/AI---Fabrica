"""Full frame plus four overlapping crops. Normalized top-left box coordinates."""
from math import ceil
if __package__:
    from .evaluate_detector import iou
else:
    from evaluate_detector import iou


def windows(width, height):
    tw, th = ceil(.6*width), ceil(.6*height)
    return [(x, y, x+tw, y+th) for y in (0, height-th) for x in (0, width-tw)]


def project(box, region, size):
    label, confidence, x, y, w, h = box
    left, top, right, bottom = region
    width, height = size
    sx, sy = (right-left)/width, (bottom-top)/height
    return [label, confidence, left/width+x*sx, top/height+y*sy, w*sx, h*sy]


def merge(boxes):
    selected = []
    for box in sorted(boxes, key=lambda b: b[1], reverse=True):
        if min(box[4:]) <= .005:
            continue
        if any(other[0] == box[0] and iou(other[2:], box[2:]) > .45 for other in selected):
            continue
        selected.append(box)
        if len(selected) == 12:
            break
    return selected
