"""Shared colors and limits for Waymo viz."""

from __future__ import annotations

from datasets.waymo import BoxClass

BOX_CLASS_COLORS: dict[int, str] = {
    int(BoxClass.VEHICLE): "#00ff66",
    int(BoxClass.PEDESTRIAN): "#ff66cc",
    int(BoxClass.CYCLIST): "#66ccff",
    int(BoxClass.SIGN): "#ffaa00",
    int(BoxClass.UNKNOWN): "#cccccc",
}


def color_for_class(class_id: int) -> str:
    return BOX_CLASS_COLORS.get(int(class_id), "#ffffff")