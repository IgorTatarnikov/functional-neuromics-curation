"""Match in-vivo ROIs to ex-vivo cells by eye, after registration.

Build a session from a registration run (``session_from_run``) or from any
transform (``build_session``), then open it with ``fn-curation curate``.
"""

from .prepare import Channel, Source, build_session
from .registration import Pose, load_pose, plane_to_exvivo, session_from_run
from .session import Session

__all__ = [
    "Channel",
    "Pose",
    "Session",
    "Source",
    "build_session",
    "load_pose",
    "plane_to_exvivo",
    "session_from_run",
]
