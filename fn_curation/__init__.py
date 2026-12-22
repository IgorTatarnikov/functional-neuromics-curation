"""Match in-vivo ROIs to ex-vivo cells by eye, after registration.

Build a session from a registration run (``session_from_run``) or from any
transform (``build_session``), then open it with ``fn-curation curate``.
"""

from .prepare import Channel, Original, Source, build_session
from .registration import Pose, load_pose, plane_to_exvivo, session_from_run
from .session import Session
from .suite2p import labels_from_suite2p

__all__ = [
    "Channel",
    "Original",
    "Pose",
    "Session",
    "Source",
    "build_session",
    "labels_from_suite2p",
    "load_pose",
    "plane_to_exvivo",
    "session_from_run",
]
