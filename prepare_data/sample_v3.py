"""Chronological session sampling for the three STCCR tasks."""

from bisect import bisect_left
from itertools import accumulate

import numpy as np


def sessions_for_user(events, merge_seconds, session_minutes, max_delta_minutes):
    """Sort in UTC, collapse repeat visits and drop sessions without transitions."""
    sessions = []
    current = []
    for event in sorted(events):
        if current:
            previous = current[-1]
            gap = event.utc - previous.utc
            if gap == 0 or (event.venue == previous.venue and gap < merge_seconds):
                continue
            if gap >= session_minutes * 60 or gap > max_delta_minutes * 60:
                if len(current) > 1:
                    sessions.append(current)
                current = []
        current.append(event)
    if len(current) > 1:
        sessions.append(current)
    return sessions


def split_sessions(sessions):
    """Pick the closest 60/80% check-in boundaries without splitting a session."""
    if len(sessions) < 3:
        raise ValueError("Each user needs at least three multi-event sessions")
    ends = list(accumulate(map(len, sessions)))
    train = min(range(1, len(ends) - 1), key=lambda i: abs(ends[i - 1] - 0.6 * ends[-1]))
    val = min(range(train + 1, len(ends)), key=lambda i: abs(ends[i - 1] - 0.8 * ends[-1]))
    return ["train"] * train + ["val"] * (val - train) + ["test"] * (len(ends) - val)


def samples(sessions, user, venue_ids, history_days):
    """Use all earlier in-window sessions and the observed prefix of this session."""
    events = [event for session in sessions for event in session]
    timestamps = [event.utc for event in events]
    locations = np.asarray([venue_ids[event.venue] for event in events], dtype=np.int64)
    weekdays = np.asarray([event.local.weekday() for event in events], dtype=np.uint8)
    hours = np.asarray([event.local.hour for event in events], dtype=np.uint8)
    minutes = np.asarray([event.local.minute for event in events], dtype=np.uint8)
    gaps = np.diff(timestamps, prepend=timestamps[0]).astype(np.float32) / 60.0
    start = 0
    for split, session in zip(split_sessions(sessions), sessions):
        stop = start + len(session)
        # Session boundaries have no observed transition to predict. The current
        # session's first input is always available, even with no history.
        gaps[start] = 0
        left = bisect_left(timestamps, timestamps[start] - history_days * 86400, hi=start)
        x = slice(left, stop - 1)
        y = slice(start + 1, stop)
        observed = gaps[x].copy()
        observed[0] = 0
        yield split, dict(
            X_users=user,
            X_lengths=stop - left - 1,
            X_target_lengths=len(session) - 1,
            X_locations=locations[x],
            X_delta_times=observed,
            X_local_weekdays=weekdays[x],
            X_local_hours=hours[x],
            X_local_mins=minutes[x],
            Y_locations=locations[y],
            Y_delta_times=gaps[y].copy(),
        )
        start = stop
