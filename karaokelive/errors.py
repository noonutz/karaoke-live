"""Errors whose text is advice for the person running karaoke-live."""
from __future__ import annotations


class SetupProblem(RuntimeError):
    """Something has to be installed or upgraded.

    `str()` is a short Thai message with the command to run, ready to show on
    the command line or in the panel without a traceback.
    """


class UnreadableInput(RuntimeError):
    """A file given to karaoke-live that cannot be read as audio.

    `str()` is a short Thai message naming the file, ready to show on the
    command line or in the panel without a traceback.
    """
