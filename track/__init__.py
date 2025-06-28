"""
Multi-Target Tracking (MTT) track package.

This package provides a track class and different score logic for track update.
"""

from .track import Track, TrackStage
from .track_scoring import TrackScoring
from .mn_logic import MNLogic
from .score_logic import ScoreLogic

__all__ = ['Track', 'TrackStage', 'TrackScoring', 'MNLogic', 'ScoreLogic']
