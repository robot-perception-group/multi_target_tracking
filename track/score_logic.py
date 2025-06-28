# Standard library imports
from typing import Optional, TYPE_CHECKING

# Third party imports
import numpy as np

# Local application imports
from .track import Track, TrackStage
from .track_scoring import TrackScoring
from ..likelihoods import MahalanobisLikelihood

if TYPE_CHECKING:
    # Only used for type hints
    from ..likelihoods import BasicLikelihood
    from ..measurement import PosMeasurement

class ScoreLogic(TrackScoring):
    def __init__(self, yaml_file: Optional[str] = None, likelihood: Optional["BasicLikelihood"] = None) -> None:
        """
        Initialize the track logic with configuration parameters.

        This class handles the logic for track management in a Multi-Target Tracking (MTT) system,
        including track confirmation, deletion, and score updates.

        Args:
            likelihood (BasicLikelihood, optional): Likelihood model used for track scoring.
                                                   Defaults to MahalanobisLikelihood if None.

        Attributes:
            likelihood (BasicLikelihood): The likelihood model used for track scoring
            PD (float): Probability of detection for targets
            PG (float): Probability of gating (probability that a true measurement falls within the gate)
            lam (float): Forgetting factor for recursive score updates (between 0 and 1, 
                         closer to 1 means slower forgetting)
            alpha (float): Probability of rejecting a true track (Type I error)
            beta (float): Probability of confirming a false track (Type II error)
            FAR (float): False alarm rate (false alarms per unit volume)
            score_del_confirmed (float): Score threshold below which confirmed tracks are deleted
            Lh (float): Upper threshold for track confirmation (log-likelihood ratio)
            Ll (float): Lower threshold for track deletion (log-likelihood ratio)
        """
        super().__init__(yaml_file)
        if likelihood is None:
            likelihood = MahalanobisLikelihood(yaml_file=yaml_file)
            
        self.likelihood = likelihood
        self.PD: float = self.params.get_param('PD')
        self.PG: float = self.params.get_param('PG')
        self.lam: float = self.params.get_param('lambda')
        self.alpha: float = self.params.get_param('alpha')
        self.beta: float = self.params.get_param('beta')
        self.FAR: float = self.params.get_param('FAR')
        self.score_del_confirmed: float = self.params.get_param('score_del_confirmed')
        self.Lh: float = np.log((1-self.alpha)/self.beta)
        self.Ll: float = np.log(self.alpha/(1-self.beta))
        self.score_interp_possible = True
    
    def update_score(
        self, track: Track, measurement: Optional["PosMeasurement"] = None
    ) -> Track:
        """
        Update track stage based on measurement data and likelihood ratio.
        
        Args:
            track: The track to update
            measurement: The current measurement data, or None if no detection
            
        Returns:
            Track: Updated track instance with potentially modified stage
        """
        if track.stage not in [TrackStage.TENTATIVE, TrackStage.CONFIRMED]:
            return track
        
        # update likelihood ratio
        if measurement is not None:
            yl = np.float64(self.likelihood.likelihood(track, measurement))
            lt = np.log(self.PD * self.PG * yl / self.FAR)
        else:
            lt = np.log(1 - self.PD * self.PG)
        track.score = self.lam * track.score + lt

        # update track stage based on likelihood ratio
        if track.stage == TrackStage.CONFIRMED and track.score <= self.score_del_confirmed:
            track.stage = TrackStage.ARCHIVED
        elif track.stage == TrackStage.TENTATIVE:
            if track.score >= self.Lh:
                track.stage = TrackStage.CONFIRMED
            elif track.score <= self.Ll:
                track.stage = TrackStage.DELETED
        return track