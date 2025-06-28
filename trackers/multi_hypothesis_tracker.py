# Standard library imports
from collections import deque
import copy
import logging
import os
from pathlib import Path
from typing import Optional, List, Tuple, TYPE_CHECKING

# third party imports
import numpy as np
from numpy.typing import NDArray

# Local application imports
from ..likelihoods import IdLikelihood
from .basic_tracker import BasicTracker
from ..filters.KFOffset import KFOffset
from ..filters.KFTrack import KFTrack
from ..gaters import MahalanobisGater, SimpleMahalanobisGater
from ..measurement import PosMeasurement
from ..parameterManager import ParameterManager
from ..track.track import Track, TrackStage
from ..track.mn_logic import MNLogic

if TYPE_CHECKING:
    # Only used for type hints
    from ..likelihoods.basic_likelihood import BasicLikelihood
    from ..filters.basic_filter import BasicFilter
    from ..gaters.basic_gater import BasicGater
    from ..track.track_scoring import TrackScoring

logger = logging.getLogger(__name__)

try:
    from ..murty import murty
except ImportError:
    logger.warning("Murty algorithm not available. Please install the murty package when using MHT tracking.")

HYP_ID = 0

class Hypothesis:
    def __init__(self, probability: float):
        global HYP_ID
        self.id: int = HYP_ID
        HYP_ID += 1
        self.tracks: List[Track] = []
        self.probability: float = probability

class MultiHypothesisTracker(BasicTracker):
    """Multi Hypothesis Tracker (MHT) implementation.
    
    This tracker maintains multiple track hypotheses simultaneously, using Kalman filters
    for state estimation and a gating algorithm for measurement validation. It allows
    for handling ambiguous measurement associations by branching track hypotheses.
    
    The MHT can handle complex scenarios with multiple targets, clutter, and missed detections
    by considering multiple possible interpretations of the measurement data.
    """
    def __init__(
        self,
        filter_obj: Optional["BasicFilter"] = None,
        likelihood: Optional["BasicLikelihood"] = None,
        gater: Optional["BasicGater"] = None,
        track_logic: Optional["TrackScoring"] = None,
        pruning_threshold: float = 0.95, # Threshold for pruning hypotheses
        maxlen_hyp_history: Optional[int] = None, # Maximum length of hypothesis history
        max_hypotheses: int = 30, # Maximum number of hypotheses after each time step
        max_branches: int = 4, # maximum number of branches from one hypothesis
        drone_id: int = 0, # ID of the drone the tracker is running on
        yaml_file: Optional[str] = None,
        **kwargs
    ):
        """Initialize the Multi Hypothesis Tracker.
        
        Args:
            filter_obj: Filter instance for state estimation, defaults to KF3D
            gater: Gater object for measurement validation, defaults to MahalanobisGater
            likelihood: Component for calculating likelihoods between measurements and tracks,
                        defaults to IdLikelihood
            **kwargs: Additional tracker parameters including:
                - confirmation_count: Number of detections needed to confirm a track
                - deletion_count: Number of missed detections before track deletion
                - max_hypotheses: Maximum number of hypotheses to maintain
                - pruning_threshold: Minimum hypothesis probability to maintain
        """
        if filter_obj is None:
            filter_obj = KFTrack(yaml_file)
        
        if gater is None:
            gater = MahalanobisGater(yaml_file)
        
        if likelihood is None:
            likelihood = IdLikelihood(yaml_file)
        
        if track_logic is None:
            track_logic = MNLogic(yaml_file)
        
        super().__init__(filter_obj, likelihood, gater, track_logic, yaml_file, **kwargs)

        # It is necessary to track the offset of the drone in relation to the other drones
        self.offset_filter: BasicFilter = KFOffset(self.yaml_file)
        self.offset_gater: BasicGater = SimpleMahalanobisGater()

        self.hypotheses: "deque[List[Hypothesis]]" = deque([[Hypothesis(1.0)]], maxlen=maxlen_hyp_history)
        self.pruning_threshold: float = pruning_threshold
        self.max_hypotheses: int = max_hypotheses
        self.max_branches: int = max_branches

        # ID of the drone the tracker is running on
        self.drone_id: int = drone_id

        # additional parameters
        if yaml_file is None:
            self.yaml_file = os.path.join(Path(__file__).absolute().parents[1], "cfg/mtt_config.yaml")
        else:
            self.yaml_file = yaml_file
        params = ParameterManager(self.yaml_file)
        self.PD: float = params.get_param('PD') # Probability of Detection
        self.PG: float = params.get_param('PG') # Probability of Gating
        self.FAR: float = params.get_param('FAR') # False Alarm Rate

    def update_track(self, timestamp: float, track: Track, meas: Optional[PosMeasurement] = None) -> None:
        """Update a single track with the provided measurement.
        
        This method is responsible for updating the state of a single track based on the
        provided measurement. It uses the filter object to predict and update the track's
        state, and the gater to validate the measurement against the track.
        
        Args:
            timestamp: Timestamp of the update
            track: The track to be updated
            meas: The measurement to update the track with (optional)
        """
        # Predict and update the track state using the filter object
        if meas is None:
            self.track_logic.update_score(track)
            return None
        
        self.track_logic.update_score(track, meas)
        state, cov = self.filter.update(
            track.predicted_state, track.predicted_covariance, meas
        )
        track.update(timestamp, state, cov)

    def update_offset(
            self,
            measurements: NDArray[np.object_],
            tracks: List[Track], 
            ) -> None:
        """Calculate and update the offset between the drone's position and the measurements.
        
        This method computes the positional offset between the drone and associated
        measurement-track pairs. It uses this information to update the drone's
        offset filter, which helps maintain accurate relative positioning.
        
        Args:
            measurements: List of position measurements that have been associated with tracks
            tracks: List of corresponding tracks that match with the provided measurements
                                
        Returns:
            None
        """
        # to make this calculation easier the average of the offset is used
        # to further improve the offset the average can be weighted by the
        # association probability of the measurements to the tracks
        offset_list = []
        for m, track in zip(measurements, tracks):
            offset = self.offset_filter.state - (m.position - track.predicted_state[:3])
            offset_list.append(offset)
        offset = np.average(offset_list, axis=0)
        offset_list = np.hstack(offset_list)

        # update the offset filter with the measurements
        if self.offset_gater.gate(
            self.offset_filter.state, 
            self.offset_filter.cov,
            offset,
            ): # Returns True if offset is within acceptable gate
            # update the offset filter with the measurements
            if offset_list.shape[1] > 1:
                offset_cov = np.cov(offset_list)
            else:
                offset_cov = self.offset_filter.cov
            self.offset_filter.update(offset, offset_cov)
        
        return None

    def get_association_cost(
            self, 
            validation_matrix: NDArray[np.bool_], 
            likelihood_matrix: NDArray[np.float64],
            ) -> Tuple[NDArray[np.bool_], NDArray[np.float64]]:
        """Calculate the association cost between measurements and tracks."""
        n_meas = validation_matrix.shape[0]
        n_tracks = validation_matrix.shape[1]

        prob_matrix = np.zeros((n_meas, n_tracks+n_meas))
        cost_matrix = np.ones((n_meas, n_tracks+n_meas)) * 1e9 # large number

        # entry for false alarm
        far_likelihood = self.FAR * (1-self.PD * self.PG)
        np.fill_diagonal(prob_matrix[:, n_tracks:], far_likelihood)
        np.fill_diagonal(cost_matrix[:, n_tracks:], -np.log(self.FAR))
        
        if n_tracks > 0:
            prob_matrix[:, :n_tracks] = likelihood_matrix
            # Set costs where validation matrix indicates valid associations
            for i in range(n_meas):
                for j in range(n_tracks):
                    if validation_matrix[i, j]:
                        # Convert likelihood ratio to cost
                        cost_matrix[i, j] = -np.log(likelihood_matrix[i, j] / (1-self.PD)) # PG assumed to be 1
                
        return prob_matrix, cost_matrix


    def evaluate(self, measurement_data: Tuple[float, NDArray[np.object_], int]) -> List[List[Hypothesis]]:
        """Process a new measurement and update tracker hypotheses.
        
        This method handles the core tracking logic:
        1. Predicts the state of all existing tracks
        2. Gates measurements against tracks
        3. Generates association hypotheses
        4. Updates tracks based on best associations
        5. Performs hypothesis pruning and merging
        
        Args:
            measurement: Position measurement to be processed
            
        Returns:
            Dict containing tracking results and metrics for all maintained hypotheses
        """
        timestamp, measurements, source_id = measurement_data
        is_self = source_id == self.drone_id
        
        if not measurements.any():
            logger.warning("No measurements to process")
            return self.tracks
        
        # TODO: remove this from the ROS version since there the offset is
        #       used to correct the drone state. For testing the offset needs
        #       to be subtracted from the measurements.
        for measurement in measurements:
            measurement.position -= self.offset_filter.state
        
        self.hypotheses.append([])

        ##### DEBUGGING #####
        if len(measurements) > 1:
            logger.debug(f"Number of measurements: {len(measurements)}")

        for hyp in self.hypotheses[-2]:
            # Predict the state of all existing tracks
            for track in hyp.tracks:
                state_est, cov_est = self.filter.predict(
                track.state,
                track.covariance,
                timestamp - track.timestamp
                )
                track.add_prediction(state_est, cov_est, timestamp)

            live_tracks = [track for track in hyp.tracks if track.stage in [TrackStage.CONFIRMED, TrackStage.TENTATIVE]]
            # for use with the murty algorithm we need to have measurements in the
            # first dimension and tracks in the second dimension
            validation_matrix = self.gater.validation_matrix(live_tracks, measurements).T
            likelihood_matrix = self.likelihood.likelihood_matrix(live_tracks, measurements).T
            # Get the association cost matrix
            likelihood_matrix, cost_matrix = self.get_association_cost(validation_matrix, likelihood_matrix)

            # The Murty algorithm returns the cost indices of assignment
            branch_count = 0
            for (cost, associations) in murty(cost_matrix):
                if branch_count >= self.max_branches:
                    break
                    
                unused_meas = np.ones((measurements.shape[0],), dtype=bool)

                self.hypotheses[-1].append(Hypothesis(hyp.probability))

                for track in live_tracks:
                    self.hypotheses[-1][-1].tracks.append(copy.deepcopy(track))
                
                # update tracks with associations
                for i, association in enumerate(associations):
                    if association >= len(live_tracks):
                        # False alarm
                        continue
                    track = self.hypotheses[-1][-1].tracks[association]
                    self.update_track(timestamp, track, measurements[i])
                    self.hypotheses[-1][-1].probability *= likelihood_matrix[i, association]
                    # Mark the measurement as used
                    unused_meas[i] = False
                
                # update offset estimation
                # to make this calculation easier it is only done for the
                # first hypothesis which is the hypothesis with the highest probability
                # from the previous step
                if is_self:
                    meas = []
                    tracks = []
                    for i, association in enumerate(associations):
                        if association >= len(live_tracks):
                            # False alarm
                            continue
                        meas.append(measurements[i])
                        tracks.append(self.hypotheses[-1][-1][association])
                    meas = np.array(meas, dtype=object)
                    # update the offset filter with the measurements
                    self.update_offset(meas, tracks)
                    is_self = False
                
                # update tracks without associations
                for i, track in enumerate(live_tracks):
                    if i not in associations:
                        self.update_track(timestamp, track)
                
                # initialize new tracks for unused measurements
                while unused_meas.any():
                    idx = np.random.choice(np.arange(unused_meas.size), p=unused_meas/unused_meas.sum())
                    state = np.concatenate([measurements[idx].position, np.zeros((3,1))]).reshape(-1, 1)
                    covariance = np.bmat(
                        [[measurements[idx].covariance, np.zeros((3, 3))], 
                        [np.zeros((3, 3)), np.zeros((3, 3))]]
                    )
                    track = Track(
                            timestamp=timestamp,
                            state=state, 
                            covariance=covariance,
                            meas_id=measurements[idx].id,
                            yaml_file=self.yaml_file,
                            )
                    self.hypotheses[-1][-1].tracks.append(track)

                    # remove any mesurements that are in the gate of the new track
                    validation_matrix = self.gater.validation_matrix([track], measurements[unused_meas]).T
                    if validation_matrix.any():
                        unused_meas[unused_meas] = unused_meas[unused_meas] & ~validation_matrix[:, 0]
                    
                branch_count += 1

        # prune hypotheses
        # for pruning the hypothesis need to be normalized
        total_score = np.sum([hyp.probability for hyp in self.hypotheses[-1]])
        for hyp in self.hypotheses[-1]:
            hyp.probability /= total_score
        self.hypotheses[-1].sort(key=lambda x: x.probability, reverse=True)
        prob = [hyp.probability for hyp in self.hypotheses[-1]]
        prune_idx = np.argmax(np.cumsum(prob) > self.pruning_threshold) + 1
        prune_idx = min(prune_idx, self.max_hypotheses)
        self.hypotheses[-1] = self.hypotheses[-1][:prune_idx]
        # renormalize the probabilities
        total_score = np.sum([hyp.probability for hyp in self.hypotheses[-1]])
        for hyp in self.hypotheses[-1]:
            hyp.probability /= total_score
