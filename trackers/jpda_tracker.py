# Standard library imports
import logging
from typing import Optional, List, Tuple, TYPE_CHECKING

# Third party imports
import numpy as np
from numpy.typing import NDArray
from pyehm.core import EHM2

# Local application imports
from .basic_tracker import BasicTracker
from ..filters.KFOffset import KFOffset
from ..filters.KFTrack import KFTrack
from ..gaters.mahalanobis_gater import MahalanobisGater, SimpleMahalanobisGater
from ..likelihoods import IdLikelihood
from ..track.mn_logic import MNLogic
from ..track.track import Track, TrackStage

if TYPE_CHECKING:
    # Only used for type hints
    from ..filters.basic_filter import BasicFilter
    from ..gaters.basic_gater import BasicGater
    from ..likelihoods.basic_likelihood import BasicLikelihood
    from ..track.track_scoring import TrackScoring

logger = logging.getLogger(__name__)


class JPDATracker(BasicTracker):
    """JPDA tracker implementation.
    
    This tracker maintains multiple tracks simultaneously, using a Kalman filter
    for state estimation and a gating algorithm for measurement validation.
    It uses the Joint Probabilistic Data Association (JPDA) method to associate
    measurements with tracks, allowing for multiple measurements to be associated
    with a single track and vice versa.
    """

    def __init__(
        self, 
        filter_obj: Optional["BasicFilter"] = None, 
        gater: Optional["BasicGater"] = None, 
        likelihood: Optional["BasicLikelihood"] = None, 
        track_logic: Optional["TrackScoring"] = None,
        drone_id: int = None,
        yaml_file: Optional[str] = None,
        **kwargs
    ):
        """Initialize the JPDA Tracker.
        
        Args:
            filter_obj: Filter instance for state estimation, defaults to KFTrack
            gater: Gater object for measurement validation, defaults to MahalanobisGater
            likelihood: Component for calculating likelihoods between measurements and tracks, 
                        defaults to IdLikelihood
            track_logic: Track scoring logic for track confirmation/deletion, defaults to MNLogic
            drone_id: ID of the drone the tracker is running on
            yaml_file: Path to YAML configuration file
            **kwargs: Additional tracker parameters passed to parent class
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

        # ID of the drone the tracker is running on
        self.drone_id: int = drone_id

    def update_offset(
            self,
            measurements: NDArray[np.object_],
            tracks: List[Track], 
            validation_matrix: NDArray[np.bool_],
            association_matrix: NDArray[np.float64],
            ) -> None:
        """Calculate the offset between the drone and the measurements.
        
        Args:
            measurements: List of position measurements to be processed
            tracks: List of active tracks to be considered
            validation_matrix: Boolean matrix indicating which measurements
                               are valid for which tracks
            association_matrix: Matrix of association probabilities between
                                tracks and measurements
                                
        Returns:
            None
        """
        offset_list = []
        association_probability = []
        if  validation_matrix[:, 1:].any():
            # we aren't really measuring the offset, we can only measure 
            # the difference between observed and predicted target, which 
            # should be offset corrected already
            for track_idx, track in enumerate(tracks):
                if validation_matrix[track_idx, 1:].any():
                    meas = measurements[validation_matrix[track_idx, 1:].flatten()]
                    probs = association_matrix[track_idx, validation_matrix[track_idx, :]]
                    for m, prob in zip(meas, probs):
                        offset = self.offset_filter.state - (m.position - track.predicted_state[:3])
                        offset_list.append(offset)
                        association_probability.append(prob)
            association_probability = np.array(association_probability)
            association_probability /= np.sum(association_probability)
            offset = np.average(offset_list, axis=0, weights=association_probability)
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

    def update_track(
            self, 
            timestamp: float,
            track: Track, 
            measurements: Optional[NDArray[np.object_]] = None,
            association_probability: Optional[NDArray[np.float64]] = None,
            ) -> None:
        """Update track with associated measurements.
        
        This method processes each measurement associated with the track and updates
        the track's state accordingly. If no measurements are associated, the track
        is updated as a missed detection.
        
        Args:
            timestamp: Current timestamp for the update
            track: The track to update
            measurements: List of measurements associated with the track
            association_probability: Association probabilities for each measurement
                                    (None if no measurements are associated)
        """
        # update the track once with a missed detection
        if measurements is None:
            self.track_logic.update_score(track)
            return None

        # get the current state/cov of the track
        state = [track.predicted_state]
        cov = [track.predicted_covariance]

        # for each measurement update the track with each measurement
        for measurement in measurements:
            state_est, cov_est = self.filter.update(
                track.predicted_state, track.predicted_covariance, measurement
            )
            state.append(state_est)
            cov.append(cov_est)
        
        if self.track_logic.score_interp_possible:
            score = [track.score]
            original_score = track.score
            
            for measurement in measurements:
                self.track_logic.update_score(track, measurement)
                score.append(track.score)
                track.score = original_score  # Restore original score for next iteration
            
            # Final score is probability-weighted average
            track.score = np.average(score, weights=association_probability)
        else:
            self.track_logic.update_score(track, measurements[0]) 
               
        # weight the state/cov by the association probability
        state_update = np.average(state, axis=0, weights=association_probability)
        for idx, (state_est, cov_est) in enumerate(zip(state, cov)):
            err = state_est - state_update
            cov[idx] = cov_est + err @ err.T
        cov = np.average(cov, axis=0, weights=association_probability)
        if np.isnan(state).any() or np.isnan(cov).any():
            logger.warning("State or covariance is NaN")
            return None
        track.update(timestamp, state_update, cov)
        idx_max_prob = np.argmax(association_probability)
        if idx_max_prob == 0:
            track._measurements.append(None)
        else:
            track._measurements.append(measurements[idx_max_prob-1])
        
        return None

    
    def associate(
        self, 
        timestamp: float,
        tracks: List[Track], 
        measurements: NDArray[np.object_],
        is_self: bool = False,
    ) -> NDArray[np.object_]:
        """Associate measurements with tracks and update tracks accordingly.
        
        This method performs measurement-to-track association using the configured
        gater and likelihood calculator, then updates each track with its associated measurements.
        
        Args:
            timestamp: Current timestamp for the association
            tracks: List of tracks to associate measurements with
            measurements: List of measurements to be associated
            is_self: Flag indicating if the measurements are from the same drone,
                     used to calculate offset information when True
            
        Returns:
            NDArray of unused measurements that weren't associated with any tracks
        """
        if not tracks:
            return measurements
        if not measurements.any():
            for track in tracks:
                self.update_track(timestamp, track)
            return measurements
        
        validation_matrix = self.gater.validation_matrix(tracks, measurements)
        # add a column for clutter/missed detection
        validation_matrix = np.hstack(
            (np.ones((validation_matrix.shape[0], 1), dtype=bool), validation_matrix)
            )
        likelihood_matrix = self.likelihood.likelihood_matrix( \
            tracks, measurements, clutter_column=True)
        association_matrix = EHM2.run(validation_matrix, likelihood_matrix)
        
        # deal with the drone offset
        if is_self:
            self.update_offset(
                measurements, tracks, validation_matrix, association_matrix
                )

        # update tracks with associated measurements
        for track_idx, track in enumerate(tracks):
            if validation_matrix[track_idx, 1:].any():
                self.update_track(
                    timestamp,
                    track, 
                    measurements[validation_matrix[track_idx, 1:].flatten()],
                    association_matrix[track_idx, validation_matrix[track_idx, :]]
                    )
            else:
                self.update_track(timestamp, track)
        unused_idx = np.where(~validation_matrix[:, 1:].any(axis=0))[0]
        # select unused measurements
        measurements = measurements[unused_idx].flatten()

        return measurements


    def evaluate(self, measurement_data: Tuple[float, NDArray[np.object_], int]) -> List[Track]:
        """Process new measurements and update tracker state.
        
        This method handles the core tracking logic:
        1. Predicts the current state of existing tracks
        2. Associates measurements with confirmed tracks
        3. Associates remaining measurements with tentative tracks
        4. Creates new tracks from unassociated measurements
        
        Args:
            measurement_data: Tuple containing (timestamp, measurements, drone_id)
                where measurements is a numpy array of position measurements from the same scan.
        
        Returns:
            List of updated tracks
        """
        timestamp, measurements, source_id = measurement_data
        is_self = source_id == self.drone_id
        
        if not measurements.any():
            logger.warning("No measurements to process")
            return self.tracks

        # predict the current state of the track
        for track in self.tracks:
            state_est, cov_est = self.filter.predict(
                track.state,
                track.covariance,
                timestamp - track.timestamp
                )
            track.add_prediction(state_est, cov_est, timestamp)

        ## associate measurements with confirmed tracks
        confirmed_tracks = [track for track in self.tracks if track.stage == TrackStage.CONFIRMED]
        if is_self:
            # predict the offset of the drone in relation to the other drones
            self.offset_filter.predict(timestamp)
            measurements = self.associate(timestamp, confirmed_tracks, measurements, True)
        else:
            measurements = self.associate(timestamp, confirmed_tracks, measurements)

        ## associate measurements with tentative tracks
        tentative_tracks = [track for track in self.tracks if track.stage == TrackStage.TENTATIVE]
        measurements = self.associate(timestamp, tentative_tracks, measurements)

        ## handle unused measurements
        while measurements.any():
            # create a new track for a random measurement
            idx = np.random.choice(np.arange(len(measurements)))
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
            track._measurements.append(measurements[idx])
            self.tracks.append(track)

            measurements = np.delete(measurements, idx)
            if len(measurements) == 0:
                break
            measurements = self.associate(timestamp, [track], measurements)
        
        for track in self.tracks:
            if track.stage == TrackStage.DELETED:
                self.tracks.remove(track)

        return self.tracks
