# standard libraries
import collections
import csv
from dataclasses import dataclass
import gc
import json
import math
from multiprocessing.pool import ThreadPool
import os
import random
import re
import sys
import textwrap
import timeit
from typing import Iterator, Optional, Dict, Any

# third-party libraries
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pylru
import scipy.io as sio

# custom modules and functions
import src.analysis.boundary_contact as boundary_contact
from src.analysis.boundary_contact import runBoundaryContactAnalyses
from src.utils.tracking_selection import load_tracking_data
from src.caching.wall_contact_cache import (
    apply_wall_payload_to_trj,
    build_wall_cache_spec,
    extract_wall_payload_from_trj,
    load_wall_cache_npz,
    manifest_matches,
    save_wall_cache_npz,
    wall_payload_has_required_regions,
    _sha256_file,
)
from src.utils.common import (
    CT,
    Xformer,
    cVsA,
    cVsA_l,
    filterDataAndCalcDiffs,
    flyDesc,
    frame2hm,
    skipMsg,
)
from src.utils.constants import (
    COMR_OK,
    COMR_NO_FULL_BUCKETS,
    COMR_BAD_TRAJ,
    COMR_EXCLUDED_PAIR,
    COMR_SEG_TOO_SHORT_EXCL_ENDPOINTS,
    COMR_EMPTY_BUCKET,
    COMR_NAN_MEAN,
    COMR_INSUFF_REWARDS,
    COMR_INCOMPLETE_BUCKET,
    COMR_WALL_CONTACT,
    COMR_SEG_TOO_SHORT,
    COMR_SEG_MEDDIST_NAN,
    COMR_SEG_EMPTY_XY,
    COMR_SEG_ALL_NAN_X_OR_Y,
    COMR_SEG_MEDDIST_FILTER,
    COMR_SEG_MEAN_NAN,
    COMR_SEG_WALL_CONTACT_FILTER,
    CONTACT_BUFFER_OFFSETS,
    MIDLINE_BOUNDARY_DIST,
    AGAROSE_BOUNDARY_DIST,
    HEATMAP_DIV,
    LGC2,
    MIDLINE_XING2,
    POST_SYNC,
    RDP_MIN_LINES,
    RI_START,
    RI_START_POST,
    SPEED_ON_BOTTOM,
    ST,
    VBA,
)
from src.utils.large_turn_debug import save_large_turn_exit_table
from src.analysis.contact_event_training_comparison import (
    ContactEventTrainingComparison,
)
from src.analysis.between_reward_filters import (
    min_between_reward_sync_bucket_trajectories,
)
from src.analysis.episode_filters import (
    EPISODE_TYPE_INNER_EXIT_REENTRY,
    EPISODE_TYPE_OUTER_ENTRY_REEXIT,
    episode_within_window,
    min_episode_count_for_type,
)
from src.analysis.behavior_states import (
    analyze_trajectory_behavior_states,
    behavior_state_config_from_opts,
)
from src.analysis.agarose_reward_geometry_audit import (
    audit_site_candidates,
    select_maximin_complete_draw,
)
from src.analysis.agarose_frame_policy import (
    agarose_percentage_masks,
    htl_agarose_center_trace,
)
from src.analysis.agarose_boundary_policy import (
    AGAROSE_BOUNDARY_POLICY_HYSTERETIC,
    normalize_agarose_boundary_policy,
)
from src.analysis.ellipse_to_boundary_dist import (
    TrjDataContainer,
    VaDataContainer,
    WALL_ORIENTATION_FOR_TURN,
)
from src.analysis.large_turns import (
    RewardAnchoredTurnFinder,
    RewardCircleAnchoredTurnFinder,
)
from src.analysis.motion import CircularMotionDetector, DataCombiner
from src.analysis.rewards_per_distance import rewards_per_distance
from src.analysis.trajectory import Trajectory
from src.analysis.training import Training
from src.plotting.event_chain_plotter import EventChainPlotter
from src.plotting.trx_plotter import TrxPlotter
from src.plotting.wall_contact_utils import build_wall_contact_mask_for_window
import src.utils.util as util
from src.utils.video_playback import FrameCommandInput
from src.utils.util import (
    ArgumentError,
    VideoError,
    AVI_X,
    COL_G,
    COL_R,
    COL_W,
    COL_Y,
    SPACES_AFTER_TAB,
)
from src.utils.util import error
from src.analysis.va_spd_calculator import VASpeedCalculator
from src.analysis.va_turn_directionality_collator import VATurnDirectionalityCollator
from src.analysis.va_turn_prob_dist_collator import VATurnProbabilityDistanceCollator
from src.exporting.wall_contacts_per_reward_interval import (
    build_wall_contacts_per_reward_interval_payload,
)
from src.exporting.wall_contacts_per_sync_bkt import (
    build_wall_contacts_per_sync_bkt_payload,
)

BACKGROUND_CHANNEL = 0  # blue (default for tracking)
SYNC_CTRL = False  # whether to start sync buckets after control reward
DELAY_IMG_FILE = "imgs/delay.png"
TRX_IMG_FILE = "imgs/%s__t%d.png"

per_va_processing_times = []
per_bnd_processing_times = []
per_lgt_processing_times = []


def _apply_boundary_contact_results(va, trajectory_indices, results):
    """Attach worker results to the trajectories that produced the jobs."""
    if len(trajectory_indices) != len(results):
        raise RuntimeError(
            "boundary-contact worker returned an unexpected number of results"
        )
    for trajectory_index, result in zip(trajectory_indices, results):
        for key, value in result.items():
            if key == "wall_orientations":
                setattr(va, key, value)
            else:
                setattr(va.trx[trajectory_index], key, value)


@dataclass(frozen=True)
class BetweenRewardSegmentCOM:
    b_idx: int
    s: int
    e: int
    mx_mm: float
    my_mm: float
    mag_mm: float
    med_d_mm: float
    # Optional: max distance from reward center during segment (mm)
    # Filled when requested; otherwise NaN for backward compatibility.
    max_d_mm: float = float("nan")
    # Optional: absolute frame index at which max distance occurs (in original video frames).
    # Filled when max is requested; otherwise None.
    max_d_i: int | None = None
    detail: Optional[Dict[str, Any]] = None
    why: Optional[str] = None  # None means "used"; else describes skip reason


@dataclass
class SlimTrajectory:
    """
    Lightweight post-analysis stand-in for Trajectory.

    Keeps only the minimum state needed by summary-oriented downstream code paths.
    """

    f: int
    opts: Any
    _bad: bool
    outside_durations: Optional[Any] = None

    def bad(self, bad=None):
        if bad is not None:
            self._bad = bad
        return self._bad


# analysis of a single video
class VideoAnalysis:
    _ON_KEY = re.compile(r"^v[1-9]\d*(\.\d+)?$")  # excludes, e.g., 'v0'

    numPostBuckets, numNonPostBuckets = None, 4
    rpiNumPostBuckets, rpiNumNonPostBuckets = None, 0

    fileCache = pylru.lrucache(1)
    currFn, currAImg = None, None

    # f: fly to analyze, e.g., for HtL (0-19); None: regular chamber
    def __init__(self, fn, gidx, opts, f=None):
        """
        Initializes the VideoAnalysis class, setting up the analysis environment for a given video.

        This constructor takes the filename of the video to be analyzed, a group index, analysis options,
        and optionally, a specific fly to analyze. It performs initial setup tasks such as loading data,
        initializing trajectories, and setting default options based on the analysis requirements. It also
        handles conditional analyses such as circular and turning motion analysis, boundary contact analyses,
        and the generation of various outputs (e.g., annotated videos, MAT files, JAABA trx files).

        Parameters:
        - fn (str): Filename of the video to be analyzed.
        - gidx (int): Group index used to identify the video within a set or batch of analyses.
        - opts (object): An object containing options that dictate how the analysis should be performed.
        - f (int, optional): Specifies a particular fly to analyze within the video. If None, a regular
                             chamber analysis is assumed (a single-fly video)

        The method prints the start of the analysis process and skips the analysis if the trajectory data
        for the first fly is marked as bad. It performs a series of analyses based on the provided options,
        including reward calculations, boundary contact events, turning motion analysis, and more. It
        concludes by cleaning up boundary contact data and logging the processing time if timing measurements
        are enabled.

        Note:
        This method is crucial for initializing the analysis process, setting up the data and options
        required for a comprehensive study of fly behavior within the experimental video.
        """
        if opts.timeit:
            start_t = timeit.default_timer()
        print(
            "=== analyzing %s%s ===\n"
            % (util.basename(fn), "" if f is None else ", fly %d" % f)
        )

        self.opts = opts
        self.gidx, self.f = gidx, f
        self._skipped = True  # for early returns
        self._loadData(fn)
        if self.isyc:
            print("yoked control")
            return
        self.flies = (0,) if self.noyc else (0, 1)
        if opts.annotate:
            self._writeAnnotatedVideo()
            return
        self.setOptionDefaults()

        if (
            getattr(opts, "behavior_state_analysis", False)
            and getattr(opts, "behavior_state_detector", "haberkern")
            == "schmitt_butterworth"
            and not getattr(opts, "wall", None)
        ):
            opts.wall = (
                f"{CONTACT_BUFFER_OFFSETS['wall']['min']}|"
                f"{CONTACT_BUFFER_OFFSETS['wall']['max']}"
            )

        needs_tp = (
            opts.contact_geometry == "horizontal" and opts.turn_prob_by_dist
        ) or (opts.contact_geometry == "circular" and opts.outside_circle_radii)
        needs_turnback_theta_alignment = bool(
            getattr(opts, "turnback_excursion_bin_require_home_vector_alignment", False)
        )
        if (
            needs_tp
            or getattr(opts, "behavior_state_analysis", False)
            or needs_turnback_theta_alignment
        ):
            opts.chooseOrientations = True

        if (
            opts.cTurnAnlyz or opts.rTurnAnlyz or opts.outside_circle_radii
        ) and not opts.wall:
            setattr(
                opts,
                "wall",
                f"{CONTACT_BUFFER_OFFSETS['wall']['min']}|"
                f"{CONTACT_BUFFER_OFFSETS['wall']['max']}",
            )
            opts.chooseOrientations = True
        if opts.wall or opts.boundary or opts.agarose:
            opts.chooseOrientations = True
        self._initTrx()
        self._initSlots()
        self._readNoteFile(fn)  # possibly overrides whether trajectories bad
        if opts.circle:
            self._analyzeCircularAndTurningMotion()
        self.runBoundaryContactAnalyses()
        if getattr(opts, "behavior_state_analysis", False):
            self._analyzeBehaviorStates()
        if opts.jaabaOut:
            for trj in self.trx:
                CircularMotionDetector(trj, opts).writeJaabaTrxFile()
            return
        elif opts.matFile:
            self._writeMatFile()
            return
        elif opts.play:
            self._playAnnotatedVideo()
            return
        if self.trx[0].bad():
            print("\n*** skipping analysis ***")
            return
        print()

        self._skipped = False
        if self.circle or self.choice:
            self._analysisImage()
        self.byBucket()
        if self.circle:
            self.calcRewardsPre()
            self.calcPreFloorExploration(mm_bin_size=opts.pre_explor_grid_sz)
            self.bySyncBucket()
            self.bySyncBucket2()  # pass True to get maximum distance reached
            self.byPostBucket()
            self.bySyncBucketMedDist()
            self.bySyncBucketCOM(
                relative_to_reward=True,
                store_mag=True,
                per_segment_min_meddist_mm=getattr(
                    opts, "com_per_segment_min_meddist_mm", 0.0
                ),
            )
            self.byReward()
            self.byTraining()
            if opts.plotTrx:
                TrxPlotter(self, self.opts).plotTrx(mode=opts.plotTrx)
            if opts.plotThm:
                TrxPlotter(self, self.opts).plotTrx(mode="hm")
            if opts.plotThmNorm:
                TrxPlotter(self, self.opts).plotTrx(mode="hm_norm")
            if opts.rdp:
                self.rdpAnalysis()
            self.speed()
            VASpeedCalculator(self, opts).calcSpeedsOverSBs()
            self.rewardsPerMinute()
            if opts.outside_circle_radii:
                self.analyzeOutsideCirclePeriods()
            if opts.prefCircleSlideRad:
                self._aggregate_slide_circle_metrics()
            if opts.rpd:
                self._rewards_per_distance()
            if getattr(opts, "turnback_dual_circle", False):
                self.analyzeRewardTurnbackDualCircle()
            if getattr(opts, "reward_return_distance", False):
                self.analyzeRewardReturnDistance()
                self._maybe_plot_rrd_segments(self.opts)
            if getattr(opts, "return_prob_seg_plots", False):
                self._maybe_plot_return_prob_segments(self.opts)
            if getattr(opts, "btw_rwd_shortest_tail", False):
                self.byShortestBetweenRewardDistances(
                    trainings=getattr(opts, "btw_rwd_shortest_tail_trainings", None),
                    q=float(getattr(opts, "btw_rwd_shortest_tail_q", 0.05)),
                    n_min=int(getattr(opts, "btw_rwd_shortest_tail_n_min", 15)),
                    k_floor=int(getattr(opts, "btw_rwd_shortest_tail_k_floor", 3)),
                )
                if getattr(opts, "btw_rwd_shortest_tail_examples", False):
                    self.export_shortest_tail_examples(
                        trainings=getattr(
                            opts, "btw_rwd_shortest_tail_examples_trainings", None
                        ),
                        flies=getattr(
                            opts, "btw_rwd_shortest_tail_examples_flies", None
                        ),
                        topk=int(
                            getattr(opts, "btw_rwd_shortest_tail_examples_topk", 6)
                        ),
                        num_intervals=int(
                            getattr(opts, "btw_rwd_shortest_tail_examples_num", 6)
                        ),
                        pad=int(getattr(opts, "btw_rwd_shortest_tail_examples_pad", 5)),
                        zoom=bool(
                            getattr(opts, "btw_rwd_shortest_tail_examples_zoom", True)
                        ),
                        zoom_radius_mm=getattr(
                            opts, "btw_rwd_shortest_tail_examples_zoom_radius_mm", None
                        ),
                        outdir=getattr(
                            opts, "btw_rwd_shortest_tail_examples_outdir", None
                        ),
                        pick=str(
                            getattr(
                                opts,
                                "btw_rwd_shortest_tail_examples_pick",
                                "largest_delta",
                            )
                        ),
                    )
            if (
                getattr(opts, "agarose_dual_circle", False)
                or getattr(opts, "agarose_virtual_control", False)
            ) and self.ct in (
                CT.large,
                CT.large2,
            ):
                self.analyzeAgaroseDualCircleAvoidance()
                if getattr(opts, "agarose_virtual_control", False):
                    virtual_method = str(
                        getattr(
                            opts,
                            "agarose_virtual_control_method",
                            "reward-analytical",
                        )
                    )
                    if virtual_method == "reward-analytical":
                        self.analyzeAgaroseRewardMatchedVirtualControl()
                    elif virtual_method == "arena-rotation":
                        self.analyzeAgaroseDualCircleAvoidance(
                            center_rotation_deg=float(
                                getattr(opts, "agarose_virtual_rotation_deg", 45.0)
                            ),
                            result_prefix="agarose_virtual",
                        )
                    else:
                        raise ValueError(
                            "agarose_virtual_control_method must be "
                            "'reward-analytical' or 'arena-rotation'"
                        )
                    if self._agaroseDualCircleDebugRequested():
                        self.agarose_dual_circle_debug_rows = list(
                            getattr(self, "agarose_dual_circle_debug_rows", [])
                        ) + list(
                            getattr(self, "agarose_virtual_dual_circle_debug_rows", [])
                        )
            if getattr(opts, "wall", None):
                self.bySyncBucketWallContactPct()
            if getattr(opts, "reward_lv", False):
                self.bySyncBucketRewardLV()
        if getattr(self.opts, "export_wall_contacts_per_sync_bkt_npz", None):
            try:
                self.wall_contacts_per_sync_bkt_payload = (
                    build_wall_contacts_per_sync_bkt_payload(self)
                )
            except Exception as e:
                if getattr(self.opts, "wall_debug", False):
                    print(
                        f"[wall_contacts_export] WARNING: could not build payload: {e!r}"
                    )
        if getattr(self.opts, "export_wall_contacts_per_reward_interval_npz", None):
            try:
                self.wall_contacts_per_reward_interval_payload = (
                    build_wall_contacts_per_reward_interval_payload(self)
                )
            except Exception as e:
                if getattr(self.opts, "wall_debug", False):
                    print(
                        f"[wall_contacts_export] WARNING: could not build payload: {e!r}"
                    )
        for opt, evt_name in (
            ("wall", "wall_contact"),
            ("agarose", "agarose_contact"),
            ("boundary", "boundary_contact"),
            ("turn", "turn"),
        ):
            if getattr(opts, opt):
                if opt == "turn":
                    boundary_tps = getattr(opts, opt)
                    for boundary_tp in boundary_tps:
                        turn_tps = ["inside_line", "outside_line", "edge"]
                        if boundary_tp != "wall":
                            turn_tps.append("ctr")
                        for turn_tp in turn_tps:
                            self.contactEventsBySyncBucket(
                                "%s_%s_turn" % (turn_tp, boundary_tp)
                            )
                            if opts.turn_dir and boundary_tp != "wall":
                                self.determineTurnDirectionality(boundary_tp, turn_tp)
                else:
                    self.contactEventsBySyncBucket(evt_name)
        if opts.turn_dir:
            turn_dir_collator = VATurnDirectionalityCollator(self, self.opts)
            turn_dir_collator.calcTurnDirectionalityMetrics()

        for bnd_tp in ("agarose", "boundary"):
            if not getattr(opts, bnd_tp):
                continue
            self._analyzeRegionPreference(bnd_tp)
        if opts.debug_large_turns:
            self.debug_large_turns = True
        if opts.cTurnAnlyz:
            if opts.timeit:
                lg_turn_start = timeit.default_timer()
            turn_finder = RewardCircleAnchoredTurnFinder(
                self,
                opts.min_turn_speed,
                opts.lg_turn_nbins,
                int(opts.end_turn_before_recontact),
                opts.lg_turn_plots,
                opts.imageFormat,
                getattr(opts, "dump_large_turn_exits", False),
            )
            turn_finder.calcLargeTurnsAfterCircleExit()
            # Compute sync-bucket metric
            self.bySyncBucketMeanLgTurnStartDist()
            if getattr(opts, "dump_large_turn_exits", False):
                save_large_turn_exit_table(
                    self, "per_fly_turn_exit_tables/", per_fly=True
                )
            if opts.timeit:
                per_lgt_processing_times.append(timeit.default_timer() - lg_turn_start)
        if getattr(opts, "rTurnAnlyz", False):
            if opts.timeit:
                r_turn_start = timeit.default_timer()

            return_turn_finder = RewardAnchoredTurnFinder(self, opts.min_turn_speed)
            return_turn_finder.calcLargeTurnsAfterReward()
            if getattr(opts, "reward_turn_debug", False):
                self.debugRewardLgTurns()

            # Compute per-sync-bucket summaries
            self.bySyncBucketMeanRewardLgTurnPathLen()

            if opts.timeit:
                per_lgt_processing_times.append(timeit.default_timer() - r_turn_start)
        if needs_tp:
            turn_prob_dist_collator = VATurnProbabilityDistanceCollator(self, opts)
            turn_prob_dist_collator.calcTurnProbabilitiesByDistance()
        if self.choice:
            if self.openLoop:
                self.posPrefOL()
            else:
                self.posPref()
            if self.rectangle:
                self.speed()
            if opts.plotTrx:
                if opts.ol:
                    self.plotTrx()
                else:
                    self.plotYOverTime()
            if opts.ol:
                self.bySyncBucket2(True)
        if opts.move:
            self.distance()
        if opts.hm:
            self.calcHm()

        if opts.delayCheckMult is not None:
            self.delayCheck()

        self.clean_up_boundary_contact_data(verbose=False)
        if getattr(self.opts, "memory_saver", False):
            self.apply_memory_saver()
        if opts.timeit:
            proc_time = timeit.default_timer() - start_t
            print("va proc time:", proc_time)
            per_va_processing_times.append(proc_time)

    def __repr__(self):
        cls_name = self.__class__.__name__
        return f"{cls_name}(fn={getattr(self,'fn',None)}, f={getattr(self,'f',None)})"

    # set option defaults depending on protocol
    def setOptionDefaults(self):
        if hasattr(self.opts, "_dfltsSet"):
            return
        self.opts._dfltsSet = True
        if self.opts.numBuckets is None:
            self.opts.numBuckets = 1 if self.choice else 12
        if self.opts.piBucketLenMin is None:
            self.opts.piBucketLenMin = 10 if self.choice else 2

    def clean_up_boundary_contact_data(self, *, verbose: bool = False):
        """
        Remove heavy per-frame / per-event data that are no longer needed.
        If verbose=True, print a human-readable report of everything removed.
        """

        # ─────────────────────────────────────────────────────────────
        # 1.  Keys that can be safely discarded
        # ─────────────────────────────────────────────────────────────
        boundary_related_keys = (
            "dist_to_boundary",
            "ellipse_and_boundary_pts",
            "bounds",
            "original_boundary_contact",
            "interpolated_boundary_contact",
            "boundary_contact",
            "near_contact",
            "boundary_contact_regions",
            "near_contact_regions",
            "boundary_touch_by_direction",
            "contact_start_idxs",
            "near_contact_start_idxs",
            "closest_boundary_indices",
            # new since circular-contact analysis
            "training_ranges",
            "circle_radius_px",
            "circle_centre_px",
        )

        turn_related_keys = (
            "turning",
            "turning_indices",
            "near_turning",
            "near_turning_indices",
            "rejection_reasons",
            "total_vel_angle_deltas",
            "frames_to_skip",
        )

        # ─────────────────────────────────────────────────────────────
        # 2.  Helpers
        # ─────────────────────────────────────────────────────────────
        def _prune(
            stats_dict: dict, delete_turn: bool, path: str, log: collections.defaultdict
        ):
            """
            Remove keys from ONE leaf dict; update log if verbose.
            """
            for k in boundary_related_keys:
                if k in stats_dict:
                    if verbose:
                        log[path][k] = sys.getsizeof(stats_dict[k])
                    stats_dict.pop(k)

            if delete_turn:
                for k in turn_related_keys:
                    if k in stats_dict:
                        if verbose:
                            log[path][k] = sys.getsizeof(stats_dict[k])
                        stats_dict.pop(k)

        # where we accumulate bytes removed when verbose
        removal_log = collections.defaultdict(dict)

        keep_wall_regions_for_polar = bool(
            getattr(self.opts, "btw_rwd_polar_exclude_wall_contact", False)
        )

        keep_wall_regions_for_btw_rwd_com_mag = bool(
            getattr(self.opts, "btw_rwd_com_mag_hist", False)
            and getattr(self.opts, "com_exclude_wall_contact", False)
        )

        keep_wall_regions_for_btw_rwd_dist = bool(
            getattr(self.opts, "btw_rwd_dist_hist", False)
            and getattr(self.opts, "btw_rwd_dist_exclude_wall_contact", False)
        )

        keep_wall_regions_for_btw_rwd_tortuosity = bool(
            (
                getattr(self.opts, "btw_rwd_tortuosity_hist", False)
                and getattr(
                    self.opts, "btw_rwd_tortuosity_exclude_wall_contact", False
                )
            )
            or (
                getattr(self.opts, "btw_rwd_tortuosity_box", False)
                and getattr(
                    self.opts, "btw_rwd_tortuosity_box_exclude_wall_contact", False
                )
            )
            or (
                (
                    getattr(self.opts, "btw_rwd_tortuosity_mean_swarm", False)
                    or getattr(
                        self.opts, "btw_rwd_tortuosity_mean_swarm_export", None
                    )
                )
                and getattr(
                    self.opts,
                    "btw_rwd_tortuosity_mean_swarm_exclude_wall_contact",
                    False,
                )
            )
            or bool(getattr(self.opts, "btw_rwd_tortuosity_wall_scatter_export", None))
        )

        keep_wall_regions_for_btw_rwd_conditioned_com = bool(
            getattr(self.opts, "btw_rwd_conditioned_com", False)
            and getattr(self.opts, "com_exclude_wall_contact", False)
        )

        keep_wall_regions_for_btw_rwd_conditioned_disttrav = bool(
            getattr(self.opts, "btw_rwd_conditioned_disttrav", False)
            and (
                getattr(
                    self.opts,
                    "btw_rwd_conditioned_disttrav_exclude_wall_contact",
                    False,
                )
                or getattr(self.opts, "com_exclude_wall_contact", False)
            )
        )

        keep_wall_regions_for_rrd = bool(
            getattr(self.opts, "reward_return_distance", False)
            and getattr(self.opts, "rrd_exclude_wall_contact", False)
        )

        keep_wall_regions_for_between_reward_maxdist = bool(
            getattr(self.opts, "export_between_reward_maxdist_sli_bundle", False)
            and getattr(
                self.opts, "between_reward_maxdist_exclude_wall_contact", False
            )
        )

        keep_wall_regions_for_excursion_bin_exports = bool(
            (
                getattr(self.opts, "export_return_prob_excursion_bin_sli_bundle", None)
                and getattr(
                    self.opts,
                    "return_prob_excursion_bin_exclude_wall_contact",
                    False,
                )
            )
            or (
                (
                    getattr(
                        self.opts,
                        "export_return_leg_tortuosity_excursion_bin_sli_bundle",
                        None,
                    )
                    or getattr(
                        self.opts,
                        "export_return_leg_tortuosity_excursion_bin_examples",
                        None,
                    )
                )
                and (
                    getattr(
                        self.opts,
                        "return_leg_tortuosity_excursion_bin_exclude_wall_contact",
                        False,
                    )
                    or getattr(
                        self.opts,
                        "return_leg_tortuosity_excursion_bin_exclude_wall_contact_frames",
                        False,
                    )
                    or getattr(
                        self.opts,
                        "return_leg_tortuosity_excursion_bin_return_start_mode",
                        "global_max",
                    )
                    == "post_last_wall_max"
                )
            )
            or (
                getattr(self.opts, "export_turnback_excursion_bin_sli_bundle", None)
                and getattr(
                    self.opts,
                    "turnback_excursion_bin_exclude_wall_contact",
                    False,
                )
            )
            or (
                getattr(
                    self.opts,
                    "export_turnback_home_vector_alignment_sli_bundle",
                    None
                )
                and getattr(
                    self.opts,
                    "turnback_home_vector_alignment_exclude_wall_contact",
                    False
                )
            )
            or (
                getattr(self.opts, "export_turn_home_vector_alignment_sli_bundle", None)
                and getattr(
                    self.opts, "turn_home_vector_alignment_turn_filter", "all"
                )
                == "exclude_wall_contact"
            )
        )

        keep_wall_regions_for_post_wall_departure_tortuosity = bool(
            getattr(
                self.opts,
                "export_post_wall_departure_tortuosity_sli_bundle",
                None,
            )
            or getattr(
                self.opts,
                "export_post_wall_departure_tortuosity_examples",
                None,
            )
        )

        keep_wall_regions_for_return_prob_outer_radius = bool(
            getattr(self.opts, "export_return_prob_outer_radius_sli_bundle", None)
            and getattr(
                self.opts,
                "return_prob_outer_radius_exclude_wall_contact",
                False,
            )
        )

        keep_wall_regions_for_wall_contacts_per_reward_interval_total = bool(
            getattr(
                self.opts, "wall_contacts_per_reward_interval_total_bars", False
            )
            or getattr(
                self.opts, "wall_contacts_per_reward_interval_total_export", None
            )
            or getattr(
                self.opts,
                "wall_contacts_per_reward_interval_total_episodes_csv",
                None,
            )
        )

        keep_wall_regions_for_behavior_states = bool(
            getattr(self.opts, "behavior_state_analysis", False)
            and getattr(self.opts, "behavior_state_detector", "haberkern")
            == "schmitt_butterworth"
        )

        keep_wall_regions = (
            keep_wall_regions_for_polar
            or keep_wall_regions_for_btw_rwd_com_mag
            or keep_wall_regions_for_btw_rwd_dist
            or keep_wall_regions_for_btw_rwd_tortuosity
            or keep_wall_regions_for_btw_rwd_conditioned_com
            or keep_wall_regions_for_btw_rwd_conditioned_disttrav
            or keep_wall_regions_for_rrd
            or keep_wall_regions_for_between_reward_maxdist
            or keep_wall_regions_for_excursion_bin_exports
            or keep_wall_regions_for_post_wall_departure_tortuosity
            or keep_wall_regions_for_return_prob_outer_radius
            or keep_wall_regions_for_wall_contacts_per_reward_interval_total
            or keep_wall_regions_for_behavior_states
        )

        # ─────────────────────────────────────────────────────────────
        # 3.  Walk through every trajectory
        # ─────────────────────────────────────────────────────────────
        for trj_idx, trj in enumerate(self.trx):
            if not hasattr(trj, "boundary_event_stats"):
                continue

            for boundary_tp, orient_dict in trj.boundary_event_stats.items():

                # honour “export raw events” flags (e.g.  --wall_eg)
                if getattr(self.opts, f"{boundary_tp}_eg", None):
                    continue

                for boundary_orientation, ep_dict in orient_dict.items():
                    for ellipse_ref_pt, leaf in ep_dict.items():

                        # Decide whether turn-specific keys should be removed
                        delete_turn_here = False
                        if self.opts.turn:
                            for turn_boundary in self.opts.turn:
                                if (
                                    boundary_tp == turn_boundary
                                    and boundary_orientation
                                    == WALL_ORIENTATION_FOR_TURN[turn_boundary]
                                ):
                                    delete_turn_here = True
                                    break

                        path = (
                            f"fly{trj_idx}.{boundary_tp}"
                            f".{boundary_orientation}.{ellipse_ref_pt}"
                        )

                        # ─── normal branches (wall / boundary / agarose …) ───
                        if boundary_tp != "circle":
                            # If requested, preserve boundary_contact_regions only for wall/all/edge
                            if (
                                keep_wall_regions
                                and boundary_tp == "wall"
                                and boundary_orientation == "all"
                                and ellipse_ref_pt == "edge"
                            ):
                                # prune everything except boundary_contact_regions
                                saved = None
                                if "boundary_contact_regions" in leaf:
                                    saved = leaf["boundary_contact_regions"]
                                _prune(leaf, delete_turn_here, path, removal_log)
                                if saved is not None:
                                    leaf["boundary_contact_regions"] = saved
                            else:
                                _prune(leaf, delete_turn_here, path, removal_log)
                            continue

                        # ─── circle branch: one more level for each radius ───
                        for r_mm, stats in leaf.items():  # stats is per-radius dict
                            # Circular turn-probability analysis stores its compact
                            # output in va.turn_prob_by_distance, so the per-radius
                            # turning arrays and event metadata are dead weight once
                            # this VideoAnalysis instance reaches cleanup.
                            delete_turn_circle = delete_turn_here or boundary_tp == "circle"
                            _prune(
                                stats,
                                delete_turn_circle,
                                f"{path}.r{r_mm}",
                                removal_log,
                            )

        # ─────────────────────────────────────────────────────────────
        # 4.  Remove large-turn debug attributes on VideoAnalysis
        # ─────────────────────────────────────────────────────────────
        if hasattr(self, "lg_turn_exit_events"):
            if verbose:
                removal_log["VideoAnalysis.lg_turn_exit_events"]["__attr__"] = (
                    sys.getsizeof(self.lg_turn_exit_events)
                )
            del self.lg_turn_exit_events

        if hasattr(self, "lg_turn_rejection_reasons"):
            if verbose:
                removal_log["VideoAnalysis.lg_turn_rejection_reasons"]["__attr__"] = (
                    sys.getsizeof(self.lg_turn_rejection_reasons)
                )
            del self.lg_turn_rejection_reasons

        if hasattr(self, "lg_turn_exit_metrics"):
            if verbose:
                removal_log["VideoAnalysis.lg_turn_exit_metrics"]["__attr__"] = (
                    sys.getsizeof(self.lg_turn_exit_metrics)
                )
            del self.lg_turn_exit_metrics

        # ─────────────────────────────────────────────────────────────
        # 5.  Optional GC kick & verbose summary
        # ─────────────────────────────────────────────────────────────
        gc.collect()

        if verbose and removal_log:
            total_bytes = 0
            print("\n✂  Clean-up report:")
            for scope, kv in removal_log.items():
                freed = sum(kv.values())
                total_bytes += freed
                print(f"  • {scope}: removed {len(kv)} keys, ~{freed/1e6:.2f} MB")
                for k, sz in kv.items():
                    print(f"      – {k:<24} {sz/1e6:.3f} MB")
            print(f"  → TOTAL freed ≈ {total_bytes/1e6:.2f} MB\n")

    def memory_saver_can_slim_trajectories(self) -> bool:
        """
        Return True only for runs where post-analysis is known to need compact
        summaries rather than full trajectory/frame access.
        """
        risky_opts = (
            "plotTrx",
            "plotThm",
            "plotThmNorm",
            "hm",
            "circleTrx",
            "showTrackIssues",
            "turn_eg",
            "wall_eg",
            "agarose_eg",
            "bnd_ct_plots",
            "btw_rwd_polar",
            "btw_rwd_conditioned_com",
            "btw_rwd_conditioned_disttrav",
            "btw_rwd_com_mag_hist",
            "btw_rwd_dist_hist",
            "btw_rwd_tortuosity_hist",
            "btw_rwd_tortuosity_box",
            "btw_rwd_tortuosity_mean_swarm",
            "btw_rwd_tortuosity_wall_scatter_export",
            "btw_rwd_hexbin",
            "reward_return_distance",
            "return_prob_seg_plots",
            "btw_rwd_shortest_tail_examples",
            "first_n_reward_diagnostics",
            "first_n_reward_sli_comparison",
            "exit_events_csv",
            "agarose_dual_circle_debug_csv",
            "agarose_dual_circle_debug_images_dir",
            "export_wall_contacts_per_sync_bkt_npz",
            "export_wall_contacts_per_reward_interval_npz",
            "wall_contacts_per_reward_interval_total_bars",
            "wall_contacts_per_reward_interval_total_export",
            "wall_contacts_per_reward_interval_total_episodes_csv",
            "export_learner_metric_table",
        )
        if any(bool(getattr(self.opts, name, False)) for name in risky_opts):
            return False
        return True

    def slim_trajectories_for_memory_saver(self):
        """
        Replace full Trajectory instances with tiny summary stubs once all
        per-VA computations that require raw trajectories are complete.
        """
        slimmed = []
        for trj in self.trx:
            slim_trj = SlimTrajectory(
                f=trj.f,
                opts=trj.opts,
                _bad=trj.bad(),
                outside_durations=getattr(trj, "outside_durations", None),
            )
            # Preserve lightweight contact-threshold scalars that are read from
            # va.trx[0] during post-analysis figure annotation.
            for attr_name, attr_value in vars(trj).items():
                if (
                    "_event_" in attr_name
                    and "_dist_threshold_" in attr_name
                    and np.isscalar(attr_value)
                ):
                    setattr(slim_trj, attr_name, attr_value)
            slimmed.append(slim_trj)
        self.trx = slimmed

    def release_nonessential_video_resources(self):
        """
        Drop heavyweight raw/video state that is not needed for summary-style
        post-analysis and CSV/plot aggregation.
        """
        if hasattr(self, "cap") and self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        for attr in ("frame", "bg", "dt", "trxRw", "olimg"):
            if hasattr(self, attr):
                setattr(self, attr, None)

    def apply_memory_saver(self):
        """
        Opt-in best-effort memory reduction for large runs.
        """
        self.release_nonessential_video_resources()
        if self.memory_saver_can_slim_trajectories():
            self.slim_trajectories_for_memory_saver()
        gc.collect()

    # returns whether analysis was skipped
    def skipped(self):
        return self._skipped

    # writes images with some calculated rewards
    def calcRewardsImgs(self):
        for trx in self.trx:
            trx.calcRewardsImg()

    # note: called for non-skipped analysis only
    def _analysisImage(self):
        if self.fn != self.currFn:
            VideoAnalysis.currFn = self.fn
            img = self.aimg = VideoAnalysis.currAImg = self.frame.copy()
        else:
            img, self.aimg = self.currAImg, None
        for t in self.trns:
            t.annotate(img, ctrl=None, verbose=VBA)

    # extractChamber() extracts the experimental fly's chamber floor plus the
    #  given border from the given frame
    def _createExtractChamber(self):
        (xm, ym), (xM, yM) = self.ct.floor(self.xf, f=self.ef)
        bw = {CT.regular: 0, CT.htl: 15, CT.large: 35, CT.large2: 39}[self.ct]

        def exCh(frame, borderw=bw):
            return util.subimage(
                frame, (xm - borderw, ym - borderw), (xM + borderw, yM + borderw)
            )

        self.extractChamber = exCh

    def _loadData(self, fn):
        """
        Loads video data and initializes trajectory and training session information.

        This method performs several key initializations for video analysis:
        - Opens the video file and retrieves its frame rate and the initial frame.
        - Checks the cache for pre-loaded data (such as trajectory and experimental data)
          associated with the video file to avoid redundant loading. If not found in cache,
          it loads and caches this data.
        - Extracts and processes trajectory raw data and experimental protocol information,
          setting up various attributes such as the number of frames, experimental flies,
          chamber type, and specific protocol parameters (e.g., circle or open loop).
        - Determines the type of experimental protocol (regular, circle, open loop) and
          initializes `Training` instances for each training session defined in the protocol.
        - Calculates and sets up frame indices for reward events and, if applicable, off events
          for open-loop protocols.
        - Prints video analysis initialization information, including video length, frame rate,
          and chamber type, as well as prepares a report on the training sessions.

        Parameters:
        - fn (str): The filename of the video to be analyzed.

        This method heavily relies on utility functions from the `util` module for data loading
        and processing, demonstrating tight integration with custom modules for handling
        video and experimental data.

        Raises:
        - AssertionError: If any consistency checks fail (e.g., unexpected number of experimental
          flies based on protocol information).
        - Various custom exceptions for specific error conditions (e.g., out-of-range fly numbers),
          handled by utility functions.

        Note:
        This method is designed to be called once during the initialization of a `VideoAnalysis`
        instance, setting the stage for further detailed analysis of video and trajectory data.
        """
        self.cap = util.videoCapture(fn)
        self.fps, self.fn = util.frameRate(self.cap), fn
        self.frame, self.bg = util.readFrame(self.cap, 0), None

        self.dt, self.trxRw, self.tracking_selection = load_tracking_data(
            fn,
            util.replaceCheck(AVI_X, ".data", fn),
            util.replaceCheck(AVI_X, ".trx", fn),
            self.opts,
            self.fileCache,
            util.unpickle,
        )
        print("[tracking] " + json.dumps(self.tracking_selection, sort_keys=True))
        x, proto = self.trxRw["x"], self.dt["protocol"]
        nfls, self.nf = len(x), len(x[0])
        self.ct = CT.get(nfls, LGC2)
        self.fns, self.info = (proto[k] for k in ("frameNums", "info"))
        multEx = isinstance(self.fns, list)
        nef = self.nef = sum(bool(d) for d in self.fns) if multEx else 1
        self.noyc, self.ef, self.isyc = nfls == nef, self.f or 0, False
        assert self.noyc or nef == int(nfls / 2)
        ef2yc = self.ef2yc = proto.get("ef2yc", {})
        oor, err = self.ef >= nfls, None
        if oor or not ef2yc and self.ef >= nef:
            err = "fly number %d out of range (only %s)" % (
                self.ef,
                util.nItems(
                    nfls if oor else nef, ("" if oor else "experimental ") + "fly"
                ),
            )
            self.isyc = not oor
        elif ef2yc and self.ef not in ef2yc:
            err = "fly number %d not among experimental flies (%s)" % (
                self.ef,
                util.commaAndJoin(list(ef2yc.keys())),
            )
            self.isyc = True
        if err:
            if self.opts.allowYC and self.isyc:
                return
            error(err)
        yTop, yBottom = (
            (proto["lines"][k] for k in ("yTop", "yBottom"))
            if "lines" in proto
            else (None, None)
        )
        if self.f is None:
            if multEx:
                error(
                    "more than one experimental fly and no fly numbers; use "
                    + "-v with : or -f"
                )
            assert self.ct == CT.regular
        elif multEx:
            self.fns, self.info = self.fns[self.ef], self.info[self.ef]
            if yTop:
                yTop, yBottom = yTop[self.ef], yBottom[self.ef]
        area, self.pt = "area" in proto, proto.get("pt")
        self.xf = Xformer(proto.get("tm"), self.ct, self.frame, proto.get("fy", False))
        self.circle = area or self.pt == "circle"
        self.openLoop = self.pt == "openLoop"
        self.rectangle = self.pt == "rectangle"
        self.trns = []
        tms = list(zip(self.fns["startTrain"], self.fns["startPost"] + [self.nf]))
        if len(self.fns["startTrain"]) == 0 or not "startPre" in self.fns:
            print(
                "warning: no indices found for training and/or pre-training. Skipping analysis."
            )
            self._skipped = True
            return
        first_training = 1 if getattr(self.opts, "skipFT", False) else 0
        if first_training and (
            len(tms) <= first_training
            or len(self.fns["startPre"]) <= first_training
        ):
            error("--skpFT requires a second training and a second pre-training start")
        self.startPre = self.fns["startPre"][first_training]
        # note: some older experiments used 'startPre' more than once
        retained_tms = tms[first_training:]
        if self.circle:
            r = proto["area" if area else "circle"]["r"]
            rl = self.info.get("r", [])
            if len(rl) == len(tms):
                r = rl[first_training:]
            elif len(rl) == len(retained_tms):
                r = rl
            else:
                assert all(r1 == r for r1 in rl)
            cPos = self.info["cPos"]
            # Prestimulation protocols may omit geometry for the skipped session.
            if len(cPos) == len(tms):
                cPos = cPos[first_training:]
            if len(cPos) != len(retained_tms):
                error("circle positions must match all trainings or retained trainings")
        if self.openLoop:
            self.alt = proto.get("alt", True)
        for i, (st, spst) in enumerate(retained_tms):
            if self.circle:
                trn = Training(
                    i + 1,
                    st,
                    spst,
                    self,
                    self.opts,
                    circle=(cPos[i], r if np.isscalar(r) else r[i]),
                )
            else:
                trn = Training(
                    i + 1,
                    st,
                    spst,
                    self,
                    opts=self.opts,
                    ytb=None if yTop is None else (yTop, yBottom),
                )
            self.trns.append(trn)
        # frame indexes of rewards
        on = [self.fns[k] for k in self.fns if self._ON_KEY.match(k)]
        self.on = np.sort(np.concatenate(on)) if on else np.array([])
        if self.openLoop:
            self.off = np.array(self.fns["v0"])
            assert np.array_equal(self.off, np.sort(self.off))

        print(
            "  video length: %s, frame rate: %s fps, chamber type: %s"
            % (
                frame2hm(self.nf, self.fps),
                util.formatFloat(self.fps, 1),
                self.ct,
            )
        )
        print("  (pre: %s)" % frame2hm(self.trns[0].start - self.startPre, self.fps))
        Training.processReport(self.trns, self.on, self.nf, self.opts)
        self.choice = all(t.tp is t.TP.choice for t in self.trns) and not self.ct in (
            CT.large,
            CT.large2,
        )
        # note: also used for "choice type" open-loop protocols
        self._createExtractChamber()

    def _initSlots(self):
        """
        Initializes attributes used as save slots for derived results (e.g., area under curve for different analysis types)
        """
        self.saved_auc = {}

    def _initTrx(self):
        """
        Initializes trajectory objects for the video analysis.

        This method processes raw trajectory data to create `Trajectory` objects, encapsulating
        movement data for tracked objects in the video. The process includes:
        - Initialization of an empty list for storing `Trajectory` objects.
        - Extraction of position (x, y), width (w), height (h), and orientation (theta) data
          from raw trajectory data.
        - Creation of `Trajectory` objects for each set of data, incorporating relevant options
          and timestamps.

        The method facilitates subsequent analyses by organizing and storing positional and
        geometrical data for tracked objects. Trajectories are indexed from 0 for identification
        purposes.

        Note:
        The method assumes that raw trajectory data (`self.trxRw`) has been loaded and is accessible
        within the instance.
        """
        print("\nprocessing trajectories...")
        self.trx, ts = [], self.trxRw.get("ts")
        hybrid_behavior = getattr(self.opts, "tracking_hybrid_behavior", False)
        needs_ellipse_trajectories = hybrid_behavior and any(
            getattr(self.opts, option, False)
            for option in ("wall", "agarose", "boundary", "turn", "turn_prob_by_dist")
        )
        if needs_ellipse_trajectories:
            self._ellipse_trajectories = []
        self.trxf = (
            (self.ef,)
            if self.noyc
            else (self.ef, self.ef2yc[self.ef] if self.ef2yc else self.ef + self.nef)
        )
        for f in self.trxf:
            x, y, w, h, theta = (
                np.array(self.trxRw[xy][f], dtype=np.float64)
                for xy in ("x", "y", "w", "h", "theta")
            )
            role = len(self.trx)
            restored = np.isfinite(self.trxRw["backup_x"][f]) if hybrid_behavior else None
            if restored is not None and restored.any():
                bx, by = (self.trxRw[k][f] for k in ("backup_x", "backup_y"))
                self.trx.append(Trajectory(
                    (np.where(restored, bx, x), np.where(restored, by, y)),
                    self.opts, (w.copy(), h.copy(), theta.copy()), role, va=self, ts=ts,
                    separate_theta_gaps=True,
                ))
                if needs_ellipse_trajectories:
                    self._ellipse_trajectories.append(Trajectory(
                        (x, y), self.opts, (w, h, theta), role, va=self, ts=ts,
                        geometry_only=True,
                    ))
                continue
            traj = Trajectory((x, y), self.opts, (w, h, theta), role, va=self, ts=ts)
            self.trx.append(traj)
            if needs_ellipse_trajectories:
                self._ellipse_trajectories.append(traj)
            elif not hybrid_behavior and "backup_x" in self.trxRw:
                traj.set_wall_contact_distance_centers(
                    *(self.trxRw[k][f] for k in ("x", "y", "backup_x", "backup_y"))
                )

    def _rewards_per_distance(self, silent=False):
        if not silent:
            print("\nrewards per distance traveled [m⁻¹]")
        self.rwdsPerDist = []
        exp_trj = self.trx[0]
        ctrl_trj = self.trx[1] if len(self.trx) > 1 else None
        num_displayed_buckets = 0

        def _row(trj: Trajectory, trn: Training):
            """Safe fetch of one training row"""
            nonlocal num_displayed_buckets
            df = self._numRewardsMsg(True, silent=True)
            fi_start, n_buckets, _ = self._syncBucket(trn, df)
            nan_row = [np.nan] * n_buckets
            row = []

            if trj is None or fi_start is None or getattr(trj, "_bad", True):
                return nan_row

            fi = fi_start
            la = min(trn.stop, int(trn.start + n_buckets * df))
            fiRi = util.none2val(self._idxSync(self._trainingRewardSync(), trn, fi, la), la)
            n_calc = self._countOnByBucket(
                fi, la, df, calc=True, ctrl=False, f=trj.f, fiCount=fiRi
            )

            while fi + df < la:
                i = len(row)

                # get distance traveled in meters
                dist_trav_meters = (
                    trj.distTrav(fi, fi + df)
                    / (self.xf.fctr * self.ct.pxPerMmFloor())
                    / 1000
                )

                row.append(rewards_per_distance(n_calc[i], dist_trav_meters))

                fi += df

            num_displayed_buckets = max(num_displayed_buckets, len(row))
            row.extend([np.nan] * (n_buckets - len(row)))
            return row

        for trn in self.trns:
            if not silent:
                print(trn.name())
            rows = (_row(exp_trj, trn), _row(ctrl_trj, trn))
            if not silent:
                for i, row in enumerate(rows):
                    self._printBucketVals(
                        row[:num_displayed_buckets], i, flyDesc(i), prec=2
                    )
            self.rwdsPerDist.extend(rows)

    def _rewards_per_minute_by_sync_bucket(self, silent=False):
        if not silent:
            print("\nrewards per minute by sync bucket")
        self.rwdsPerMinBySyncBucket = []
        exp_trj = self.trx[0]
        ctrl_trj = self.trx[1] if len(self.trx) > 1 else None
        num_displayed_buckets = 0

        def _row(trj: Trajectory, trn: Training):
            """Safe fetch of one training row."""
            nonlocal num_displayed_buckets
            df = self._numRewardsMsg(True, silent=True)
            fi_start, n_buckets, _ = self._syncBucket(trn, df)
            nan_row = [np.nan] * n_buckets
            row = []

            if trj is None or fi_start is None or getattr(trj, "_bad", True):
                return nan_row

            fi = fi_start
            la = min(trn.stop, int(trn.start + n_buckets * df))
            fiRi = util.none2val(self._idxSync(self._trainingRewardSync(), trn, fi, la), la)
            n_calc = self._countOnByBucket(
                fi, la, df, calc=True, ctrl=False, f=trj.f, fiCount=fiRi
            )
            bucket_minutes = float(self._f2min(df))
            if not np.isfinite(bucket_minutes) or bucket_minutes <= 0:
                return nan_row

            while fi + df < la:
                i = len(row)

                if self.is_excluded_pair(trj.f, trn.n - 1, i):
                    row.append(np.nan)
                    fi += df
                    continue

                row.append(n_calc[i] / bucket_minutes)
                fi += df

            num_displayed_buckets = max(num_displayed_buckets, len(row))
            row.extend([np.nan] * (n_buckets - len(row)))
            return row

        for trn in self.trns:
            if not silent:
                print(trn.name())
            rows = (_row(exp_trj, trn), _row(ctrl_trj, trn))
            if not silent:
                for i, row in enumerate(rows):
                    self._printBucketVals(
                        row[:num_displayed_buckets], i, flyDesc(i), prec=2
                    )
            self.rwdsPerMinBySyncBucket.extend(rows)

    def _aggregate_slide_circle_metrics(self):
        """Collate slide-circle %-in metrics from every Trajectory."""
        if not self.opts.prefCircleSlideRad:
            return

        self.slidePctConc = []
        self.slidePctShift = []

        exp_trj = self.trx[0]  # experimental
        ctrl_trj = self.trx[1] if len(self.trx) > 1 else None

        # helper ---------------------------------------------------------
        def _row(trj, lbl, trn):
            """Safe fetch of one training row; NaNs if anything is missing."""
            # how many buckets does this training *expect*
            df = self._numRewardsMsg(True, silent=True)
            _, n_buckets, _ = self._syncBucket(trn, df)
            nan_row = [np.nan] * n_buckets

            if (
                trj is None
                or getattr(trj, "_bad", True)
                or not hasattr(trj, "pctInC_SB")
                or lbl not in trj.pctInC_SB
                or len(trj.pctInC_SB[lbl]) <= trn.n - 1
            ):
                return nan_row

            row = trj.pctInC_SB[lbl][trn.n - 1]
            # pad / trim to the expected length just in case
            if len(row) < n_buckets:
                row = row + [np.nan] * (n_buckets - len(row))
            elif len(row) > n_buckets:
                row = row[:n_buckets]
            return row

        # ---------------------------------------------------------------

        for trn in self.trns:
            # concentric
            self.slidePctConc.append(
                (
                    _row(exp_trj, "slideConc", trn),
                    _row(ctrl_trj, "slideConc", trn),
                )
            )
            # shifted
            self.slidePctShift.append(
                (
                    _row(exp_trj, "slideShift", trn),
                    _row(ctrl_trj, "slideShift", trn),
                )
            )

    # note file
    # * overrides, e.g., suspicious jump exclusion
    # * e.g., "e0,i2": exclude fly 0, include fly 2
    # * fly numbering is yoked control-independent (e.g., fly 0 is experimental
    #  fly for regular chamber)
    _EI_NUM = re.compile(r"^(e|i)(\d+)$")

    def _readNoteFile(self, fn):
        nfn = util.replaceCheck(AVI_X, "__note.txt", fn)
        note = util.readFile(nfn)
        if note is not None:
            print("\nreading %s:" % util.basename(nfn))
            note, ov = note.strip(), False
            note = note.decode()
            for ps in note.split(","):
                mo = self._EI_NUM.match(ps)
                try:
                    excl, f1 = mo.group(1) == "e", int(mo.group(2))
                except:
                    error('cannot parse "%s"' % note)
                if f1 in self.trxf:
                    f = self.trxf.index(f1)
                    if self.trx[f].bad() != excl:
                        self.trx[f].bad(excl)
                        print(
                            "  %scluding %s fly" % ("ex" if excl else "in", flyDesc(f))
                        )
                        ov = True
            if not ov:
                print("  no override")

    # - - -

    def render_annotated_frame(
        self,
        frame_idx: int,
        *,
        trx_idx: int = 0,
        crop: bool = True,
        crop_radius_px: int | None = None,
        include_training_annotation: bool = True,
        include_text_overlay: bool = False,
    ):
        """
        Return an annotated (optionally cropped) frame for a given index.

        - No UI, no cv2.imshow.
        - Uses the same annotation logic as _playAnnotatedVideo().
        """
        # 1) Read raw frame
        raw_frm = util.readFrame(self.cap, int(frame_idx))
        frm = np.array(raw_frm)

        # 2) Training annotation (circles/lines)
        t = Training.get(self.trns, int(frame_idx))
        cpr = None
        # annotate mutates frm in-place; cpr is optional (cx, cy, r) metadata for text overlay
        if include_training_annotation and t:
            cpr = t.annotate(frm)

        # 3) Fly annotation
        # Choose the trajectory to annotate (CSV provides trx_idx)
        if trx_idx < 0 or trx_idx >= len(self.trx):
            trx_idx = 0
        trx = self.trx[trx_idx]

        fly_color = COL_Y
        trx.annotate(frm, int(frame_idx), self._DLT, fly_color)

        if include_text_overlay:
            self.trx[0].annotateTxt(frm, int(frame_idx), "td", cpr)

        # 4) Crop around fly
        if not crop:
            return frm

        # Determine crop center.
        cx, cy = int(trx.x[frame_idx]), int(trx.y[frame_idx])

        if crop_radius_px is None:
            # reasonable default: ~10mm radius in pixels
            px_per_mm = self.ct.pxPerMmFloor()
            if px_per_mm:
                crop_radius_px = int(round(10.0 * px_per_mm))
            else:
                crop_radius_px = 80

        h, w = frm.shape[:2]
        r = int(crop_radius_px)
        x0, x1 = max(0, cx - r), min(w, cx + r)
        y0, y1 = max(0, cy - r), min(h, cy + r)

        # If crop hits boundary, pad to keep consistent tile sizes
        tile = frm[y0:y1, x0:x1]
        out_h, out_w = 2 * r, 2 * r
        if tile.shape[0] != out_h or tile.shape[1] != out_w:
            padded = np.zeros((out_h, out_w, tile.shape[2]), dtype=tile.dtype)
            py0 = max(0, r - cy)
            px0 = max(0, r - cx)
            padded[py0 : py0 + tile.shape[0], px0 : px0 + tile.shape[1]] = tile
            tile = padded

        return tile

    def _writeAnnotatedVideo(self):
        """
        Writes an annotated version of the original video with visual markers or annotations
        corresponding to the analyzed trajectories and events.

        This method creates a new video file that includes the original video content with
        additional annotations (such as trajectories, events, or specific markers) overlaid on each
        frame. The annotations are applied based on the analysis conducted by the `Training` objects
        associated with this video analysis instance. The steps involved are:
        - Determines the output filename by appending "__ann.avi" to the original video filename.
        - Initializes a video writer object using OpenCV, configured to match the original video's
          frame rate and size, and to output in the MJPG format.
        - Iterates through each frame of the original video:
          - Retrieves the current frame.
          - Checks if there is a `Training` object associated with the current frame index and,
            if so, calls its `annotate` method to apply annotations to the frame.
          - Writes the annotated frame to the output video file.
        - Releases the video writer object once all frames have been processed and annotated.

        The method assumes that the original video file has been successfully opened and that
        `Training` objects with annotation capabilities have been properly initialized and are
        available in `self.trns`.

        Note:
        The output video provides a visual representation of the analysis results, making it easier
        to review and understand the movements and behaviors identified during the analysis. This
        can be particularly useful for presentations, further analysis, or verification of the
        automated analysis results.
        """
        ofn = util.replaceCheck(AVI_X, "__ann.avi", self.fn)
        print("\nwriting annotated video %s..." % util.basename(ofn))
        out = cv2.VideoWriter(
            ofn, util.cvFourcc("MJPG"), self.fps, util.imgSize(self.frame), isColor=True
        )
        i = 0
        util.setPosFrame(self.cap, i)
        while True:
            ret, frm = self.cap.read()
            if not ret:
                break
            t = Training.get(self.trns, i)
            if t:
                t.annotate(frm)
            out.write(frm)
            i += 1
        out.release()

    def analyzeOutsideCirclePeriods(self):
        print(
            "\nmean duration of periods spent outside circle (concentric w/ reward circle)"
        )
        for trj in self.trx:
            trj._calcOutsideCirclePeriods()

    def _maybe_plot_rrd_segments(self, opts) -> None:
        """
        Optional debug/inspection plot: reward-return segments in a chosen (trn, bucket).

        Expects opts:
        - rrd_seg_plots (bool)
        - rrd_seg_trn (int, 1-based)
        - rrd_seg_bkt (int, 1-based)
        - rrd_seg_num (int)
        - rrd_seg_seed (int|None)
        - rrd_seg_include_failures (bool)
        """
        if not (
            getattr(opts, "rrd_seg_plots", False)
            and getattr(opts, "rrd_seg_trn", None) is not None
            and getattr(opts, "rrd_seg_bkt", None) is not None
        ):
            return

        trn_index = int(opts.rrd_seg_trn) - 1
        bucket_index = int(opts.rrd_seg_bkt) - 1
        num_examples = int(getattr(opts, "rrd_seg_num", 1) or 1)
        seed = getattr(opts, "rrd_seg_seed", None)
        include_failures = bool(getattr(opts, "rrd_seg_include_failures", False))

        # Use the same parameter defaults as analyzeRewardReturnDistance()
        return_delta_mm = float(getattr(opts, "rrd_return_delta_mm", 6.0) or 6.0)
        reward_delta_mm = float(getattr(opts, "rrd_reward_delta_mm", 0.0) or 0.0)
        min_inside_return_frames = int(
            getattr(opts, "rrd_min_inside_return_frames", 1) or 1
        )
        border_width_mm = float(getattr(opts, "rrd_border_width_mm", 0.1) or 0.1)
        exclude_wall_contact = bool(getattr(opts, "rrd_exclude_wall_contact", False))

        for trj in self.trx:
            if self._bad(trj.f):
                continue

            plotter = EventChainPlotter(
                trj,
                self,
                y_bounds=None,
                image_format=opts.imageFormat,
            )

            try:
                role_idx = self.flies.index(trj.f)
            except Exception:
                role_idx = 0

            plotter.plot_reward_return_chain(
                trn_index=trn_index,
                bucket_index=bucket_index,
                return_delta_mm=return_delta_mm,
                reward_delta_mm=reward_delta_mm,
                min_inside_return_frames=min_inside_return_frames,
                border_width_mm=border_width_mm,
                exclude_wall_contact=exclude_wall_contact,
                seed=seed,
                image_format=opts.imageFormat,
                role_idx=role_idx,
                num_examples=num_examples,
                include_failures=include_failures,
            )

    def _maybe_plot_return_prob_segments(self, opts) -> None:
        """
        Optional debug/inspection plot: return-probability trajectory segments in a
        chosen (trn, bucket) at a fixed outer radius.

        Expects opts:
        - return_prob_seg_plots (bool)
        - return_prob_seg_trn (int, 1-based)
        - return_prob_seg_bkt (int, 1-based)
        - return_prob_seg_outer_delta_mm (float)
        - return_prob_seg_num (int)
        - return_prob_seg_seed (int|None)
        - return_prob_seg_include_failures (bool)
        """
        if not (
            getattr(opts, "return_prob_seg_plots", False)
            and getattr(opts, "return_prob_seg_trn", None) is not None
            and getattr(opts, "return_prob_seg_bkt", None) is not None
        ):
            return

        trn_index = int(opts.return_prob_seg_trn) - 1
        bucket_index = int(opts.return_prob_seg_bkt) - 1
        outer_radius_mm = getattr(opts, "return_prob_seg_outer_radius_mm", None)
        outer_delta_mm = getattr(opts, "return_prob_seg_outer_delta_mm", None)
        if outer_radius_mm is not None:
            outer_radius_mm = float(outer_radius_mm)
        elif outer_delta_mm is None:
            outer_delta_mm = 6.0
        if outer_delta_mm is not None:
            outer_delta_mm = float(outer_delta_mm)
        num_examples = int(getattr(opts, "return_prob_seg_num", 1) or 1)
        seed = getattr(opts, "return_prob_seg_seed", None)
        include_failures = bool(
            getattr(opts, "return_prob_seg_include_failures", False)
        )
        reward_radius_mm = getattr(opts, "return_prob_reward_radius_mm", None)
        reward_delta_mm = getattr(opts, "return_prob_reward_delta_mm", None)
        if reward_radius_mm is not None:
            reward_radius_mm = float(reward_radius_mm)
        elif reward_delta_mm is None:
            reward_delta_mm = 0.0
        if reward_delta_mm is not None:
            reward_delta_mm = float(reward_delta_mm)
        border_width_mm = float(
            getattr(opts, "return_prob_border_width_mm", 0.1) or 0.1
        )

        for trj in self.trx:
            if self._bad(trj.f):
                continue

            plotter = EventChainPlotter(
                trj,
                self,
                y_bounds=None,
                image_format=opts.imageFormat,
            )

            try:
                role_idx = self.flies.index(trj.f)
            except Exception:
                role_idx = 0

            plotter.plot_return_prob_chain(
                trn_index=trn_index,
                bucket_index=bucket_index,
                outer_delta_mm=outer_delta_mm,
                outer_radius_mm=outer_radius_mm,
                reward_delta_mm=reward_delta_mm,
                reward_radius_mm=reward_radius_mm,
                border_width_mm=border_width_mm,
                seed=seed,
                image_format=opts.imageFormat,
                role_idx=role_idx,
                num_examples=num_examples,
                include_failures=include_failures,
            )

    def analyzeRewardReturnDistance(
        self, return_delta_mm: float | None = None, reward_delta_mm: float | None = None
    ):
        """
        Reward Return Distance (RRD) metric around reward circle, aggregated by sync bucket.

        For each sync bucket, we compute (per training, fly, sync bucket):
          - entry_count: number of return-circle entry episodes whose start frame falls in the bucket
          - success_count: number of those that reach reward before leaving return circle
                           without touching the wall first
          - success_rate: success_count / entry_count (NaN where entry_count == 0)
          - dist_mean_mm: mean path distance traveled from return-entry to reward_entry over successes
          - dist_median_mm: median distance over successes (optional but handy)
        """
        # Only meaningful when reward circles exist
        if not getattr(self, "circle", False):
            return

        # options / defaults
        if return_delta_mm is None:
            return_delta_mm = float(
                getattr(self.opts, "rrd_return_delta_mm", 6.0) or 6.0
            )
        if reward_delta_mm is None:
            reward_delta_mm = float(
                getattr(self.opts, "rrd_reward_delta_mm", 0.0) or 0.0
            )

        min_inside_return_frames = int(
            getattr(self.opts, "rrd_min_inside_return_frames", 1) or 1
        )
        border_width_mm = float(getattr(self.opts, "rrd_border_width_mm", 0.1) or 0.1)
        exclude_wall_contact = bool(
            getattr(self.opts, "rrd_exclude_wall_contact", False)
        )
        debug = bool(getattr(self.opts, "rrd_debug", False))

        debug_pause_over_mm = getattr(self.opts, "rrd_debug_pause_over_mm", None)
        debug_pause_over_mm = (
            None
            if debug_pause_over_mm in (None, "", False)
            else float(debug_pause_over_mm)
        )

        debug_pause_mode = (
            str(getattr(self.opts, "rrd_debug_pause_mode", "input") or "input")
            .strip()
            .lower()
        )

        sync_ranges = getattr(self, "sync_bucket_ranges", None)
        if sync_ranges is None:
            raise RuntimeError(
                "sync_bucket_ranges is not defined. "
                "Make sure bySyncBucket() has been called before "
                "analyzeRewardReturnDistance()."
            )

        df = self._numRewardsMsg(True, silent=True)
        try:
            _, target_nb, _ = self._syncBucket(self.trns[0], df)
        except Exception:
            target_nb = 0

        n_trn = len(sync_ranges)
        n_flies = len(self.trx)

        px_per_mm = self.xf.fctr * self.ct.pxPerMmFloor()
        if px_per_mm <= 0:
            raise RuntimeError("[rrd] px_per_mm must be > 0")

        if target_nb == 0:
            self.reward_return_distance = {
                "entry_count": np.zeros((n_trn, n_flies, 0), dtype=int),
                "success_count": np.zeros((n_trn, n_flies, 0), dtype=int),
                "success_rate": np.zeros((n_trn, n_flies, 0), dtype=float),
                "dist_mean_mm": np.zeros((n_trn, n_flies, 0), dtype=float),
                "dist_median_mm": np.zeros((n_trn, n_flies, 0), dtype=float),
            }
            self.rrdMeanDistByBktMm = []
            return

        entry_count = np.zeros((n_trn, n_flies, target_nb), dtype=int)
        success_count = np.zeros((n_trn, n_flies, target_nb), dtype=int)
        dist_sum_mm = np.zeros((n_trn, n_flies, target_nb), dtype=float)

        # For median, we need per-bin lists. Keep it local and build arrays at end.
        # Shape: [t][f][b] -> list[float]
        dist_lists_mm: list[list[list[list[float]]]] = [
            [[[] for _ in range(target_nb)] for _ in range(n_flies)]
            for _ in range(n_trn)
        ]

        warned_missing_wc = False

        for t_idx, bucket_ranges in enumerate(sync_ranges):
            if not bucket_ranges:
                continue
            if t_idx >= len(self.trns):
                continue

            trn = self.trns[t_idx]
            if trn is None or not trn.isCircle():
                continue

            for fi, trj in enumerate(self.trx):
                if getattr(trj, "_bad", False):
                    continue

                wall_regions = None
                if exclude_wall_contact:
                    try:
                        wall_regions = trj.boundary_event_stats["wall"]["all"][
                            "edge"
                        ].get("boundary_contact_regions", None)
                    except Exception:
                        wall_regions = None
                        if not warned_missing_wc:
                            print(
                                "[rrd] warning: --rrd-exclude-wall-contact was set, but "
                                "wall boundary_contact_regions were not available for at "
                                "least one trajectory. Proceeding without wall exclusion "
                                "for those cases."
                            )
                            warned_missing_wc = True

                episodes = trj.reward_return_distance_episodes_for_training(
                    trn=trn,
                    return_delta_mm=return_delta_mm,
                    reward_delta_mm=reward_delta_mm,
                    min_inside_return_frames=min_inside_return_frames,
                    border_width_mm=border_width_mm,
                    exclude_wall_contact=exclude_wall_contact,
                    wall_contact_regions=wall_regions,
                    debug=debug,
                    debug_pause_over_mm=debug_pause_over_mm,
                    debug_pause_mode=debug_pause_mode,
                )
                if not episodes:
                    continue

                for ep in episodes:
                    start = int(ep["start"])
                    # bin by start frame into this training's sync buckets
                    b_idx_hit = None
                    for b_idx, (sb_start, sb_stop) in enumerate(bucket_ranges):
                        if sb_start <= start < sb_stop:
                            b_idx_hit = b_idx
                            break
                    if b_idx_hit is None or b_idx_hit >= target_nb:
                        continue

                    entry_count[t_idx, fi, b_idx_hit] += 1

                    # "kept success" means we have a distance value (i.e., success and,
                    # if enabled, not wall-dropped)
                    dist_px = ep.get("dist", None)
                    if dist_px is None:
                        continue

                    dist_mm = float(dist_px) / float(px_per_mm)

                    success_count[t_idx, fi, b_idx_hit] += 1
                    dist_sum_mm[t_idx, fi, b_idx_hit] += dist_mm
                    dist_lists_mm[t_idx][fi][b_idx_hit].append(dist_mm)

        success_rate = np.full_like(entry_count, np.nan, dtype=float)
        np.divide(success_count, entry_count, out=success_rate, where=(entry_count > 0))

        dist_mean_mm = np.full_like(dist_sum_mm, np.nan, dtype=float)
        np.divide(
            dist_sum_mm, success_count, out=dist_mean_mm, where=(success_count > 0)
        )

        dist_median_mm = np.full_like(dist_sum_mm, np.nan, dtype=float)
        for t_idx in range(n_trn):
            for fi in range(n_flies):
                for b_idx in range(target_nb):
                    vals = dist_lists_mm[t_idx][fi][b_idx]
                    if vals:
                        dist_median_mm[t_idx, fi, b_idx] = float(np.median(vals))

        self.reward_return_distance = {
            "entry_count": entry_count,
            "success_count": success_count,
            "success_rate": success_rate,
            "dist_mean_mm": dist_mean_mm,
            "dist_median_mm": dist_median_mm,
        }

        # Build per-training dict rows like syncMedDist/syncCOMMag:
        #   [{"exp": [...], "ctrl": [...]}, ...]
        rrd_rows = []
        has_ctrl = n_flies > 1

        for t_idx in range(n_trn):
            trn_row = {}
            trn_row["exp"] = list(
                self.reward_return_distance["dist_mean_mm"][t_idx, 0, :]
            )
            if has_ctrl:
                trn_row["ctrl"] = list(
                    self.reward_return_distance["dist_mean_mm"][t_idx, 1, :]
                )
            rrd_rows.append(trn_row)
        self.rrdMeanDistByBktMm = rrd_rows

    def analyzeRewardTurnbackDualCircle(
        self,
        inner_delta_mm: float | None = None,
        outer_delta_mm: float | None = None,
        inner_radius_mm: float | None = None,
        outer_radius_mm: float | None = None,
    ):
        """
        Dual-circle 'turn-back' metric around reward circle, aggregated by sync bucket.

        For each sync bucket, we compute:
            ratio[t, f, b] =
                (# episodes for fly f fully contained in bucket b that
                 re-enter the inner circle before ever leaving the outer circle)
                /
                (# all such fully contained episodes with an
                 observed outcome)

        Episode definition (per training):
          - Start: first frame after an in_inner True -> False transition (exit inner).
          - End: first frame of either:
              * re-enter inner (success), or
              * leave outer (failure).

        Episodes that reach training end before either outcome occurs are right-censored
        and excluded from both numerator and denominator.

        Results are stored in:
            self.reward_turnback_dual_circle_counts = {
                "turnback": np.ndarray,  # shape (n_trn, n_flies, n_sb)
                "total":    np.ndarray,  # same shape
                "ratio":    np.ndarray,  # float, NaN where total == 0
            }
        """
        # Only meaningful when reward circles exist
        if not getattr(self, "circle", False):
            return

        # options / defaults. Prefer center-distance radii; keep legacy deltas
        # as a compatibility fallback.
        if inner_radius_mm is None:
            raw_inner_radius = getattr(self.opts, "turnback_inner_radius_mm", None)
            inner_radius_mm = (
                None if raw_inner_radius is None else float(raw_inner_radius)
            )
        if outer_radius_mm is None:
            raw_outer_radius = getattr(self.opts, "turnback_outer_radius_mm", None)
            outer_radius_mm = (
                None if raw_outer_radius is None else float(raw_outer_radius)
            )
        if inner_delta_mm is None:
            raw_inner_delta = getattr(self.opts, "turnback_inner_delta_mm", None)
            inner_delta_mm = None if raw_inner_delta is None else float(raw_inner_delta)
        if outer_delta_mm is None:
            raw_outer_delta = getattr(self.opts, "turnback_outer_delta_mm", None)
            outer_delta_mm = None if raw_outer_delta is None else float(raw_outer_delta)

        border_width_mm = float(
            getattr(self.opts, "turnback_border_width_mm", 0.1) or 0.1
        )
        radius_offset_px = float(
            getattr(self.opts, "turnback_inner_radius_offset_px", 0.0) or 0.0
        )
        debug = bool(getattr(self.opts, "turnback_dual_circle_debug", False))
        min_total = min_episode_count_for_type(
            self.opts, EPISODE_TYPE_INNER_EXIT_REENTRY
        )

        sync_ranges = getattr(self, "sync_bucket_ranges", None)
        if sync_ranges is None:
            raise RuntimeError(
                "sync_bucket_ranges is not defined. "
                "Make sure bySyncBucket() has been called before "
                "analyzeRewardTurnbackDualCircle()."
            )

        n_trn = len(sync_ranges)
        n_flies = len(self.trx)
        max_nb = max((len(br) for br in sync_ranges), default=0)

        if max_nb == 0:
            self.reward_turnback_dual_circle_counts = {
                "turnback": np.zeros((n_trn, n_flies, 0), dtype=int),
                "total": np.zeros((n_trn, n_flies, 0), dtype=int),
                "ratio": np.zeros((n_trn, n_flies, 0), dtype=float),
            }
            return

        turn_counts = np.zeros((n_trn, n_flies, max_nb), dtype=int)
        total_counts = np.zeros((n_trn, n_flies, max_nb), dtype=int)

        for t_idx, bucket_ranges in enumerate(sync_ranges):
            if not bucket_ranges:
                continue
            if t_idx >= len(self.trns):
                continue

            trn = self.trns[t_idx]
            if trn is None or not trn.isCircle():
                continue

            # Per-fly episode detection for this training, then bin by sync bucket
            for fi, trj in enumerate(self.trx):
                if getattr(trj, "_bad", False):
                    continue

                episodes = trj.reward_turnback_dual_circle_episodes_for_training(
                    trn=trn,
                    inner_delta_mm=inner_delta_mm,
                    outer_delta_mm=outer_delta_mm,
                    inner_radius_mm=inner_radius_mm,
                    outer_radius_mm=outer_radius_mm,
                    border_width_mm=border_width_mm,
                    debug=debug,
                    radius_offset_px=radius_offset_px,
                )
                if not episodes:
                    continue

                for ep in episodes:
                    turns_back = bool(ep.get("turns_back", False))

                    # Count an episode only when its complete [start, stop)
                    # span lies inside one sync bucket.
                    for b_idx, (sb_start, sb_stop) in enumerate(bucket_ranges):
                        if episode_within_window(ep, sb_start, sb_stop):
                            total_counts[t_idx, fi, b_idx] += 1
                            if turns_back:
                                turn_counts[t_idx, fi, b_idx] += 1
                            break
        ratio = np.full_like(turn_counts, np.nan, dtype=float)
        np.divide(turn_counts, total_counts, out=ratio, where=(total_counts > 0))
        if min_total > 0:
            ratio[total_counts < min_total] = np.nan

        self.reward_turnback_dual_circle_counts = {
            "turnback": turn_counts,
            "total": total_counts,
            "ratio": ratio,
        }

    def analyzeAgaroseDualCircleAvoidance(
        self,
        delta_mm=None,
        *,
        center_rotation_deg=0.0,
        result_prefix="agarose",
        farthest_from_reward_only=None,
        wall_facing_entry_only=None,
        inner_radius_offset_mm=None,
        wall_facing_reference=None,
        exclude_reward_facing_arc_entries=None,
        boundary_policy=None,
    ):
        """
        Compute agarose-avoidance metric based on dual concentric circles around
        agarose wells, aggregated by sync bucket.

        For each sync bucket, we compute:
            ratio[t, f, b] =
                (# outer-circle episodes for fly f whose entry frame falls in bucket b
                 and that never enter the inner circle)
                 /
                (# all such episodes whose entry frame falls in bucket b)

        Ratios are reported as NaN when the denominator is below the configured
        outer entry/re-exit episode threshold.

        Results are stored in ``<result_prefix>_dual_circle_counts``.  With the
        default prefix this is:
            self.agarose_dual_circle_counts = {
                "avoid":  np.ndarray,  # shape (n_trn, n_flies, n_sb)
                "total":  np.ndarray,  # same shape
                "ratio":  np.ndarray,  # same shape, NaN where total == 0
            }
        """
        # Only defined for large chambers
        if self.ct not in (CT.large, CT.large2):
            return

        # Allow override but fall back to an option or default
        if delta_mm is None:
            delta_mm = getattr(self.opts, "agarose_outer_delta_mm", 0.5)
        if farthest_from_reward_only is None:
            farthest_from_reward_only = bool(
                getattr(self.opts, "agarose_farthest_from_reward_only", False)
            )
        if wall_facing_entry_only is None:
            wall_facing_entry_only = bool(
                getattr(self.opts, "agarose_wall_facing_entry_only", False)
            )
        if inner_radius_offset_mm is None:
            inner_radius_offset_mm = float(
                getattr(self.opts, "agarose_inner_radius_offset_mm", 0.0)
            )
        inner_radius_offset_mm = float(inner_radius_offset_mm)
        delta_mm = float(delta_mm)
        if boundary_policy is None:
            boundary_policy = getattr(
                self.opts,
                "agarose_dual_circle_boundary_policy",
                AGAROSE_BOUNDARY_POLICY_HYSTERETIC,
            )
        boundary_policy = normalize_agarose_boundary_policy(boundary_policy)
        if not np.isfinite(inner_radius_offset_mm) or inner_radius_offset_mm < 0:
            raise ValueError(
                "inner_radius_offset_mm must be finite and nonnegative"
            )
        if not np.isfinite(delta_mm) or delta_mm <= inner_radius_offset_mm:
            raise ValueError(
                "agarose_outer_delta_mm must be finite and greater than "
                "agarose_inner_radius_offset_mm"
            )
        if wall_facing_reference is None:
            wall_facing_reference = str(
                getattr(self.opts, "agarose_wall_facing_reference", "arena")
            )
        if wall_facing_reference not in ("arena", "reward"):
            raise ValueError(
                "wall_facing_reference must be either 'arena' or 'reward'"
            )
        if exclude_reward_facing_arc_entries is None:
            exclude_reward_facing_arc_entries = bool(
                getattr(
                    self.opts,
                    "agarose_exclude_reward_facing_arc_entries",
                    False,
                )
            )
        if wall_facing_entry_only and exclude_reward_facing_arc_entries:
            raise ValueError(
                "the wall-facing semicircle and reward-facing arc entry filters "
                "cannot be enabled together"
            )
        counts_attr = f"{result_prefix}_dual_circle_counts"
        pre_counts_attr = f"{result_prefix}_dual_circle_pre_counts"
        training_pre_counts_attr = f"{result_prefix}_dual_circle_training_pre_counts"
        geometry_attr = f"{result_prefix}_dual_circle_geometry"
        min_total = min_episode_count_for_type(
            self.opts, EPISODE_TYPE_OUTER_ENTRY_REEXIT
        )

        sync_ranges = getattr(self, "sync_bucket_ranges", None)
        if sync_ranges is None:
            raise RuntimeError(
                "sync_bucket_ranges is not defined. "
                "Make sure bySyncBucket() has been called before "
                "analyzeAgaroseDualCircleAvoidance()."
            )
        n_trn = len(sync_ranges)
        n_flies = len(self.trx)
        max_nb = max((len(br) for br in sync_ranges), default=0)

        if max_nb == 0:
            per_fly_episodes = [[] for _ in range(n_flies)]
            per_fly_allowed_labels = [None for _ in range(n_flies)]
            for fi, trj in enumerate(self.trx):
                if getattr(trj, "_bad", False):
                    continue
                trj.calc_agarose_dual_circle_episodes(
                    delta_mm=delta_mm,
                    center_rotation_deg=center_rotation_deg,
                    inner_radius_offset_mm=inner_radius_offset_mm,
                    boundary_policy=boundary_policy,
                )
                per_fly_episodes[fi] = getattr(trj, "agarose_dual_circle_episodes", [])
                if farthest_from_reward_only:
                    per_fly_allowed_labels[fi] = (
                        self._agaroseFarthestRewardSiteLabels(trj, fi)
                    )
            setattr(self, counts_attr, {
                "avoid": np.zeros((n_trn, n_flies, 0), dtype=int),
                "total": np.zeros((n_trn, n_flies, 0), dtype=int),
                "ratio": np.zeros((n_trn, n_flies, 0), dtype=float),
            })
            setattr(
                self,
                pre_counts_attr,
                self._calcAgaroseDualCirclePreCounts(
                    per_fly_episodes,
                    per_fly_allowed_labels,
                    wall_facing_entry_only=wall_facing_entry_only,
                    wall_facing_reference=wall_facing_reference,
                    exclude_reward_facing_arc_entries=(
                        exclude_reward_facing_arc_entries
                    ),
                ),
            )
            setattr(
                self,
                training_pre_counts_attr,
                self._calcAgaroseDualCircleTrainingPreCounts(
                    per_fly_episodes,
                    per_fly_allowed_labels,
                    wall_facing_entry_only=wall_facing_entry_only,
                    wall_facing_reference=wall_facing_reference,
                    exclude_reward_facing_arc_entries=(
                        exclude_reward_facing_arc_entries
                    ),
                ),
            )
            setattr(self, geometry_attr, {
                "center_rotation_deg": float(center_rotation_deg),
                "outer_delta_mm": float(delta_mm),
                "inner_radius_offset_mm": float(inner_radius_offset_mm),
                "boundary_policy": boundary_policy,
                "farthest_from_reward_only": bool(farthest_from_reward_only),
                "wall_facing_entry_only": bool(wall_facing_entry_only),
                "wall_facing_reference": wall_facing_reference,
                "exclude_reward_facing_arc_entries": bool(
                    exclude_reward_facing_arc_entries
                ),
            })
            return

        avoid_counts = np.zeros((n_trn, n_flies, max_nb), dtype=int)
        total_counts = np.zeros((n_trn, n_flies, max_nb), dtype=int)
        per_fly_episodes = [[] for _ in range(n_flies)]
        per_fly_allowed_labels = [None for _ in range(n_flies)]

        # 1) Per-fly episode detection
        for fi, trj in enumerate(self.trx):
            if getattr(trj, "_bad", False):
                continue
            trj.calc_agarose_dual_circle_episodes(
                delta_mm=delta_mm,
                center_rotation_deg=center_rotation_deg,
                inner_radius_offset_mm=inner_radius_offset_mm,
                boundary_policy=boundary_policy,
            )

            episodes = getattr(trj, "agarose_dual_circle_episodes", [])
            per_fly_episodes[fi] = episodes
            if farthest_from_reward_only:
                per_fly_allowed_labels[fi] = self._agaroseFarthestRewardSiteLabels(
                    trj, fi
                )
            if not episodes:
                continue

            # 2) Assign episodes to training + sync buckets
            for ep in episodes:
                entry = ep["start"]  # use first frame of the episode
                avoids_inner = ep["avoids_inner"]

                t_idx, b_idx = self._agaroseDualCircleSyncAssignment(entry)
                if t_idx is None:
                    continue
                if not self._agaroseEpisodeUsesAllowedSite(
                    ep,
                    per_fly_allowed_labels[fi],
                    t_idx,
                    wall_facing_entry_only=wall_facing_entry_only,
                    wall_facing_entry=self._agaroseEpisodeWallFacingEntry(
                        ep,
                        trj,
                        fi,
                        t_idx,
                        reference=wall_facing_reference,
                    )[1],
                    exclude_reward_facing_arc_entries=(
                        exclude_reward_facing_arc_entries
                    ),
                    reward_arc_entry_kept=self._agaroseEpisodeRewardArcEntry(
                        ep, trj, fi, t_idx
                    )["kept"]
                    if exclude_reward_facing_arc_entries
                    else None,
                ):
                    continue
                total_counts[t_idx, fi, b_idx] += 1
                if avoids_inner:
                    avoid_counts[t_idx, fi, b_idx] += 1

        # 3) Compute ratios with safe division
        ratio = np.full_like(avoid_counts, np.nan, dtype=float)
        np.divide(avoid_counts, total_counts, out=ratio, where=(total_counts > 0))
        if min_total > 0:
            ratio[total_counts < min_total] = np.nan

        setattr(self, counts_attr, {
            "avoid": avoid_counts,
            "total": total_counts,
            "ratio": ratio,
        })
        setattr(
            self,
            pre_counts_attr,
            self._calcAgaroseDualCirclePreCounts(
                per_fly_episodes,
                per_fly_allowed_labels,
                wall_facing_entry_only=wall_facing_entry_only,
                wall_facing_reference=wall_facing_reference,
                exclude_reward_facing_arc_entries=(
                    exclude_reward_facing_arc_entries
                ),
            ),
        )
        setattr(
            self,
            training_pre_counts_attr,
            self._calcAgaroseDualCircleTrainingPreCounts(
                per_fly_episodes,
                per_fly_allowed_labels,
                wall_facing_entry_only=wall_facing_entry_only,
                wall_facing_reference=wall_facing_reference,
                exclude_reward_facing_arc_entries=(
                    exclude_reward_facing_arc_entries
                ),
            ),
        )
        setattr(self, geometry_attr, {
            "center_rotation_deg": float(center_rotation_deg),
            "outer_delta_mm": float(delta_mm),
            "inner_radius_offset_mm": float(inner_radius_offset_mm),
            "boundary_policy": boundary_policy,
            "farthest_from_reward_only": bool(farthest_from_reward_only),
            "wall_facing_entry_only": bool(wall_facing_entry_only),
            "wall_facing_reference": wall_facing_reference,
            "exclude_reward_facing_arc_entries": bool(
                exclude_reward_facing_arc_entries
            ),
        })
        if self._agaroseDualCircleDebugRequested():
            setattr(
                self,
                f"{result_prefix}_dual_circle_debug_rows",
                self._buildAgaroseDualCircleDebugRows(
                    per_fly_episodes,
                    delta_mm=delta_mm,
                    center_rotation_deg=center_rotation_deg,
                    geometry=(
                        "physical_agarose"
                        if result_prefix == "agarose"
                        else "virtual_control"
                    ),
                    per_fly_allowed_labels=per_fly_allowed_labels,
                    wall_facing_entry_only=wall_facing_entry_only,
                    wall_facing_reference=wall_facing_reference,
                    inner_radius_offset_mm=inner_radius_offset_mm,
                    exclude_reward_facing_arc_entries=(
                        exclude_reward_facing_arc_entries
                    ),
                ),
            )

    def analyzeAgaroseRewardMatchedVirtualControl(self, delta_mm=None):
        """Compute the sitewise analytical reward-matched virtual control."""
        if self.ct not in (CT.large, CT.large2):
            return
        if any(
            bool(getattr(self.opts, option, False))
            for option in (
                "agarose_farthest_from_reward_only",
                "agarose_wall_facing_entry_only",
                "agarose_exclude_reward_facing_arc_entries",
            )
        ):
            raise ValueError(
                "reward-analytical agarose virtual control does not yet support "
                "the farthest-site or entry-arc subset filters"
            )
        if delta_mm is None:
            delta_mm = float(getattr(self.opts, "agarose_outer_delta_mm", 0.5))
        inner_offset_mm = float(
            getattr(self.opts, "agarose_inner_radius_offset_mm", 0.0)
        )
        buffer_mm = float(
            getattr(self.opts, "agarose_reward_audit_buffer_mm", 1.0)
        )
        max_outside_fraction = float(
            getattr(
                self.opts, "agarose_reward_audit_max_outside_area_frac", 0.25
            )
        )
        seed = int(getattr(self.opts, "agarose_reward_control_seed", 101))
        sync_ranges = getattr(self, "sync_bucket_ranges", None)
        if sync_ranges is None:
            raise RuntimeError(
                "sync_bucket_ranges is not defined. Make sure bySyncBucket() "
                "has been called before the agarose virtual control."
            )
        n_trn = len(sync_ranges)
        n_flies = len(self.trx)
        max_nb = max((len(ranges) for ranges in sync_ranges), default=0)
        avoid = np.zeros((n_trn, n_flies, max_nb), dtype=int)
        total = np.zeros((n_trn, n_flies, max_nb), dtype=int)
        training_pre_avoid = np.zeros((n_trn, n_flies), dtype=int)
        training_pre_total = np.zeros((n_trn, n_flies), dtype=int)
        global_pre_avoid = np.zeros(n_flies, dtype=int)
        global_pre_total = np.zeros(n_flies, dtype=int)
        training_pre_windows = self._agaroseDualCircleTrainingPreWindows()
        global_pre_window = self._agaroseDualCircleGlobalPreWindow()
        selections = [[None for _ in range(n_flies)] for _ in range(n_trn)]
        all_episodes = [[] for _ in range(n_flies)]

        for fi, trj in enumerate(self.trx):
            if getattr(trj, "_bad", False):
                continue
            transform_fly = self.trxf[fi]
            nominal_radius_px, physical_centers = self.ct.arenaWells(
                self.xf, transform_fly
            )
            nominal_radius_px = float(nominal_radius_px)
            physical_centers = tuple(
                (float(center[0]), float(center[1])) for center in physical_centers
            )
            px_per_mm = float(self.ct.pxPerMmFloor() * self.xf.fctr)
            outer_radius_px = nominal_radius_px + float(delta_mm) * px_per_mm
            floor_tl, floor_br = list(self.ct.floor(self.xf, f=transform_fly))
            floor_bounds = (
                float(floor_tl[0]),
                float(floor_tl[1]),
                float(floor_br[0]),
                float(floor_br[1]),
            )

            for t_idx, trn in enumerate(self.trns[:n_trn]):
                reward_circles = trn.circles(fi)
                if not reward_circles:
                    continue
                reward_center = tuple(float(value) for value in reward_circles[0][:2])
                candidates_by_site = []
                for site_idx in range(len(physical_centers)):
                    rows = audit_site_candidates(
                        physical_centers=physical_centers,
                        physical_site_index=site_idx,
                        reward_center=reward_center,
                        floor_bounds=floor_bounds,
                        nominal_radius_px=nominal_radius_px,
                        outer_radius_px=outer_radius_px,
                        px_per_mm=px_per_mm,
                        agarose_buffer_mm=buffer_mm,
                        max_outside_area_fraction=max_outside_fraction,
                        candidate_method="analytical",
                    )
                    candidates_by_site.append(
                        [row for row in rows if row["passes_primary_geometry"]]
                    )
                selected = select_maximin_complete_draw(
                    candidates_by_site, outer_radius_px, seed=seed
                )
                if selected is None:
                    continue
                selections[t_idx][fi] = selected

                bucket_ranges = sync_ranges[t_idx]
                pre_window = (
                    training_pre_windows[t_idx]
                    if t_idx < len(training_pre_windows)
                    else None
                )
                starts = [start for start, _stop in bucket_ranges]
                if pre_window is not None:
                    starts.append(pre_window[0])
                if not starts:
                    continue
                detection_start = max(0, min(starts) - 1)
                detection_stop = min(
                    len(trj.x),
                    int(getattr(trn, "postStop", getattr(trn, "stop", len(trj.x)))),
                )
                if detection_start >= detection_stop:
                    continue

                for site_idx, row in selected.items():
                    center = (
                        float(row["candidate_x_px"]),
                        float(row["candidate_y_px"]),
                    )
                    trj.calc_agarose_dual_circle_episodes(
                        delta_mm=delta_mm,
                        inner_radius_offset_mm=inner_offset_mm,
                        centers_override=(center,),
                        site_labels=(f"virtual_site{site_idx + 1}",),
                        frame_range=(detection_start, detection_stop),
                        boundary_policy=normalize_agarose_boundary_policy(
                            getattr(
                                self.opts,
                                "agarose_dual_circle_boundary_policy",
                                AGAROSE_BOUNDARY_POLICY_HYSTERETIC,
                            )
                        ),
                    )
                    episodes = list(
                        getattr(trj, "agarose_dual_circle_episodes", [])
                    )
                    for episode in episodes:
                        episode["training_idx"] = int(t_idx)
                        episode["virtual_source_site"] = int(site_idx) + 1
                        episode["virtual_candidate_angle_deg"] = float(
                            row["angle_deg"]
                        )
                        episode["virtual_min_agarose_gap_mm"] = float(
                            row["min_physical_agarose_gap_mm"]
                        )
                    all_episodes[fi].extend(episodes)

                    for episode in episodes:
                        entry = int(episode["start"])
                        for b_idx, (bucket_start, bucket_stop) in enumerate(
                            bucket_ranges
                        ):
                            if bucket_start <= entry < bucket_stop:
                                total[t_idx, fi, b_idx] += 1
                                if episode["avoids_inner"]:
                                    avoid[t_idx, fi, b_idx] += 1
                                break
                        if pre_window is not None and pre_window[0] <= entry < pre_window[1]:
                            training_pre_total[t_idx, fi] += 1
                            if episode["avoids_inner"]:
                                training_pre_avoid[t_idx, fi] += 1
                        if (
                            t_idx == 0
                            and global_pre_window is not None
                            and global_pre_window[0] <= entry < global_pre_window[1]
                        ):
                            global_pre_total[fi] += 1
                            if episode["avoids_inner"]:
                                global_pre_avoid[fi] += 1

        min_total = min_episode_count_for_type(
            self.opts, EPISODE_TYPE_OUTER_ENTRY_REEXIT
        )

        def ratios(numerator, denominator):
            result = np.full(denominator.shape, np.nan, dtype=float)
            np.divide(numerator, denominator, out=result, where=denominator > 0)
            if min_total > 0:
                result[denominator < min_total] = np.nan
            return result

        self.agarose_virtual_dual_circle_counts = {
            "avoid": avoid,
            "total": total,
            "ratio": ratios(avoid, total),
        }
        global_start = np.nan if global_pre_window is None else global_pre_window[0]
        global_stop = np.nan if global_pre_window is None else global_pre_window[1]
        self.agarose_virtual_dual_circle_pre_counts = {
            "avoid": global_pre_avoid,
            "total": global_pre_total,
            "ratio": ratios(global_pre_avoid, global_pre_total),
            "start_frame": np.asarray(global_start, dtype=float),
            "stop_frame": np.asarray(global_stop, dtype=float),
            "window_min": np.asarray(
                np.nan
                if global_pre_window is None
                else self._f2min(global_stop - global_start),
                dtype=float,
            ),
        }
        pre_starts = np.asarray(
            [np.nan if window is None else window[0] for window in training_pre_windows],
            dtype=float,
        )
        pre_stops = np.asarray(
            [np.nan if window is None else window[1] for window in training_pre_windows],
            dtype=float,
        )
        self.agarose_virtual_dual_circle_training_pre_counts = {
            "avoid": training_pre_avoid,
            "total": training_pre_total,
            "ratio": ratios(training_pre_avoid, training_pre_total),
            "start_frame": pre_starts,
            "stop_frame": pre_stops,
            "window_min": np.asarray(
                [
                    np.nan if window is None else self._f2min(window[1] - window[0])
                    for window in training_pre_windows
                ],
                dtype=float,
            ),
        }
        self.agarose_virtual_dual_circle_geometry = {
            "method": "reward_analytical_maximin",
            "outer_delta_mm": float(delta_mm),
            "inner_radius_offset_mm": inner_offset_mm,
            "boundary_policy": normalize_agarose_boundary_policy(
                getattr(
                    self.opts,
                    "agarose_dual_circle_boundary_policy",
                    AGAROSE_BOUNDARY_POLICY_HYSTERETIC,
                )
            ),
            "agarose_buffer_mm": buffer_mm,
            "max_outside_area_fraction": max_outside_fraction,
            "seed": seed,
            "selections": selections,
        }
        self.agarose_virtual_dual_circle_episodes = all_episodes

    def _agaroseDualCircleDebugRequested(self):
        return bool(
            getattr(self.opts, "agarose_dual_circle_debug_csv", None)
            or getattr(self.opts, "agarose_dual_circle_debug_images_dir", None)
        )

    def _agaroseFarthestRewardSiteLabels(self, trj, fi, tie_tolerance_mm=0.25):
        """Return the farthest-site label set for each training of one fly."""
        geometry = getattr(trj, "agarose_dual_circle_geometry", {})
        centers = np.asarray(geometry.get("centers_px", ()), dtype=float)
        if centers.ndim != 2 or centers.shape[1:] != (2,) or centers.shape[0] == 0:
            return [set() for _ in self.trns]
        rotation = float(geometry.get("center_rotation_deg", 0.0))
        label_prefix = "well" if rotation % 360.0 == 0 else "virtual_site"
        tolerance_px = float(tie_tolerance_mm) * (
            self.ct.pxPerMmFloor() * self.xf.fctr
        )
        labels_by_training = []
        for trn in self.trns:
            reward_circles = trn.circles(fi)
            if not reward_circles:
                labels_by_training.append(set())
                continue
            reward_center = np.asarray(reward_circles[0][:2], dtype=float)
            distances = np.linalg.norm(centers - reward_center, axis=1)
            max_distance = float(np.max(distances))
            selected = np.flatnonzero(distances >= max_distance - tolerance_px)
            labels_by_training.append(
                {f"{label_prefix}{int(idx) + 1}" for idx in selected}
            )
        return labels_by_training

    def _agaroseEpisodeWallFacingEntry(
        self, ep, trj, fi, training_idx, *, reference="arena"
    ):
        """Return the entry alignment and outward-half classification."""
        if reference == "arena":
            alignment = float(ep.get("entry_wall_alignment", np.nan))
            return alignment, bool(ep.get("wall_facing_entry", False))
        if reference != "reward":
            raise ValueError("reference must be either 'arena' or 'reward'")
        if training_idx < 0 or training_idx >= len(self.trns):
            return np.nan, False

        reward_circles = self.trns[training_idx].circles(fi)
        if not reward_circles:
            return np.nan, False
        reference_center = np.asarray(reward_circles[0][:2], dtype=float)
        entry_point = np.asarray(ep.get("entry_point", (np.nan, np.nan)), dtype=float)
        geometry = getattr(trj, "agarose_dual_circle_geometry", {})
        centers = np.asarray(geometry.get("centers_px", ()), dtype=float)
        if (
            entry_point.shape != (2,)
            or not np.all(np.isfinite(entry_point))
            or not np.all(np.isfinite(reference_center))
            or centers.ndim != 2
            or centers.shape[1:] != (2,)
        ):
            return np.nan, False

        rotation = float(geometry.get("center_rotation_deg", 0.0))
        label_prefix = "well" if rotation % 360.0 == 0 else "virtual_site"
        center_by_label = {
            f"{label_prefix}{idx + 1}": center
            for idx, center in enumerate(centers)
        }
        alignments = []
        for label in ep.get("start_well_labels", ()):
            center = center_by_label.get(label)
            if center is None:
                continue
            entry_vec = entry_point - center
            outward_vec = center - reference_center
            denominator = float(
                np.linalg.norm(entry_vec) * np.linalg.norm(outward_vec)
            )
            if denominator > 0:
                alignments.append(
                    float(np.dot(entry_vec, outward_vec) / denominator)
                )
        alignment = float(max(alignments)) if alignments else np.nan
        return alignment, bool(np.isfinite(alignment) and alignment > 0.0)

    def _agaroseEpisodeRewardArcEntry(self, ep, trj, fi, training_idx):
        """Classify an entry against the reward-facing outer-circle arc."""
        empty = {"kept": False, "rejected": False, "site_results": ()}
        if training_idx < 0 or training_idx >= len(self.trns):
            return empty
        reward_circles = self.trns[training_idx].circles(fi)
        if not reward_circles:
            return empty
        reward_center = np.asarray(reward_circles[0][:2], dtype=float)
        geometry = getattr(trj, "agarose_dual_circle_geometry", {})
        centers = np.asarray(geometry.get("centers_px", ()), dtype=float)
        nominal_centers = np.asarray(
            geometry.get("nominal_centers_px", ()), dtype=float
        )
        inner_radius = float(geometry.get("inner_radius_px", np.nan))
        nominal_agarose_radius = float(
            geometry.get("nominal_agarose_radius_px", inner_radius)
        )
        outer_radius = float(geometry.get("outer_radius_px", np.nan))
        if (
            not np.all(np.isfinite(reward_center))
            or centers.ndim != 2
            or centers.shape[1:] != (2,)
            or nominal_centers.shape != centers.shape
            or not np.isfinite(inner_radius)
            or not np.isfinite(nominal_agarose_radius)
            or not np.isfinite(outer_radius)
            or inner_radius <= 0
            or nominal_agarose_radius <= 0
            or outer_radius <= 0
        ):
            return empty

        rotation = float(geometry.get("center_rotation_deg", 0.0))
        label_prefix = "well" if rotation % 360.0 == 0 else "virtual_site"
        intersection_by_label = {
            str(label): (float(x), float(y), str(method))
            for label, x, y, method in ep.get("entry_outer_intersections", ())
        }
        site_results = []
        for idx, (center, nominal_center) in enumerate(
            zip(centers, nominal_centers)
        ):
            label = f"{label_prefix}{idx + 1}"
            if label not in ep.get("start_well_labels", ()):
                continue
            intersection = intersection_by_label.get(label)
            if intersection is None:
                continue
            boundary_point = np.asarray(intersection[:2], dtype=float)
            if not np.all(np.isfinite(boundary_point)):
                continue

            reward_to_nominal = float(
                np.linalg.norm(nominal_center - reward_center)
            )
            gate_radius = reward_to_nominal - nominal_agarose_radius
            center_to_reward = float(np.linalg.norm(center - reward_center))
            if gate_radius < 0 or center_to_reward <= 0:
                continue
            cosine_limit = (
                center_to_reward**2 + outer_radius**2 - gate_radius**2
            ) / (2.0 * center_to_reward * outer_radius)
            if cosine_limit >= 1.0:
                arc_width_deg = 0.0
            elif cosine_limit <= -1.0:
                arc_width_deg = 360.0
            else:
                arc_width_deg = math.degrees(
                    2.0 * math.acos(float(cosine_limit))
                )
            boundary_reward_distance = float(
                np.linalg.norm(boundary_point - reward_center)
            )
            tolerance_px = 1e-9 * max(1.0, gate_radius)
            rejected = bool(
                boundary_reward_distance <= gate_radius + tolerance_px
            )
            site_results.append(
                {
                    "label": label,
                    "rejected": rejected,
                    "kept": not rejected,
                    "arc_width_deg": float(arc_width_deg),
                    "gate_radius_px": float(gate_radius),
                    "boundary_point": tuple(map(float, boundary_point)),
                    "boundary_method": intersection[2],
                }
            )

        kept = bool(site_results and any(item["kept"] for item in site_results))
        return {
            "kept": kept,
            "rejected": bool(site_results and not kept),
            "site_results": tuple(site_results),
        }

    @staticmethod
    def _agaroseEpisodeUsesAllowedSite(
        ep,
        labels_by_training,
        training_idx,
        *,
        wall_facing_entry_only=False,
        wall_facing_entry=None,
        exclude_reward_facing_arc_entries=False,
        reward_arc_entry_kept=None,
    ):
        if wall_facing_entry is None:
            wall_facing_entry = bool(ep.get("wall_facing_entry", False))
        if wall_facing_entry_only and not bool(wall_facing_entry):
            return False
        if exclude_reward_facing_arc_entries and not bool(reward_arc_entry_kept):
            return False
        if labels_by_training is None:
            return True
        if training_idx < 0 or training_idx >= len(labels_by_training):
            return False
        return bool(
            set(ep.get("start_well_labels", ()))
            & set(labels_by_training[training_idx])
        )

    def _calcAgaroseDualCirclePreCounts(
        self,
        per_fly_episodes,
        per_fly_allowed_labels=None,
        *,
        wall_facing_entry_only=False,
        wall_facing_reference="arena",
        exclude_reward_facing_arc_entries=False,
    ):
        """
        Aggregate the dual-circle agarose avoidance ratio over the final 10 minutes
        of pre-training, keyed by episode entry frame just like the sync-bucket
        version.
        """
        n_flies = len(self.trx)
        avoid_counts = np.zeros(n_flies, dtype=int)
        total_counts = np.zeros(n_flies, dtype=int)
        ratio = np.full(n_flies, np.nan, dtype=float)
        min_total = min_episode_count_for_type(
            self.opts, EPISODE_TYPE_OUTER_ENTRY_REEXIT
        )

        pre_start = np.nan
        pre_stop = np.nan
        actual_window_min = np.nan

        if (
            not hasattr(self, "startPre")
            or not hasattr(self, "trns")
            or len(self.trns) == 0
        ):
            return {
                "avoid": avoid_counts,
                "total": total_counts,
                "ratio": ratio,
                "start_frame": np.array(pre_start, dtype=float),
                "stop_frame": np.array(pre_stop, dtype=float),
                "window_min": np.array(actual_window_min, dtype=float),
            }

        pre_stop = int(self.trns[0].start)
        pre_start = max(int(self.startPre), pre_stop - self._min2f(10))
        if pre_start >= pre_stop:
            return {
                "avoid": avoid_counts,
                "total": total_counts,
                "ratio": ratio,
                "start_frame": np.array(pre_start, dtype=float),
                "stop_frame": np.array(pre_stop, dtype=float),
                "window_min": np.array(0.0, dtype=float),
            }

        actual_window_min = self._f2min(pre_stop - pre_start)
        for fi, episodes in enumerate(per_fly_episodes):
            if getattr(self.trx[fi], "_bad", False):
                continue
            for ep in episodes:
                entry = ep["start"]
                if pre_start <= entry < pre_stop and self._agaroseEpisodeUsesAllowedSite(
                    ep,
                    None
                    if per_fly_allowed_labels is None
                    else per_fly_allowed_labels[fi],
                    0,
                    wall_facing_entry_only=wall_facing_entry_only,
                    wall_facing_entry=self._agaroseEpisodeWallFacingEntry(
                        ep,
                        self.trx[fi],
                        fi,
                        0,
                        reference=wall_facing_reference,
                    )[1],
                    exclude_reward_facing_arc_entries=(
                        exclude_reward_facing_arc_entries
                    ),
                    reward_arc_entry_kept=self._agaroseEpisodeRewardArcEntry(
                        ep, self.trx[fi], fi, 0
                    )["kept"]
                    if exclude_reward_facing_arc_entries
                    else None,
                ):
                    total_counts[fi] += 1
                    if ep["avoids_inner"]:
                        avoid_counts[fi] += 1

        np.divide(avoid_counts, total_counts, out=ratio, where=(total_counts > 0))
        if min_total > 0:
            ratio[total_counts < min_total] = np.nan
        return {
            "avoid": avoid_counts,
            "total": total_counts,
            "ratio": ratio,
            "start_frame": np.array(pre_start, dtype=float),
            "stop_frame": np.array(pre_stop, dtype=float),
            "window_min": np.array(actual_window_min, dtype=float),
        }

    def _calcAgaroseDualCircleTrainingPreCounts(
        self,
        per_fly_episodes,
        per_fly_allowed_labels=None,
        *,
        wall_facing_entry_only=False,
        wall_facing_reference="arena",
        exclude_reward_facing_arc_entries=False,
    ):
        """
        Aggregate dual-circle agarose avoidance over the final 10 minutes
        immediately preceding each training.

        Training 1 uses the last 10 minutes of the experiment-wide pre period.
        Later trainings use the last 10 minutes between the previous training's
        stop and the current training's start.
        """
        n_flies = len(self.trx)
        n_trn = len(getattr(self, "trns", []))
        avoid_counts = np.zeros((n_trn, n_flies), dtype=int)
        total_counts = np.zeros((n_trn, n_flies), dtype=int)
        ratio = np.full((n_trn, n_flies), np.nan, dtype=float)
        min_total = min_episode_count_for_type(
            self.opts, EPISODE_TYPE_OUTER_ENTRY_REEXIT
        )
        pre_start = np.full(n_trn, np.nan, dtype=float)
        pre_stop = np.full(n_trn, np.nan, dtype=float)
        actual_window_min = np.full(n_trn, np.nan, dtype=float)

        if not hasattr(self, "startPre") or n_trn == 0:
            return {
                "avoid": avoid_counts,
                "total": total_counts,
                "ratio": ratio,
                "start_frame": pre_start,
                "stop_frame": pre_stop,
                "window_min": actual_window_min,
            }

        for t_idx, trn in enumerate(self.trns):
            window_stop = int(trn.start)
            if t_idx == 0:
                base_start = int(self.startPre)
            else:
                base_start = int(self.trns[t_idx - 1].stop)
            window_start = max(base_start, window_stop - self._min2f(10))

            pre_start[t_idx] = window_start
            pre_stop[t_idx] = window_stop
            if window_start >= window_stop:
                actual_window_min[t_idx] = 0.0
                continue

            actual_window_min[t_idx] = self._f2min(window_stop - window_start)
            for fi, episodes in enumerate(per_fly_episodes):
                if getattr(self.trx[fi], "_bad", False):
                    continue
                for ep in episodes:
                    entry = ep["start"]
                    if window_start <= entry < window_stop and self._agaroseEpisodeUsesAllowedSite(
                        ep,
                        None
                        if per_fly_allowed_labels is None
                        else per_fly_allowed_labels[fi],
                        t_idx,
                        wall_facing_entry_only=wall_facing_entry_only,
                        wall_facing_entry=self._agaroseEpisodeWallFacingEntry(
                            ep,
                            self.trx[fi],
                            fi,
                            t_idx,
                            reference=wall_facing_reference,
                        )[1],
                        exclude_reward_facing_arc_entries=(
                            exclude_reward_facing_arc_entries
                        ),
                        reward_arc_entry_kept=(
                            self._agaroseEpisodeRewardArcEntry(
                                ep, self.trx[fi], fi, t_idx
                            )["kept"]
                            if exclude_reward_facing_arc_entries
                            else None
                        ),
                    ):
                        total_counts[t_idx, fi] += 1
                        if ep["avoids_inner"]:
                            avoid_counts[t_idx, fi] += 1

        np.divide(avoid_counts, total_counts, out=ratio, where=(total_counts > 0))
        if min_total > 0:
            ratio[total_counts < min_total] = np.nan
        return {
            "avoid": avoid_counts,
            "total": total_counts,
            "ratio": ratio,
            "start_frame": pre_start,
            "stop_frame": pre_stop,
            "window_min": actual_window_min,
        }

    def _agaroseDualCircleGlobalPreWindow(self):
        if (
            not hasattr(self, "startPre")
            or not hasattr(self, "trns")
            or len(self.trns) == 0
        ):
            return None
        pre_stop = int(self.trns[0].start)
        pre_start = max(int(self.startPre), pre_stop - self._min2f(10))
        if pre_start >= pre_stop:
            return None
        return int(pre_start), int(pre_stop)

    def _agaroseDualCircleTrainingPreWindows(self):
        windows = []
        if not hasattr(self, "trns") or len(self.trns) == 0 or not hasattr(self, "startPre"):
            return windows
        for t_idx, trn in enumerate(self.trns):
            window_stop = int(trn.start)
            base_start = int(self.startPre) if t_idx == 0 else int(self.trns[t_idx - 1].stop)
            window_start = max(base_start, window_stop - self._min2f(10))
            if window_start < window_stop:
                windows.append((int(window_start), int(window_stop)))
            else:
                windows.append(None)
        return windows

    def _agaroseDualCircleSyncAssignment(self, entry_frame: int):
        sync_ranges = getattr(self, "sync_bucket_ranges", None)
        if sync_ranges is None:
            return None, None
        for t_idx, bucket_ranges in enumerate(sync_ranges):
            if not bucket_ranges:
                continue
            for b_idx, (sb_start, sb_stop) in enumerate(bucket_ranges):
                if sb_start <= entry_frame < sb_stop:
                    return int(t_idx), int(b_idx)
        return None, None

    def _buildAgaroseDualCircleDebugRows(
        self,
        per_fly_episodes,
        delta_mm,
        *,
        center_rotation_deg=0.0,
        geometry="physical_agarose",
        per_fly_allowed_labels=None,
        wall_facing_entry_only=False,
        wall_facing_reference="arena",
        inner_radius_offset_mm=0.0,
        exclude_reward_facing_arc_entries=False,
    ):
        rows = []
        global_pre = self._agaroseDualCircleGlobalPreWindow()
        training_pre_windows = self._agaroseDualCircleTrainingPreWindows()
        context_frames = max(
            1,
            self._min2f(float(getattr(self.opts, "agarose_dual_circle_debug_context_sec", 2.0)) / 60.0),
        )
        for fi, episodes in enumerate(per_fly_episodes):
            trj = self.trx[fi]
            abs_fly = self.trxf[fi] if fi < len(self.trxf) else fi
            fly_role = "exp" if fi == 0 else "ctrl"
            trj_bad = bool(getattr(trj, "_bad", False))
            for ep_idx, ep in enumerate(episodes):
                entry = int(ep["start"])
                stop = int(ep["stop"])
                sync_t_idx, sync_b_idx = self._agaroseDualCircleSyncAssignment(entry)

                in_global_pre = False
                if global_pre is not None:
                    in_global_pre = global_pre[0] <= entry < global_pre[1]

                training_pre_idx = None
                for t_idx, window in enumerate(training_pre_windows):
                    if window is not None and window[0] <= entry < window[1]:
                        training_pre_idx = int(t_idx)
                        break

                active_training_idx = (
                    sync_t_idx if sync_t_idx is not None else training_pre_idx
                )
                if active_training_idx is None and in_global_pre:
                    active_training_idx = 0
                allowed_labels = (
                    None
                    if per_fly_allowed_labels is None
                    else per_fly_allowed_labels[fi]
                )
                entry_wall_alignment, wall_facing_entry = (
                    self._agaroseEpisodeWallFacingEntry(
                        ep,
                        trj,
                        fi,
                        active_training_idx,
                        reference=wall_facing_reference,
                    )
                    if active_training_idx is not None
                    else (np.nan, False)
                )
                reward_arc_result = (
                    self._agaroseEpisodeRewardArcEntry(
                        ep, trj, fi, active_training_idx
                    )
                    if active_training_idx is not None
                    else {"kept": False, "rejected": False, "site_results": ()}
                )
                primary_arc_result = (
                    reward_arc_result["site_results"][0]
                    if reward_arc_result["site_results"]
                    else {}
                )
                included_by_active_filters = (
                    active_training_idx is not None
                    and self._agaroseEpisodeUsesAllowedSite(
                        ep,
                        allowed_labels,
                        active_training_idx,
                        wall_facing_entry_only=wall_facing_entry_only,
                        wall_facing_entry=wall_facing_entry,
                        exclude_reward_facing_arc_entries=(
                            exclude_reward_facing_arc_entries
                        ),
                        reward_arc_entry_kept=reward_arc_result["kept"],
                    )
                )

                rows.append(
                    {
                        "video": self.fn,
                        "geometry": geometry,
                        "center_rotation_deg": float(center_rotation_deg),
                        "va_fly": self.f,
                        "trx_idx": int(fi),
                        "absolute_fly": int(abs_fly),
                        "fly_role": fly_role,
                        "trajectory_bad": trj_bad,
                        "episode_idx": int(ep_idx),
                        "episode_start_frame": entry,
                        "episode_stop_frame": stop,
                        "episode_duration_frames": int(max(0, stop - entry)),
                        "episode_start_time_s": float(self._f2s(entry)),
                        "episode_stop_time_s": float(self._f2s(stop)),
                        "avoids_inner": bool(ep.get("avoids_inner", False)),
                        "entered_inner": bool(not ep.get("avoids_inner", False)),
                        "entered_inner_frame": ep.get("entered_inner_frame"),
                        "start_well_labels": "|".join(ep.get("start_well_labels", ())),
                        "inner_well_labels": "|".join(ep.get("inner_well_labels", ())),
                        "all_outer_well_labels": "|".join(ep.get("all_outer_well_labels", ())),
                        "all_inner_well_labels": "|".join(ep.get("all_inner_well_labels", ())),
                        "entry_wall_alignment": entry_wall_alignment,
                        "wall_facing_entry": bool(wall_facing_entry),
                        "wall_facing_reference": wall_facing_reference,
                        "exclude_reward_facing_arc_entries": bool(
                            exclude_reward_facing_arc_entries
                        ),
                        "reward_arc_entry_kept": bool(
                            reward_arc_result["kept"]
                        ),
                        "reward_arc_entry_rejected": bool(
                            reward_arc_result["rejected"]
                        ),
                        "reward_arc_width_deg": primary_arc_result.get(
                            "arc_width_deg", np.nan
                        ),
                        "reward_arc_gate_radius_px": primary_arc_result.get(
                            "gate_radius_px", np.nan
                        ),
                        "entry_boundary_x": primary_arc_result.get(
                            "boundary_point", (np.nan, np.nan)
                        )[0],
                        "entry_boundary_y": primary_arc_result.get(
                            "boundary_point", (np.nan, np.nan)
                        )[1],
                        "entry_boundary_method": primary_arc_result.get(
                            "boundary_method", ""
                        ),
                        "included_by_active_filters": bool(
                            included_by_active_filters
                        ),
                        "global_pre_last10m": bool(in_global_pre),
                        "training_pre_idx_1based": ""
                        if training_pre_idx is None
                        else int(training_pre_idx + 1),
                        "sync_training_idx_1based": ""
                        if sync_t_idx is None
                        else int(sync_t_idx + 1),
                        "sync_bucket_idx_1based": ""
                        if sync_b_idx is None
                        else int(sync_b_idx + 1),
                        "sync_bucket_start_frame": ""
                        if sync_t_idx is None
                        else int(self.sync_bucket_ranges[sync_t_idx][sync_b_idx][0]),
                        "sync_bucket_stop_frame": ""
                        if sync_t_idx is None
                        else int(self.sync_bucket_ranges[sync_t_idx][sync_b_idx][1]),
                        "debug_context_start_frame": int(max(0, entry - context_frames)),
                        "debug_context_stop_frame": int(min(self.nf, stop + context_frames)),
                        "agarose_outer_delta_mm": float(delta_mm),
                        "agarose_inner_radius_offset_mm": float(
                            inner_radius_offset_mm
                        ),
                    }
                )
        return rows

    def runBoundaryContactAnalyses(self):
        """
        Executes boundary contact analysis for each trajectory in the video.

        This method handles the preparation and execution of boundary contact analyses based on
        the options specified in `self.opts`. It dynamically sets distance thresholds for different
        boundary types (e.g., agarose, wall) if they are specified for analysis and ensures that
        only the high-throughput learning (HTL) chamber type is analyzed for boundary contacts,
        raising an error otherwise.

        The analysis process includes:
        - Parsing and setting distance thresholds for boundary contact analysis.
        - Filtering trajectory data and calculating differences necessary for boundary contact detection.
        - Running the boundary contact analysis either in parallel using a thread pool or sequentially,
        depending on whether the `self.opts.bnd_ct_plots` flag is set.

        Results of the analysis are stored in the `self.trx` list, updating each `Trajectory` object
        with boundary contact information. Additionally, if the 'wall_orientations' data is generated
        during the analysis, it is stored as an attribute of the `VideoAnalysis` instance.
        """
        if self.opts.timeit:
            bnd_start_t = timeit.default_timer()
        if self.opts.turn:
            for boundary_type in self.opts.turn:
                if not getattr(self.opts, boundary_type):
                    event_thresholds = (
                        f"{CONTACT_BUFFER_OFFSETS[boundary_type]['min']}|"
                        f"{CONTACT_BUFFER_OFFSETS[boundary_type]['max']}"
                    )
                    setattr(
                        self.opts,
                        boundary_type,
                        (
                            f"{MIDLINE_BOUNDARY_DIST}|"
                            if boundary_type == "boundary"
                            else ""
                        )
                        + event_thresholds,
                    )

        boundary_tps = ("boundary", "agarose", "wall")
        if (
            any(getattr(self.opts, opt) for opt in boundary_tps)
            or self.opts.turn_prob_by_dist
        ):
            if self.ct not in (CT.htl, CT.large, CT.large2):
                raise NotImplementedError(
                    "Only HTL and large chamber types supported for boundary-contact analysis"
                )
        else:
            if hasattr(self, "_ellipse_trajectories"):
                del self._ellipse_trajectories
            return

        thresholds = {}
        self.boundary_contact_offsets = {}
        for bnd_tp in boundary_tps:
            if getattr(self.opts, bnd_tp):
                params = getattr(self.opts, bnd_tp)
                params = params.split("|")
                if bnd_tp == "boundary":
                    if len(params) == 3:
                        offset = params[0]
                        thr_for_bnd = params[1:]
                    elif len(params) == 1:
                        offset = params[0]
                        thr_for_bnd = [
                            CONTACT_BUFFER_OFFSETS[bnd_tp]["min"],
                            CONTACT_BUFFER_OFFSETS[bnd_tp]["max"],
                        ]
                    else:
                        raise ArgumentError(
                            "Args for --boundary-contact must be either"
                            " a single value (for distance) or"
                            " three values (distance + start/end thresholds)"
                        )
                else:
                    offset = AGAROSE_BOUNDARY_DIST
                    thr_for_bnd = params
                self.boundary_contact_offsets[bnd_tp] = float(offset)
                thresholds[bnd_tp] = [float(el) for el in thr_for_bnd]
            else:
                thresholds[bnd_tp] = [
                    CONTACT_BUFFER_OFFSETS[bnd_tp]["min"],
                    CONTACT_BUFFER_OFFSETS[bnd_tp]["max"],
                ]
                self.boundary_contact_offsets[bnd_tp] = {
                    "boundary": MIDLINE_BOUNDARY_DIST,
                    "agarose": AGAROSE_BOUNDARY_DIST,
                    "wall": 0,
                }[bnd_tp]

        # --- wall-contact cache (load) ----
        cache_hit = False
        cached_wall_per_fly = None
        cached_wall_orientations = None
        cache_spec = None
        wall_cache = getattr(self.opts, "wall_cache", True) and not getattr(
            self.opts, "tracking_hybrid_behavior", False
        )

        wall_requested = bool(getattr(self.opts, "wall", None))

        # If wall-only and we have a cache hit, we can skip boundary contact compute entirely
        other_boundary_requested = bool(
            getattr(self.opts, "agarose", None)
            or getattr(self.opts, "boundary", None)
            or getattr(self.opts, "turn", None)
            or getattr(self.opts, "turn_prob_by_dist", False)
            or getattr(self.opts, "excl_wall_for_spd", False)
        )

        wall_only_fastpath = (
            wall_requested
            and not other_boundary_requested
            and not getattr(self.opts, "bnd_ct_plots", False)
            and not getattr(self.opts, "wall_debug", False)
        )

        if wall_requested and wall_cache:
            try:
                # Code identity: hash the compiled boundary_contact extension currently in use
                boundary_contact_binary_path = boundary_contact.__file__
                boundary_contact_binary_sha256 = _sha256_file(
                    boundary_contact_binary_path
                )

                # Inputs identity: start with video identity (basename + size + mtime)
                # Keeping basename instead of full path reduces false misses across mountpoints.
                video_fn = getattr(self, "fn", None)

                if video_fn is None:
                    raise RuntimeError(
                        "Could not locate video filename on VideoAnalysis instance for caching"
                    )

                st = os.stat(video_fn)
                va_id = int(getattr(self, "f", 0))
                input_identities = {
                    "video": {
                        "basename": os.path.basename(video_fn),
                        "size": int(st.st_size),
                        "mtime": float(st.st_mtime),
                    },
                    "va": {"id": va_id},
                    "tracking": self.tracking_selection,
                }

                ct_name = getattr(self.ct, "name", str(self.ct))
                thresholds_wall = thresholds["wall"]
                offset_wall = float(self.boundary_contact_offsets["wall"])

                cache_spec = build_wall_cache_spec(
                    video_fn=video_fn,
                    cache_dir=getattr(self.opts, "wall_cache_dir", None),
                    ct_name=ct_name,
                    wall_orientation=getattr(self.opts, "wall_orientation", "all"),
                    thresholds_wall=thresholds_wall,
                    offset_wall=offset_wall,
                    boundary_contact_binary_path=boundary_contact_binary_path,
                    boundary_contact_binary_sha256=boundary_contact_binary_sha256,
                    input_identities=input_identities,
                    va_id=va_id,
                )

                if (
                    not getattr(self.opts, "wall_cache_refresh", False)
                ) and os.path.exists(cache_spec.npz_path):
                    manifest, per_fly, wall_orients = load_wall_cache_npz(
                        cache_spec.npz_path
                    )
                    ok, reason = manifest_matches(
                        cache_spec.expected_manifest, manifest
                    )
                    if ok:
                        required_fly_ids = {
                            int(getattr(trj, "f", 0))
                            for trj in self.trx
                            if not trj.bad()
                        }
                        incomplete_fly_ids = sorted(
                            fly
                            for fly in required_fly_ids
                            if fly not in per_fly
                            or not wall_payload_has_required_regions(per_fly[fly])
                        )
                        if incomplete_fly_ids:
                            ok = False
                            reason = (
                                "missing required wall regions for fly IDs "
                                f"{incomplete_fly_ids}"
                            )
                    if ok:
                        cache_hit = True
                        cached_wall_per_fly = per_fly
                        cached_wall_orientations = wall_orients
                        print(
                            f"[wall-cache] hit: {os.path.basename(cache_spec.npz_path)}"
                        )
                    else:
                        if getattr(self.opts, "wall_debug", False):
                            print(f"[wall-cache] miss: {reason}")

            except Exception as e:
                # Non-fatal: fall back to compute path
                print(f"[wall-cache] warning: cache unusable, recomputing: {e}")

        if cache_hit and wall_only_fastpath:
            warned_missing = False
            for trj in self.trx:
                if trj.bad():
                    continue
                f = int(getattr(trj, "f", 0))
                if (
                    cached_wall_per_fly is None
                    or f not in cached_wall_per_fly
                    or not wall_payload_has_required_regions(
                        cached_wall_per_fly[f]
                    )
                ):
                    if not warned_missing:
                        print(
                            "[wall-cache] warning: cache hit but missing payload for at least one fly, falling back to compute"
                        )
                        warned_missing = True
                    cache_hit = False
                    break
                apply_wall_payload_to_trj(trj, cached_wall_per_fly[f])

            if cache_hit:
                if cached_wall_orientations is not None:
                    self.wall_orientations = cached_wall_orientations
                return

        run_sequentially = (
            self.opts.bnd_ct_plots
            or self.opts.wall_debug
            or self.opts.turn_prob_by_dist
        )
        ellipse_trx = getattr(self, "_ellipse_trajectories", self.trx)
        if ellipse_trx is not self.trx:
            for ellipse, trj in zip(ellipse_trx, self.trx):
                if ellipse is not trj and not trj.bad():
                    trj.receiveDataByKey(filterDataAndCalcDiffs(
                        {k: getattr(trj, k) for k in ("theta", "x", "y")}
                    ))
        if run_sequentially:
            for i, trj in enumerate(ellipse_trx):
                if self.trx[i].bad():
                    continue

                # Filter trajectory data and calculate differences
                trj_data = {k: getattr(trj, k) for k in ("theta", "x", "y")}
                filtered_data = filterDataAndCalcDiffs(trj_data)
                trj.receiveDataByKey(filtered_data)

                # Run boundary contact analysis for each trajectory
                trj_proxy = TrjDataContainer(trj)
                va_proxy = VaDataContainer(self)
                result = runBoundaryContactAnalyses(
                    trj_proxy,
                    va_proxy,
                    self.boundary_contact_offsets,
                    thresholds,
                    self.opts,
                )

                for k in result:
                    if k == "wall_orientations":
                        setattr(self, k, result[k])
                    else:
                        setattr(self.trx[i], k, result[k])

            if self.opts.timeit:
                per_bnd_processing_times.append(timeit.default_timer() - bnd_start_t)
        else:
            with ThreadPool() as pool:
                input_data = [
                    {k: getattr(trj, k) for k in ("theta", "x", "y")}
                    for trj in ellipse_trx
                ]
                results = pool.map(filterDataAndCalcDiffs, input_data)
            for i, res in enumerate(results):
                ellipse_trx[i].receiveDataByKey(res)

            input_data = []
            trajectory_indices = []
            for i, trj in enumerate(ellipse_trx):
                if self.trx[i].bad():
                    continue
                trajectory_indices.append(i)
                trj_proxy = TrjDataContainer(trj)
                va_proxy = VaDataContainer(self)
                input_data.append(
                    (
                        trj_proxy,
                        va_proxy,
                        self.boundary_contact_offsets,
                        thresholds,
                        self.opts,
                    )
                )
            with ThreadPool() as pool:
                results = pool.starmap(runBoundaryContactAnalyses, input_data)
            _apply_boundary_contact_results(self, trajectory_indices, results)
        if hasattr(self, "_ellipse_trajectories"):
            del self._ellipse_trajectories

        # ---- wall-contact cache (apply / save) ----
        if cache_hit and cached_wall_per_fly is not None:
            # Ensure cached wall results win, even if Cython computed wall internally.
            for trj in self.trx:
                if trj.bad():
                    continue
                f = int(getattr(trj, "f", 0))
                if f in cached_wall_per_fly:
                    apply_wall_payload_to_trj(trj, cached_wall_per_fly[f])
            if cached_wall_orientations is not None:
                self.wall_orientations = cached_wall_orientations

        elif wall_requested and wall_cache:
            # Cache miss: write cache unless readonly or we couldn't build a cache_spec
            if (
                not getattr(self.opts, "wall_cache_readonly", False)
            ) and cache_spec is not None:
                try:
                    per_fly_payload = {}
                    for trj in self.trx:
                        if trj.bad():
                            continue
                        f = int(getattr(trj, "f", 0))
                        payload = extract_wall_payload_from_trj(trj)
                        if not wall_payload_has_required_regions(payload):
                            raise ValueError(
                                "missing wall/all/edge contact regions for "
                                f"fly ID {f}"
                            )
                        per_fly_payload[f] = payload

                    wall_orients = getattr(self, "wall_orientations", None)
                    save_wall_cache_npz(
                        cache_spec.npz_path,
                        cache_spec.expected_manifest,
                        wall_orientations=wall_orients,
                        per_fly_payload=per_fly_payload,
                    )
                    print(
                        f"[wall-cache] wrote: {os.path.basename(cache_spec.npz_path)}"
                    )
                except Exception as e:
                    print(f"[wall-cache] warning: write skipped: {e}")

        if wall_requested:
            for trj in self.trx:
                if trj.bad():
                    continue
                f = int(getattr(trj, "f", 0))
                payload = extract_wall_payload_from_trj(trj)
                if not wall_payload_has_required_regions(payload):
                    raise RuntimeError(
                        "wall-contact analysis did not produce "
                        "wall/all/edge contact regions for "
                        f"fly ID {f}"
                    )

        if self.opts.timeit and not run_sequentially:
            per_bnd_processing_times.append(timeit.default_timer() - bnd_start_t)

    def _analyzeCircularAndTurningMotion(self):
        """
        Detects and analyzes circular motion and turning behavior within trajectories.

        This method:
        1. Detects circular motion patterns within trajectories using `CircularMotionDetector`.
        2. Analyzes turning movements within detected circular motion.
        3. Consolidates analysis results across all trajectories using `DataCombiner`.

        The analysis aims to identify and quantify behaviors related to circular motion and turning,
        providing insights into movement dynamics and navigational strategies of tracked objects.

        Note:
        Relies on `CircularMotionDetector` and `DataCombiner` for motion detection and result consolidation.
        Analysis results can inform further behavioral analysis or experimental setup adjustments.
        """
        for trj in self.trx:
            circularMD = CircularMotionDetector(trj, self.opts)
            circularMD.predictCircularMotion()
            circularMD.analyzeTurns()
        collator = DataCombiner(self, self.opts)
        collator.combineCircleResults()
        collator.combineTurnResults()

    def _analyzeBehaviorStates(self):
        """
        Opt-in frame-wise turn/run/rest classification.

        The selected detector supplies the state labels and attaches its
        detector-specific diagnostic signals to each trajectory.
        """
        print("\nanalyzing behavior states (turn/run/rest)...")
        config = behavior_state_config_from_opts(self.opts)
        self.behavior_state_counts = []
        for trj in self.trx:
            states = analyze_trajectory_behavior_states(trj, config=config)
            if states is None:
                self.behavior_state_counts.append({})
                continue
            counts = {
                "rest": int(np.count_nonzero(states == 0)),
                "turn": int(np.count_nonzero(states == 1)),
                "run": int(np.count_nonzero(states == 2)),
            }
            self.behavior_state_counts.append(counts)
            print(
                "  f%d: rest=%d, turn=%d, run=%d"
                % (trj.f + 1, counts["rest"], counts["turn"], counts["run"])
            )

    def calcOnRegionVisitDurationsForCsv(self, region_label):
        """
        Builds a CSV-ready flat list of all mean visit durations (seconds) per interval,
        one value per fly per interval, mirroring regionPercentagesCsv.

        Definition: visits whose start is within the interval and whose stop does not cross the interval end.
        """
        # scaffold
        if not hasattr(self, "regionVisitDurCsv"):
            self.regionVisitDurCsv = {region_label: {"ctr": [], "edge": []}}
        else:
            self.regionVisitDurCsv[region_label] = {"ctr": [], "edge": []}

        if not hasattr(self, "reward_ranges"):
            for tp in ("ctr", "edge"):
                self.regionVisitDurCsv[region_label][tp].extend(
                    len(self.trx) * (len(self.trns) + 1) * [np.nan]
                )
            return

        def durations_in_interval(region_slices, start, stop):
            return [
                sl.stop - sl.start
                for sl in region_slices
                if sl.start >= start and sl.start < stop and sl.stop <= stop
            ]

        for tp in ("ctr", "edge"):
            vals = []
            for i, intvl in enumerate(self.reward_ranges):
                try:
                    intvl = slice(int(intvl.start), int(intvl.stop))
                except (TypeError, ValueError):
                    vals.extend(len(self.trx) * [np.nan])
                    continue

                for trj in self.trx:
                    if trj.bad() or self.pair_exclude[i]:
                        vals.append(np.nan)
                        continue

                    # get visit slices for this fly/region/type
                    region_slices = trj.boundary_event_stats[region_label]["tb"][tp][
                        "boundary_contact_regions"
                    ]

                    durs = durations_in_interval(region_slices, intvl.start, intvl.stop)

                    if len(durs) == 0:
                        vals.append(np.nan)
                    else:
                        vals.append(self._f2s(np.mean(durs)))
            self.regionVisitDurCsv[region_label][tp].extend(vals)

    def calcOnRegionProportionsForCsv(self, region_label):
        """
        Calculates the percentages of contacts with regions of interest (typically an agarose area,
        though also potentially a pair of "virtual" regions with a similar shape as an agarose area,
        but with a different length), distinguishing between center crossing and edge crossing, for
        CSV output.

        This method evaluates the extent of interaction flies have with ROIs within the experimental
        chamber, differentiating between two types of contacts:
        - "ctr": The fly's body center crosses the border between the center floor and the ROI.
        - "edge": The edge of the fly's fitted ellipse crosses the ROI border, but the body center
                does not.

        Frames where sidewall contact is detected are excluded from these calculations if the region
        label is not "agarose." The exclusion is performed using the "opp_edge" key in the `boundary_event_stats`
        dictionary, which indicates sidewall contact.

        For each type of contact, the method computes the percentage of time spent in contact with the
        ROI during specified reward intervals. These calculations are stored in a dictionary,
        `self.onRegionPercentagesCsv`, indexed by the region label with sub-indices of 'ctr' and
        'edge' for easy reference and subsequent CSV output.

        Parameters:
        - region_label: the label associated with the ROI. Determines which data to reference in
                        boundary_event_stats, as well as where to store it in regionPercentagesCsv.

        The computation process includes:
        - Parsing through specified reward ranges to calculate contact percentages for each interval.
        - Handling trajectories marked as 'bad' by skipping them or assigning NaN values, ensuring data
        integrity.
        - For valid trajectories, calculating the percentage based on the number of frames showing contact
        with the ROIs, adjusted for the specific type of contact (center or edge). Sidewall contact
        exclusion is applied when the region is not labeled "agarose."
        - Aggregating these percentages across all trajectories for both types of contacts, facilitating
        analysis on how flies interact with treated areas based on their movement and position relative
        to the ROI border.

        Note:
        This nuanced analysis allows for a detailed understanding of fly behavior in relation to ROI areas,
        providing insights into their movement patterns and preferences within the experimental setup. The
        method's output is tailored for CSV format, aiding in the visualization and further statistical
        analysis of the data.
        """
        if not hasattr(self, "regionPercentagesCsv"):
            self.regionPercentagesCsv = {region_label: {"ctr": [], "edge": []}}
        else:
            self.regionPercentagesCsv[region_label] = {"ctr": [], "edge": []}

        hybrid_centers = {}
        hybrid_behavior = getattr(self.opts, "tracking_hybrid_behavior", False)
        if region_label == "agarose" and hybrid_behavior and self.ct is CT.htl:
            offset = self.boundary_contact_offsets["agarose"]
            well_kwargs = {"wellLength": offset * self.ct.htl.value["ppmm"]} if offset else {}
            for trj, slot in zip(self.trx, self.trxf):
                if not trj.bad() and np.isfinite(self.trxRw["backup_x"][slot]).any():
                    wells = self.ct.arenaWells(self.xf, slot, **well_kwargs)
                    hybrid_centers[trj.f] = htl_agarose_center_trace(
                        trj.x, trj.y, trj.nan, wells
                    )

        def pct_for_interval(trj, tp, intvl):
            region_stats = trj.boundary_event_stats[region_label]["tb"][tp]
            boundary_contact = region_stats["original_boundary_contact"][intvl]

            if region_label != "agarose":
                wall_contact = trj.boundary_event_stats["wall"]["all"]["opp_edge"][
                    "boundary_contact"
                ][intvl]
                valid_contact = boundary_contact * (~wall_contact.astype(bool)).astype(
                    int
                )
            else:
                valid_contact = boundary_contact

            if region_label == "agarose":
                lost_frame_policy = getattr(
                    getattr(self, "opts", None),
                    "agarose_time_lost_frame_policy",
                    "interpolated-inclusive",
                )
                interpolated = region_stats.get(
                    "interpolated_boundary_contact",
                    region_stats["original_boundary_contact"],
                )[intvl]
                lost = trj.nan[intvl]
                if hybrid_centers and tp == "ctr" and trj.f in hybrid_centers:
                    interpolated = valid_contact = hybrid_centers[trj.f][intvl]
                elif hybrid_behavior:
                    # Physical contacts continue to use the classical observation mask.
                    lost = np.isnan(self.trxRw["x"][self.trxf[trj.f]][intvl])
                valid_contact, denominator_mask = agarose_percentage_masks(
                    valid_contact, interpolated, lost, lost_frame_policy
                )
                intvl_len = np.count_nonzero(denominator_mask)
            else:
                intvl_len = intvl.stop - intvl.start

            if intvl_len <= 0:
                return np.nan
            return 100 * np.count_nonzero(valid_contact) / intvl_len

        for tp in self.regionPercentagesCsv[region_label]:
            vals = []
            if not hasattr(self, "reward_ranges"):
                # default reward range has intervals for the pre-period and each training
                vals.extend(len(self.trx) * (len(self.trns) + 1) * [np.nan])
                if region_label != "agarose":
                    continue
            else:
                for i, intvl in enumerate(self.reward_ranges):
                    try:
                        intvl = slice(int(intvl.start), int(intvl.stop))
                    except ValueError:
                        vals.extend(len(self.trx) * [np.nan])
                        continue
                    for trj in self.trx:
                        if trj.bad():
                            vals.append(np.nan)
                            continue
                        if self.pair_exclude[i]:
                            vals.append(np.nan)
                            continue
                        vals.append(pct_for_interval(trj, tp, intvl))

            if region_label == "agarose":
                ten_min_frames = self._min2f(10)
                for t_idx, trn in enumerate(self.trns):
                    post_stop = (
                        int(self.trns[t_idx + 1].start)
                        if t_idx < len(self.trns) - 1
                        else int(self.nf)
                    )
                    post_start = int(trn.stop)
                    intvl = slice(
                        max(post_start, post_stop - ten_min_frames), post_stop
                    )
                    pair_exclude_idx = t_idx + 1
                    excluded = (
                        hasattr(self, "pair_exclude")
                        and pair_exclude_idx < len(self.pair_exclude)
                        and self.pair_exclude[pair_exclude_idx]
                    )
                    for trj in self.trx:
                        if trj.bad() or excluded or intvl.start >= intvl.stop:
                            vals.append(np.nan)
                            continue
                        vals.append(pct_for_interval(trj, tp, intvl))
            self.regionPercentagesCsv[region_label][tp].extend(vals)

    # measures % of time on agarose, or in a defined region, by sync bucket.
    def _analyzeRegionPreference(self, region_label):
        self.calcOnRegionProportionsForCsv(region_label)
        self.calcOnRegionVisitDurationsForCsv(region_label)
        combiner = DataCombiner(self, self.opts.postBucketLenMin)
        combiner.combineOnRegionResults(region_label, "edge")
        combiner.combineOnRegionResults(region_label, "ctr")
        combiner.combineOnRegionVisitDurations(region_label, "edge")
        combiner.combineOnRegionVisitDurations(region_label, "ctr")

    def _writeMatFile(self):
        """
        Saves analyzed trajectory and event data to a MATLAB-compatible file.

        This method compiles trajectory data and training session intervals into a dictionary
        and writes this information to a .mat file, facilitating further analysis in MATLAB. The
        process includes:
        - Creating a 'mat' directory if it does not already exist to store the output file.
        - Generating the output filename based on the original video file name with a .mat extension.
        - Extracting and transforming trajectory data for each fly, considering only valid (non-'bad') trajectories.
        - Compiling training session start and stop times, along with frame indices where specific
          events (e.g., 'on' events) occurred, adjusting indices for MATLAB's 1-based indexing.
        - Writing the data to the .mat file using the SciPy I/O library.

        The output file contains individual fly trajectory coordinates (x, y) and arrays detailing
        the start and stop frames of each training session and event occurrence times, providing
        a comprehensive dataset for post-processing or detailed analysis within MATLAB.

        Note:
        This method assumes that there are two flies (or tracked objects) in the video, handling
        cases where a fly's data might be flagged as invalid due to tracking errors or other issues.
        """
        matDir = "mat"
        if not os.path.exists(matDir):
            os.makedirs(matDir)
        ofn = os.path.join(
            matDir, util.basename(util.replaceCheck(AVI_X, ".mat", self.fn))
        )
        print("\nwriting MATLAB file %s..." % ofn)
        t = []
        for f in (0, 1):
            trx = self.trx[f]
            t.append([[], []] if trx.bad() else self.xf.f2t(trx.x, trx.y))
        d = dict(
            f1x=t[0][0],
            f1y=t[0][1],
            f2x=t[1][0],
            f2y=t[1][1],
            trainings=np.array([[t.start, t.stop] for t in self.trns]) + 1,
            on=self.on + 1,
        )
        sio.savemat(ofn, d)

    # - - -

    _DLT = 100
    _ARROW_KEY_MAP = {
        83: 1,
        84: _DLT,
        81: -1,
        82: -_DLT,
        ord("."): 1,
        ord(">"): _DLT,
        ord(","): -1,
        ord("<"): -_DLT,
    }
    # note: arrow keys not seen by OpenCV on Mac
    _HLP = re.sub(
        SPACES_AFTER_TAB,
        "",
        textwrap.dedent(
            """\
    keyboard commands:
    h or ?\t                    toggle show help
    q\t                         quit
    <frame|time> + g\t          go to frame or time (hh:mm:ss)
    <frames|time> + l\t         set length of trajectory shown
    s\t                         toggle show stats
    right, left arrows or .,\t  next, previous frame
    down, up arrows or ><\t     frame +100, -100"""
        ),
    )

    # play video
    def _playAnnotatedVideo(self):
        reg = self.ct is CT.regular
        i = ip = 0
        trx, tlen, show, hlp = self.trx, self._DLT, False, False
        frame_input = FrameCommandInput(self.fps, strict_clock=True, nearest=False)
        previous_i = None
        while True:
            try:
                if previous_i is None or i != previous_i:
                    raw_frm = util.readFrame(self.cap, i)
                frm = np.array(raw_frm)
            except VideoError:
                i = ip
                continue
            ip = i
            t, cpr = Training.get(self.trns, i), None
            if t:
                cpr = t.annotate(frm)
            for trx in self.trx:
                if self.opts.wall:
                    fly_color = (
                        COL_G
                        if trx.boundary_event_stats["wall"][
                            self.wall_orientations[
                                self.wall_orientations.index(self.opts.wall_orientation)
                            ]
                        ]["boundary_contact"][i]
                        else COL_Y
                    )
                else:
                    fly_color = COL_Y if True else COL_R
                    if hasattr(trx, "walking"):
                        print("frame:", i)
                        print("position:", trx.x[i], trx.y[i])
                        print("walking:", trx.walking[i])
                        print("speed:", trx.sp[i])
                        print("speed threshold for walking:", 2 * trx.pxPerMmFloor)
                        print("theta:", trx.theta[i])

                trx.annotate(frm, i, tlen, fly_color)
            if reg:
                frm = cv2.resize(frm, (0, 0), fx=2, fy=2)
            if show:
                txt = []
                for f, trx in enumerate(self.trx):
                    txt1 = []
                    txt1.append("%s:" % flyDesc(f))
                    txt1.append("d=%.1f" % trx.d[i])
                    txt1.append("ar=%.1f" % trx.ar[i])
                    txt1.append("onB=%s" % ("T" if trx.onBottom[i] else "F"))
                    if reg:
                        # txt1.append('dx=%.1f' %trx.dltX[i])
                        txt1.append("dx2=%.1f" % trx.dltX2[i])
                    txt.append(" ".join(txt1))
                util.putText(
                    frm, "  ".join(txt), (5, 5), (0, 1), util.textStyle(color=COL_W)
                )
            elif hlp:
                util.putText(
                    frm, self._HLP, (5, 5), (0, 1), util.textStyle(color=COL_W)
                )
            else:
                self.trx[0].annotateTxt(frm, i, "td", cpr)
            hdr = "%s (%d) tlen=%d" % (util.s2time(i / self.fps), i, tlen)
            img = util.combineImgs(((frm, hdr),))[0]
            cv2.imshow(util.basename(self.fn), img)

            # if key "press" (possibly due to auto repeat) happened before waitKey(),
            #  waitKey() does *not* process events and the window is not updated;
            #  the following code makes sure event processing is done
            eventProcessingDone = False
            previous_i = i
            while True:
                k = cv2.waitKey(1)
                if k == -1:
                    eventProcessingDone = True
                elif eventProcessingDone:
                    break
            k &= 255
            dlt, kc = self._ARROW_KEY_MAP.get(k), chr(k)
            if kc == "q":
                break
            elif kc in ("h", "?"):
                hlp = not hlp
            elif kc in ("g", "l"):
                n = frame_input.consume()
                if n is not None:
                    if kc == "g":
                        i = n
                    else:
                        tlen = n
            elif kc == "s":
                show = not show
            elif dlt:
                i += dlt
            else:
                frame_input.feed(kc)

    # - - -

    def _bad(self, f):
        return self.trx[0 if f is None else f].bad()

    # returns frame indexes of all rewards during the given training
    # note: post not used
    def _getOn(self, trn, calc=False, ctrl=False, f=None, post=False):
        if len(self.trx) > 0 and self._bad(f):
            return []
        on = self.trx[f].en[ctrl] if calc else self.on
        if trn is None:
            return on
        fi, la = (trn.stop, trn.postStop) if post else (trn.start, trn.stop)
        return util.inRange(on, fi, la)

    # returns number of rewards in the given frame index range
    def _countOn(self, fi, la, calc=False, ctrl=False, f=None):
        on = self._getOn(None, calc, ctrl, f)
        if len(on) == 0:
            on = np.array([])
        count = util.inRange(on, fi, la, count=True)
        return count

    def _build_sync_bucket_ranges_from_buckets(self):
        """
        Build per-training sync bucket (start, stop) ranges from self.buckets

        After this, self.sync_bucket_ranges[t_idx] will be a list of
        (start, stop) tuples in absolute frame indices for training t_idx.
        """
        self.sync_bucket_ranges = []

        for t_idx in range(len(self.trns)):
            b = self.buckets[t_idx]
            # b[0] is fi (start), later entries are bucket end frames; may contain NaNs
            if len(b) == 0 or np.isnan(b[0]):
                self.sync_bucket_ranges.append([])
                continue

            ranges = []
            start = int(b[0])
            for end in b[1:]:
                if np.isnan(end):
                    break  # remaining buckets are unused / padded
                end = int(end)
                if end <= start:
                    continue
                ranges.append((start, end))
                start = end

            self.sync_bucket_ranges.append(ranges)

    # returns number of rewards by bucket; fiCount can be used to make
    #  counting start later than fi
    def _countOnByBucket(
        self, fi, la, df, calc=False, ctrl=False, f=None, fiCount=None, record=False
    ):
        nOns, fi0 = [], fi
        while fi + df <= la:
            nOns.append(
                self._countOn(
                    fi if fiCount is None else max(fi, fiCount), fi + df, calc, ctrl, f
                )
            )
            fi += df
            if record:
                self.buckets[-1].append(fi)
        if fiCount is None:
            no = self._countOn(fi0, fi, calc, ctrl, f)
            assert np.isnan(no) or sum(nOns) == no
        return nOns

    # returns frame index of first reward in the given frame index range
    def _idxFirstOn(self, fi, la, calc, ctrl, f=0):
        on = util.inRange(self._getOn(None, calc, ctrl, f), fi, la)
        return on[0] if len(on) else None

    # returns frame index of first frame where fly 0 is on control side (across
    #  midline) in the given frame range
    def _idxFirstCtrlSide(self, fi, la, trn):
        assert trn.hasSymCtrl()
        if MIDLINE_XING2:
            tc, cc = trn.circles()[:2]
            assert util.distance(tc, cc) > 2 * trn.r
            xy = (self.trx[0].x[fi:la], self.trx[0].y[fi:la])
            onCs = util.distances(xy, pnt=cc) < util.distances(xy, pnt=tc)
        else:
            # y-coordinate-based calculation which requires horizontal midline.
            # there can be small differences (due to rounding) compared to new
            #  calculation; kept this around since it was used for the 2019 paper.

            yc, ym, ys = trn.circles()[0][1], trn.cntr[1], self.trx[0].y[fi:la]
            assert abs(yc - ym) > trn.r
            onCs = ys > ym if yc < ym else ys < ym
        idx = np.argmax(onCs)
        return fi + idx if onCs[idx] else None

    # returns whether the first reward in first bucket for fly 0 is control
    def _firstRewardCtrl(self, fi, la, df):
        if fi is None or fi + df > la:  # consistent with _countOnByBucket()
            return None
        calc = True
        ic, inc = (self._idxFirstOn(fi, fi + df, calc, ctrl) for ctrl in (True, False))
        return (
            (None if inc is None else 0)
            if ic is None
            else (1 if inc is None else int(ic < inc))
        )

    # returns whether fly 0 crossed midline before first reward in first bucket
    def _xedMidlineBefore(self, fi, la, df, trn):
        if fi is None or fi + df > la or not trn.hasSymCtrl():
            # consistent with _countOnByBucket()
            return None
        on1 = self._idxFirstOn(fi, fi + df, calc=True, ctrl=False)
        im = self._idxFirstCtrlSide(fi, fi + df, trn)
        return (
            (None if on1 is None else 0)
            if im is None
            else (1 if on1 is None else int(im < on1))
        )

    # appends n of the given values to "to"
    def _append(self, to, vals, f=0, n=2):
        if np.isscalar(vals) or vals is None:
            n, vals = 1, [vals]
        else:
            n = int(n)
        t = (
            n * (np.nan,)
            if self._bad(f)
            else tuple(vals[:n]) + (n - len(vals)) * (np.nan,)
        )
        assert len(t) == n
        to.append(t)

    def _min2f(self, m):
        return util.intR(m * 60 * self.fps)

    def _f2min(self, a):
        return a / (60 * self.fps)

    def _f2s(self, a):
        return a / self.fps

    def _f2ms(self, a):
        return util.time2str(a / self.fps, "%M:%S", utc=True)

    def _vals(self, vals, f):
        return "trajectory bad" if self._bad(f) else vals

    def _printBucketVals(self, vs, f, msg=None, nParen=0, prec=None):
        """
        Prints bucket values or a placeholder message.

        This method prints values representing bucket contents or a placeholder message if the
        trajectory is marked as 'bad'. It formats and prints the provided values `vs` as a comma-separated
        list, with optional precision formatting specified by the `prec` parameter. The `msg` parameter,
        if provided, serves as a prefix to the printed values.

        Parameters:
        - vs (list): A list of values representing bucket contents or data to be printed.
        - f (int or None): The index of the trajectory being processed, or None if unspecified.
        - msg (str or None): Optional message prefix to be printed along with the values.
        - nParen (int): The number of values to be enclosed in parentheses.
        - prec (int or None): Optional precision for formatting numerical values.

        Note:
        - If the trajectory is marked as 'bad' (via the `_bad` method), a placeholder message indicating
          absence of full bucket data is printed instead of the actual values.
        """
        if prec is not None:
            frm = "%%.%df" % prec
            vs = [frm % v for v in vs]
        vs = ["(%s)" % v if i < nParen else v for i, v in enumerate(vs)]
        print(
            "  %s%s"
            % (
                "%s: " % msg if msg else "",
                self._vals(util.join(", ", vs, 10) if vs else "no full bucket", f),
            )
        )

    def _rewardType(self, calc, ctrl, f):
        """
        Generates a label indicating reward type based on calculation mode and control status.

        This method generates a label indicating the reward type based on the calculation mode
        (`calc`) and control status (`ctrl`) provided. The label distinguishes between actual,
        calculated, and control rewards and includes additional information if specified.

        Parameters:
        - calc (bool): Flag indicating whether the reward is calculated.
        - ctrl (bool): Flag indicating whether the reward is from the control group.
        - f (int or None): The index of the trajectory being processed, or None if unspecified.

        Returns:
        - str: A string representing the reward type label, including calculation mode and
          control status information if applicable.
        """
        return "%s%s" % (cVsA(calc, ctrl), " %s" % flyDesc(f) if calc or ctrl else "")

    # returns bucket length in frames as int
    def _numRewardsMsg(self, sync, silent=False):
        blm = self.opts.syncBucketLenMin if sync else self.opts.postBucketLenMin
        if silent == False:
            print(
                "\nnumber%s rewards by %s bucket (%s min):"
                % (
                    "" if sync else " " + cVsA_l(True),
                    "sync" if sync else "post",
                    util.formatFloat(blm, 1),
                )
            )
        return self._min2f(blm)

    # default: skip frame of first reward
    def _syncBucket(self, trn, df=np.nan, skip=1):
        on = self._getOn(trn)  # sync buckets determined using actual rewards
        fi = on[0] + skip if len(on) else None
        if SYNC_CTRL:
            fi = (
                fi
                if fi is None
                else util.noneadd(
                    self._idxFirstOn(fi, trn.stop, calc=True, ctrl=True), skip
                )
            )
        n = np.ceil(trn.len() / df - 0.01).astype(int)
        return fi, n, on

    def _trainingRewardSync(self):
        """Counting policy shared by training PI and per-bucket reward metrics."""
        name = getattr(self.opts, "reward_pi_sync", None)
        return RI_START if name is None else ST[name]

    # returns SyncType (tp)-dependent frame index in the given frame index range
    # skip applies to control entries and post-training reward entries
    def _idxSync(self, tp, trn, fi, la, skip=1):
        if tp is ST.fixed or fi is None or np.isnan(fi):
            return fi

        # During training, establish the counting offset once from the initial
        # sync-bucket origin. Reapplying it to a later analysis window can
        # discard valid entries. Post-training synchronization has its own origin.
        if fi < trn.stop:
            df = self._numRewardsMsg(True, silent=True)
            first_sync_start, _, _ = self._syncBucket(trn, df)
            assert fi == first_sync_start, (
                "Training synchronization must start at the first sync-bucket "
                f"origin ({first_sync_start}); received {fi}. "
                "Do not resynchronize a selected analysis window."
            )

            if tp is ST.reward:
                # _syncBucket() already starts after the first actual reward.
                # Do not skip the next calculated reward or wait for control.
                return fi

        if tp is ST.reward:
            return util.noneadd(self._idxFirstOn(fi, la, calc=True, ctrl=False), skip)

        if tp is ST.control or not trn.hasSymCtrl():
            return util.noneadd(self._idxFirstOn(fi, la, calc=True, ctrl=True), skip)
        else:
            assert tp is ST.midline
            return self._idxFirstCtrlSide(fi, la, trn)

    # returns start frame of first post bucket
    def _postSyncBucket(self, trn, skip=1):
        return self._idxSync(POST_SYNC, trn, trn.stop, trn.postStop, skip)

    # - - -

    # number of rewards by bucket
    def byBucket(self):
        if self.rectangle:
            self.numRewards = [  # only tracking real rewards (not calc)
                [[]]  # no control rewards
            ]
        tnOn = 0
        for i, t in enumerate(self.trns):
            df = t.len() / self.opts.numBuckets
            if self.opts.showByBucket:
                if i == 0:
                    print("number rewards: (bucket: %s)" % frame2hm(df, self.fps))
                print(t.name())
            la, nOns = t.start, []
            for i in range(self.opts.numBuckets):
                fi, la = la, t.start + util.intR((i + 1) * df)
                nOns.append(self._countOn(fi, la))
            snOn = sum(nOns)
            assert la == t.stop and self._countOn(t.start, t.stop) == snOn
            tnOn += snOn
            if self.opts.showByBucket:
                print("  %s  (sum: %d)" % (", ".join(map(str, nOns)), snOn))
            if self.rectangle:
                self.numRewards[0][0].append(nOns)
        print(
            "total rewards training: %d, non-training: %d" % (tnOn, len(self.on) - tnOn)
        )
        self.totalTrainingNOn = tnOn

    # number of rewards by sync bucket
    def bySyncBucket(self):
        df = self._numRewardsMsg(True)
        self.numRewards = [[[]], [[], []]]  # idxs: calc, ctrl
        self.numRewardsTot = [[[]], [[], []]]
        self.reward_exclusion_mask = [
            [[False for _ in range(int((t.stop - t.start) / df))] for _ in self.flies]
            for t in self.trns
        ]
        self.rewardPI, self.rewardPITrns = [], []
        self.firstRewardCtrl, self.xedMidlineBefore = [], []
        self.buckets = []
        for t in self.trns:
            print(t.name())
            fi, n, on = self._syncBucket(t, df)
            self.buckets.append([fi if fi is not None else np.nan])
            la = min(t.stop, int(t.start + n * df))
            fiRi = util.none2val(self._idxSync(self._trainingRewardSync(), t, fi, la), la)
            self.rewardPITrns.append(t)
            self._append(self.firstRewardCtrl, self._firstRewardCtrl(fi, la, df))
            self._append(self.xedMidlineBefore, self._xedMidlineBefore(fi, la, df, t))
            for calc, f in ((False, None), (True, 0), (True, 1)):
                if self.noyc and f == 1:
                    continue
                for ctrl in (False, True) if calc else (False,):
                    nOns = (
                        []
                        if fi is None
                        else self._countOnByBucket(
                            fi,
                            la,
                            df,
                            calc,
                            ctrl,
                            f,
                            fiRi if calc else None,
                            record=(not calc and not ctrl),
                        )
                    )

                    mask = self.reward_exclusion_mask[t.n - 1][f or 0]
                    actual = len(self.buckets[-1]) - 1
                    if len(mask) > actual:
                        mask[actual:] = [True] * (len(mask) - actual)

                    if len(self.buckets[-1]) - 1 < n:
                        self.buckets[-1].extend(
                            [np.nan] * int(n - len(self.buckets[-1]) + 1)
                        )

                    self._printBucketVals(nOns, f, msg=self._rewardType(calc, ctrl, f))
                    self._append(self.numRewards[calc][ctrl], nOns, f)
                    self._append(self.numRewardsTot[calc][ctrl], nOns, f, len(nOns))
                    if ctrl:
                        pis = util.prefIdx(nOnsP, nOns, n=self.opts.piTh)
                        self._printBucketVals(pis, f, msg="  PI", prec=2)
                        self._append(self.rewardPI, pis, f, n=n)
                        for b_idx, pi_val in enumerate(pis):
                            if np.isnan(pi_val):
                                self.reward_exclusion_mask[t.n - 1][f][b_idx] = True
                    nOnsP = nOns
        self._build_sync_bucket_ranges_from_buckets()

    # distance traveled or maximum distance reached between (actual) rewards
    #  by sync bucket
    # notes:
    # * reward that starts sync bucket included here (skip=0) so that
    #  distance to the next reward is included in average; this differs from
    #  bySyncBucket() but matches byActualReward()
    # * also used for "open loop" analysis, where sync buckets equal buckets
    def bySyncBucket2(self, maxD=False):
        hdr = "\naverage %s between actual rewards by %sbucket:" % (
            "maximum distance reached" if maxD else "distance traveled",
            "" if self.opts.ol else "sync ",
        )
        print(hdr)
        self.bySB2Header, self.bySB2 = hdr, []
        df = self._min2f(self.opts.syncBucketLenMin)
        for t in self.trns:
            print(t.name())
            fi, n, on = self._syncBucket(t, df, skip=0)
            assert not self.opts.ol or fi == t.start
            la = min(t.stop, int(t.start + n * df))
            nOns, adb = [], [[], []]
            if fi is not None:
                nOns1 = self._countOnByBucket(fi, la, df)
                while fi + df <= la:
                    onb = util.inRange(on, fi, fi + df)
                    nOn = len(onb)
                    for f in self.flies:
                        if maxD:
                            maxDs = []
                            for i, f1 in enumerate(onb[:-1]):
                                xy = self.trx[f].xy(f1, onb[i + 1])
                                maxDs.append(np.max(util.distances(xy, True)))
                            adb[f].append(
                                np.nan if nOn < self.opts.adbTh else np.mean(maxDs)
                            )
                        else:
                            adb[f].append(
                                np.nan
                                if nOn < self.opts.adbTh
                                else self.trx[f].distTrav(onb[0], onb[-1]) / (nOn - 1)
                            )
                    nOns.append(len(onb))
                    fi += df
                assert nOns == nOns1
            for f in self.flies:
                self._printBucketVals(adb[f], f, msg=flyDesc(f), prec=1)
                self._append(self.bySB2, adb[f], f, n=n if self.opts.ol else n - 1)
        self.buckets = np.array(self.buckets)

    def bySyncBucketRewardLV(self):
        """
        For each sync-bucket, compute local variation (LV) of reward timing
        within that bucket, using reward inter-event intervals.

        Results in self.syncRewardLV: a list (per training) of dicts with 'exp'
        and optionally 'ctrl' keys mapping to LV values per sync bucket.
        """
        df = self._numRewardsMsg(True, silent=True)
        self.syncRewardLV = []
        if df is None or df <= 0:
            return

        def _lv_from_reward_frames(rf: np.ndarray) -> float:
            # rf: sorted reward frames inside a bucket
            if rf is None:
                return np.nan
            rf = np.asarray(rf, dtype=float)
            rf = rf[np.isfinite(rf)]
            rf = np.unique(rf)
            if rf.size < 3:
                return np.nan  # need >= 3 rewards -> >= 2 adjacent intervals
            rf = np.sort(rf)

            d = np.diff(rf)  # intervals (frames); using seconds would be identical
            if d.size < 2:
                return np.nan

            d1 = d[:-1]
            d2 = d[1:]
            denom = d1 + d2
            # Guard against pathological zeros (duplicate reward frames)
            with np.errstate(divide="ignore", invalid="ignore"):
                frac = ((d2 - d1) ** 2) / (denom**2)
                lv = 3.0 * np.nanmean(frac)

            if not np.isfinite(lv):
                return np.nan
            return float(lv)

        for trn in self.trns:
            fi, n_buckets, _ = self._syncBucket(trn, df)
            n_buckets = int(n_buckets)
            this_training = {}

            if fi is None:
                for fly_key in ("exp", "ctrl"):
                    this_training[fly_key] = [np.nan for _ in range(n_buckets)]
                self.syncRewardLV.append(this_training)
                continue

            starts = [int(fi + k * df) for k in range(n_buckets)]
            ends = [s + df for s in starts]
            la = min(trn.stop, int(trn.start + n_buckets * df))
            buckets = [(s, e) for s, e in zip(starts, ends) if e <= la]

            for fly_key, fly_idx in (("exp", 0),) + (
                (("ctrl", 1),) if len(self.trx) > 1 else ()
            ):
                if self.trx[fly_idx]._bad:
                    this_training[fly_key] = [np.nan] * n_buckets
                    continue

                # "real rewards" (LED pulse frames)
                rf_all = self._getOn(trn, calc=False, f=fly_idx)
                if rf_all is None:
                    this_training[fly_key] = [np.nan] * n_buckets
                    continue
                rf_all = np.asarray(rf_all, dtype=float)
                if rf_all.size == 0:
                    this_training[fly_key] = [np.nan] * n_buckets
                    continue
                rf_all = rf_all[np.isfinite(rf_all)]
                # Restrict to training window (extra safety)
                rf_all = rf_all[(rf_all >= trn.start) & (rf_all < trn.stop)]

                lv_vals = []
                for s, e in buckets:
                    rf_b = rf_all[(rf_all >= s) & (rf_all < e)]
                    lv_vals.append(_lv_from_reward_frames(rf_b))

                missing = n_buckets - len(lv_vals)
                if missing > 0:
                    lv_vals.extend([np.nan] * missing)

                this_training[fly_key] = lv_vals

            self.syncRewardLV.append(this_training)

    def bySyncBucketWallContactPct(self, verbose: bool = False):
        """
        For each training sync bucket, compute fraction of frames where the fly
        is in contact with the wall.

        Stores:
          self.syncWallPct: list (per training) of dicts with keys 'exp' and optionally 'ctrl',
                            each mapping to a list[float] of length nb (NaN if unavailable)
        Assumes wall contact analysis has already run (runBoundaryContactAnalyses()).
        """
        if verbose:
            print("\n% time contacting wall by sync bucket:")

        df = self._numRewardsMsg(True, silent=True)

        self.syncWallPct = []

        n_flies = min(len(self.trx), 2)
        fly_keys = ("exp", "ctrl")

        for trn in self.trns:
            fi, n_buckets, _ = self._syncBucket(trn, df)
            n_buckets = int(n_buckets or 0)

            this_training = {}

            if verbose:
                print(trn.name())

            # If no full buckets, keep consistent structure (NaNs)
            if fi is None or n_buckets == 0:
                for fly_idx in range(n_flies):
                    this_training[fly_keys[fly_idx]] = [np.nan] * n_buckets
                    if verbose:
                        print(f"  {flyDesc(fly_idx)}: no full buckets")
                self.syncWallPct.append(this_training)
                continue

            starts = [int(fi + k * df) for k in range(n_buckets)]
            complete = [(trn.stop - s) >= df for s in starts]
            ends = [s + df for s in starts]

            for fly_idx in range(n_flies):
                fly_key = fly_keys[fly_idx]
                traj = self.trx[fly_idx]

                # bad trajectory → all NaN
                if getattr(traj, "_bad", False) or traj.bad():
                    this_training[fly_key] = [np.nan] * n_buckets
                    if verbose:
                        print(f"  {flyDesc(fly_idx)}: bad trajectory")
                    continue

                mask = self._extract_wall_contact_mask(traj)
                if mask is None:
                    # wall not computed or cleaned → NaNs
                    this_training[fly_key] = [np.nan] * n_buckets
                    if verbose:
                        print(f"  {flyDesc(fly_idx)}: no wall contact mask")
                    continue

                # Compute per bucket fraction
                vals = [np.nan] * n_buckets
                n_mask = int(mask.shape[0])

                for b_idx, (s, e) in enumerate(zip(starts, ends)):
                    if not complete[b_idx]:
                        continue

                    # Clamp to mask bounds defensively
                    s2 = max(0, min(int(s), n_mask))
                    e2 = max(0, min(int(e), n_mask))
                    if e2 <= s2:
                        continue

                    # fraction of frames contacting wall
                    vals[b_idx] = float(mask[s2:e2].mean())

                this_training[fly_key] = vals

                if verbose:
                    disp = [v * 100 if np.isfinite(v) else np.nan for v in vals]
                    self._printBucketVals(disp, f=fly_idx, msg=flyDesc(fly_idx), prec=1)

            self.syncWallPct.append(this_training)

    def _iter_between_reward_segment_com(
        self,
        trn,
        fly_idx: int,
        *,
        fi: int,
        df: int,
        n_buckets: int,
        complete: list[bool],
        relative_to_reward: bool,
        per_segment_min_meddist_mm: float,
        exclude_wall: bool,
        wc=None,
        exclude_nonwalk: bool = False,
        nonwalk_mask=None,
        min_walk_frames: int = 2,
        dist_stats: tuple[str, ...] = ("median",),
        exclude_reward_endpoints: bool = False,
        debug: bool = False,
        yield_skips: bool = False,
    ) -> "Iterator[BetweenRewardSegmentCOM]":
        """
        Yield per-between-reward-segment COM vectors (in mm) assigned to sync buckets.

        Bucketing is based on the sync bucket with the greatest frame overlap
        with the segment interval used for the measurement. Exact ties are
        assigned to the earlier bucket.

        Filters (matching the sync-bucket COM calculation):
          - segment must contain at least 1 frame after endpoint handling
          - bucket must be complete
          - optional wall-contact exclusion (any wc[s:e] == True)
          - optional non-walking frame exclusion:
              - drop frames where nonwalk_mask==True (mask is windowed to [fi, fi+n_win))
              - require at least min_walk_frames remaining
          - optional median-distance filter (meddist_mm > threshold)
          - mean x/y must be finite
        """
        # Normalize requested distance stats
        ds = tuple(str(x).lower().strip() for x in (dist_stats or ()))
        need_max = ("max" in ds) or ("maxdist" in ds) or ("max_d" in ds)

        traj = self.trx[fly_idx]
        on = self._getOn(trn, False, f=fly_idx)
        if on is None or len(on) < 2:
            return

        cx, cy, _ = trn.circles(fly_idx)[0]
        px_per_mm = self.xf.fctr * self.ct.pxPerMmFloor()

        # threshold in px for direct comparison with dx/dy in px
        min_med_mm = float(per_segment_min_meddist_mm or 0.0)
        min_med_px = min_med_mm * px_per_mm

        def _detail_dict(
            i: int, s: int, e: int, b_idx: int
        ) -> Optional[Dict[str, Any]]:
            if not debug:
                return None
            return {
                "i": int(i),
                "s": int(s),
                "e": int(e),
                "b_idx": int(b_idx),
                "n_frames": int(e - s),
            }

        def _make_skip(
            i: int, s: int, e: int, b_idx: int, why: str
        ) -> BetweenRewardSegmentCOM:
            return BetweenRewardSegmentCOM(
                b_idx=b_idx,
                s=s,
                e=e,
                mx_mm=float("nan"),
                my_mm=float("nan"),
                mag_mm=float("nan"),
                med_d_mm=float("nan"),
                max_d_mm=float("nan"),
                max_d_i=None,
                detail=_detail_dict(i, s, e, b_idx),
                why=why,
            )

        for i in range(len(on) - 1):
            s = int(on[i])
            e = int(on[i + 1])

            # Choose segment frame interval
            # default: [s, e) (includes start reward frame, excludes end reward frame)
            # symmetric mode: (s, e) implemented as [s+1, e-1)
            s_seg = s + 1 if exclude_reward_endpoints else s
            e_seg = e - 1 if exclude_reward_endpoints else e

            # too short (need at least 1 frame after endpoint handling)
            if e_seg <= s_seg:
                b_idx = int((s - fi) // df)
                if b_idx < 0 or b_idx >= n_buckets or not complete[b_idx]:
                    continue
                if yield_skips:
                    why = (
                        "too_short_excl_endpoints"
                        if exclude_reward_endpoints
                        else "too_short"
                    )
                    yield _make_skip(i, s, e, b_idx, why)
                continue

            # Assign to the bucket containing the greatest number of segment
            # frames. Iterating in ascending order and replacing only on a
            # strictly greater overlap makes exact ties go to the earlier bucket.
            first_b_idx = int((s_seg - fi) // df)
            last_b_idx = int(((e_seg - 1) - fi) // df)
            b_idx = first_b_idx
            greatest_overlap = -1
            for candidate in range(first_b_idx, last_b_idx + 1):
                bucket_start = fi + candidate * df
                bucket_stop = bucket_start + df
                overlap = max(
                    0,
                    min(e_seg, bucket_stop) - max(s_seg, bucket_start),
                )
                if overlap > greatest_overlap:
                    b_idx = candidate
                    greatest_overlap = overlap

            if b_idx < 0 or b_idx >= n_buckets:
                continue
            if not complete[b_idx]:
                continue

            # wall-contact filter
            if exclude_wall and wc is not None:
                # wc is assumed to be windowed so index (frame - fi) is valid (e.g. [fi, fi+n_win))
                s2 = max(0, min(s_seg - fi, len(wc)))
                e2 = max(0, min(e_seg - fi, len(wc)))
                if e2 > s2 and np.any(wc[s2:e2]):
                    if yield_skips:
                        yield _make_skip(i, s, e, b_idx, "wall_contact")
                    continue

            xs = traj.x[s_seg:e_seg]
            ys = traj.y[s_seg:e_seg]
            if xs.size == 0:
                if yield_skips:
                    yield _make_skip(i, s, e, b_idx, "empty_xy")
                continue
            # Track absolute frame indices alongside xs/ys so we can return max-distance frame.
            idx = np.arange(s_seg, e_seg, dtype=int)

            # Optional: drop non-walking frames *within* the segment
            if exclude_nonwalk and nonwalk_mask is not None:
                # nonwalk_mask is window-aligned: index by (frame - fi)
                s2 = max(0, min(s - fi, len(nonwalk_mask)))
                e2 = max(0, min(e - fi, len(nonwalk_mask)))
                if e2 > s2:
                    keep = ~np.asarray(
                        nonwalk_mask[s2:e2], dtype=bool
                    )  # keep walking frames
                else:
                    keep = None

                if keep is not None:
                    # Align keep length to xs/ys length in case of clamping
                    L = int(min(xs.size, keep.size))
                    if L <= 0:
                        if yield_skips:
                            yield _make_skip(i, s, e, b_idx, "nonwalk_empty")
                        continue
                    xs = xs[:L]
                    ys = ys[:L]
                    idx = idx[:L]
                    keep = keep[:L]

                    # also require finite xy (nan-safe ops are used, but if everything is
                    # NaN after masking, bail)
                    if keep.any():
                        xs = xs[keep]
                        ys = ys[keep]
                        idx = idx[keep]
                    else:
                        xs = xs[:0]
                        ys = ys[:0]
                        idx = idx[:0]

                    if xs.size < int((max(1, min_walk_frames))):
                        if yield_skips:
                            yield _make_skip(i, s, e, b_idx, "too_few_walk_frames")
                        continue

            # After optional filtering, require some finite data
            if xs.size == 0:
                if yield_skips:
                    yield _make_skip(i, s, e, b_idx, "empty_after_nonwalk")
                continue
            fin_xy = np.isfinite(xs) & np.isfinite(ys)
            if not fin_xy.any():
                if yield_skips:
                    yield _make_skip(i, s, e, b_idx, "all_nan_xy")
                continue

            xs = xs[fin_xy]
            ys = ys[fin_xy]
            idx = idx[fin_xy]

            dx = xs - cx
            dy = ys - cy
            d = np.hypot(dx, dy)
            # Median distance (used for filtering; also exported as med_d_mm)
            med_d = np.nanmedian(d)
            if not np.isfinite(med_d):
                if yield_skips:
                    yield _make_skip(i, s, e, b_idx, "meddist_nan")
                continue
            if min_med_px > 0 and med_d <= min_med_px:
                if yield_skips:
                    yield _make_skip(i, s, e, b_idx, "meddist_filtered")
                continue

            # Optional max distance (only computed when requested)
            if need_max:
                # d should be finite after fin_xy, but we keep nan-safe behavior anyway.
                # Use argmax on the surviving samples, then map back via idx[].
                # If d has any NaN (unexpected), fall back to nanargmax semantics.
                try:
                    k = int(np.argmax(d))
                except Exception:
                    k = int(np.nanargmax(d))
                max_d = float(d[k])
                max_d_i = int(idx[k]) if (0 <= k < idx.size) else None
            else:
                max_d = float("nan")
                max_d_i = None

            mx = np.nanmean(xs)
            my = np.nanmean(ys)
            if not (np.isfinite(mx) and np.isfinite(my)):
                if yield_skips:
                    yield _make_skip(i, s, e, b_idx, "mean_nan")
                continue
            if relative_to_reward:
                mx -= cx
                my -= cy

            mx_mm = mx / px_per_mm
            my_mm = my / px_per_mm
            mag_mm = float(np.hypot(mx_mm, my_mm))
            med_d_mm = float(med_d / px_per_mm)
            max_d_mm = float(max_d / px_per_mm) if np.isfinite(max_d) else float("nan")

            yield BetweenRewardSegmentCOM(
                b_idx=b_idx,
                s=s,
                e=e,
                mx_mm=float(mx_mm),
                my_mm=float(my_mm),
                mag_mm=mag_mm,
                med_d_mm=med_d_mm,
                max_d_mm=max_d_mm,
                max_d_i=max_d_i,
                detail=_detail_dict(i, s, e, b_idx),
                why=None,
            )

    def bySyncBucketCOM(
        self,
        relative_to_reward=True,
        store_mag=True,
        verbose=False,
        per_segment_min_meddist_mm=None,
    ):
        if verbose:
            rel = "relative to reward center" if relative_to_reward else "absolute"
            agg_msg = ", per-segment agg=mean_magnitude"
            print(f"\nCOM magnitude by sync bucket (mm) [{rel}{agg_msg}]:")
        df = self._numRewardsMsg(True, silent=True)

        self.syncCOM = []
        count_based_mag = bool(store_mag)
        if store_mag:
            self.syncCOMMag = []
        if count_based_mag:
            self.syncCOMMagN = []
        elif hasattr(self, "syncCOMMagN"):
            delattr(self, "syncCOMMagN")

        if getattr(self.opts, "com_sli_debug", False):
            self.syncCOMMag_reason = (
                []
            )  # list[training] -> dict fly_key -> list[int reason per bucket]
            self.syncCOMMag_detail = (
                []
            )  # list[training] -> dict fly_key -> list[dict or None per bucket]

        n_flies = 2 if len(self.trx) > 1 else 1
        fly_keys = ("exp", "ctrl")  # storage keys (stable)

        exclude_wall = bool(getattr(self.opts, "com_exclude_wall_contact", False))
        warned_missing_wc = [False]

        for trn in self.trns:
            fi, n_buckets, _ = self._syncBucket(trn, df)
            n_buckets = int(n_buckets or 0)

            this_training = {}
            this_training_mag = {} if store_mag else None
            this_training_mag_n = {} if count_based_mag else None
            this_training_reason = (
                {} if getattr(self.opts, "com_sli_debug", False) else None
            )
            this_training_detail = (
                {} if getattr(self.opts, "com_sli_debug", False) else None
            )

            if verbose:
                print(trn.name())

            if fi is None:
                # No full buckets → store NaNs, print "no full bucket" in consistent style
                for fly_idx in range(n_flies):
                    fly_key = fly_keys[fly_idx]
                    this_training[fly_key] = [(np.nan, np.nan)] * n_buckets
                    if store_mag:
                        this_training_mag[fly_key] = [np.nan] * n_buckets
                        if verbose:
                            self._printBucketVals(
                                [], f=fly_idx, msg=flyDesc(fly_idx), prec=3
                            )
                    if count_based_mag:
                        this_training_mag_n[fly_key] = [0] * n_buckets
                    if getattr(self.opts, "com_sli_debug", False):
                        this_training_reason[fly_key] = [
                            COMR_NO_FULL_BUCKETS
                        ] * n_buckets
                        this_training_detail[fly_key] = [
                            {"why": "no_full_buckets"} for _ in range(n_buckets)
                        ]

                self.syncCOM.append(this_training)
                if store_mag:
                    self.syncCOMMag.append(this_training_mag)
                if count_based_mag:
                    self.syncCOMMagN.append(this_training_mag_n)
                if getattr(self.opts, "com_sli_debug", False):
                    self.syncCOMMag_reason.append(this_training_reason)
                    self.syncCOMMag_detail.append(this_training_detail)
                continue

            starts = [int(fi + k * df) for k in range(n_buckets)]
            complete = [(trn.stop - s) >= df for s in starts]
            # We'll treat wc as windowed to [fi, fi + n_win), where n_win = n_buckets * df
            fi_i = int(fi)
            df_i = int(df)
            n_win = int(max(0, n_buckets * df_i))

            for fly_idx in range(n_flies):
                fly_key = fly_keys[fly_idx]
                traj = self.trx[fly_idx]

                if traj._bad:
                    this_training[fly_key] = [(np.nan, np.nan)] * n_buckets
                    if store_mag:
                        this_training_mag[fly_key] = [np.nan] * n_buckets
                        if verbose:
                            print(f"  {flyDesc(fly_idx)}: bad trajectory")
                    if count_based_mag:
                        this_training_mag_n[fly_key] = [0] * n_buckets
                    if getattr(self.opts, "com_sli_debug", False):
                        this_training_reason[fly_key] = [COMR_BAD_TRAJ] * n_buckets
                        this_training_detail[fly_key] = [
                            {"why": "bad_traj"} for _ in range(n_buckets)
                        ]
                    continue

                wc = build_wall_contact_mask_for_window(
                    self,
                    traj.f,
                    fi=int(fi_i),
                    n_frames=int(n_win),
                    enabled=bool(exclude_wall),
                    warned_missing_wc=warned_missing_wc,
                    log_tag="com",
                )

                com_vals = []
                mag_vals = [] if store_mag else None
                mag_ns = [0] * n_buckets if count_based_mag else None

                agg_mode = "mean_magnitude"

                on = self._getOn(trn, False, f=fly_idx)
                if on is None or len(on) < 2:
                    if verbose:
                        print(
                            f"  {flyDesc(fly_idx)}: insufficient rewards for segments"
                        )
                    this_training[fly_key] = [(np.nan, np.nan)] * n_buckets
                    if store_mag:
                        this_training_mag[fly_key] = [np.nan] * n_buckets
                    if count_based_mag:
                        this_training_mag_n[fly_key] = [0] * n_buckets

                    if getattr(self.opts, "com_sli_debug", False):
                        this_training_reason[fly_key] = [
                            COMR_INSUFF_REWARDS
                        ] * n_buckets
                        this_training_detail[fly_key] = [
                            {"why": "insufficient_rewards"}
                            for _ in range(n_buckets)
                        ]
                    continue

                # collect per-segment COM vectors per bucket
                seg_vecs = [
                    [] for _ in range(n_buckets)
                ]  # each entry: list of (mx_mm, my_mm)

                bucket_stats = [
                    dict(
                        n_segments_total=0,
                        n_segments_used=0,
                        n_excluded_pair=0,
                        n_too_short=0,
                        n_too_short_excl_endpoints=0,
                        n_meddist_nan=0,
                        n_meddist_filtered=0,
                        n_wall_contact_filtered=0,
                        n_empty_xy=0,
                        n_all_nan_x_or_y=0,
                        n_mean_nan=0,
                    )
                    for _ in range(n_buckets)
                ]

                min_med_mm = per_segment_min_meddist_mm
                if min_med_mm is None:
                    min_med_mm = 0.0

                for seg in self._iter_between_reward_segment_com(
                    trn,
                    fly_idx,
                    fi=int(fi),
                    df=int(df),
                    n_buckets=int(n_buckets),
                    complete=complete,
                    relative_to_reward=relative_to_reward,
                    per_segment_min_meddist_mm=float(min_med_mm),
                    exclude_wall=exclude_wall,
                    wc=wc,
                    exclude_reward_endpoints=bool(
                        getattr(
                            self.opts, "btw_rwd_com_exclude_reward_endpoints", False
                        )
                    ),
                    debug=bool(getattr(self.opts, "com_sli_debug", False)),
                    yield_skips=True,
                ):
                    b_idx = seg.b_idx
                    bucket_stats[b_idx]["n_segments_total"] += 1

                    if seg.why is None:
                        bucket_stats[b_idx]["n_segments_used"] += 1
                        seg_vecs[b_idx].append((seg.mx_mm, seg.my_mm, seg.mag_mm))
                    else:
                        if seg.why == "too_short":
                            bucket_stats[b_idx]["n_too_short"] += 1
                        elif seg.why == "too_short_excl_endpoints":
                            bucket_stats[b_idx]["n_too_short_excl_endpoints"] += 1
                        elif seg.why == "wall_contact":
                            bucket_stats[b_idx]["n_wall_contact_filtered"] += 1
                        elif seg.why == "meddist_nan":
                            bucket_stats[b_idx]["n_meddist_nan"] += 1
                        elif seg.why == "meddist_filtered":
                            bucket_stats[b_idx]["n_meddist_filtered"] += 1
                        elif seg.why == "all_nan_x_or_y":
                            bucket_stats[b_idx]["n_all_nan_x_or_y"] += 1
                        elif seg.why == "empty_xy":
                            bucket_stats[b_idx]["n_empty_xy"] += 1
                        elif seg.why == "mean_nan":
                            bucket_stats[b_idx]["n_mean_nan"] += 1

                # Average per-segment COM magnitudes within each bucket.
                com_vals = []
                mag_vals = [] if store_mag else None
                mag_ns = [] if count_based_mag else None
                reasons = []
                details = []
                min_segments = min_between_reward_sync_bucket_trajectories(self.opts)
                for b_idx in range(n_buckets):
                    st = bucket_stats[b_idx]
                    n_used = int(st["n_segments_used"])

                    if not complete[b_idx]:
                        com_vals.append((np.nan, np.nan))
                        if store_mag:
                            mag_vals.append(np.nan)
                        if count_based_mag:
                            mag_ns.append(0)
                        reasons.append(COMR_INCOMPLETE_BUCKET)
                        details.append(
                            {
                                "why": "incomplete_bucket",
                                "bucket": int(b_idx),
                                "bucket_start": int(starts[b_idx]),
                                "df": int(df),
                                "trn_stop": int(trn.stop),
                            }
                        )
                        continue

                    if seg_vecs[b_idx]:
                        v = np.asarray(seg_vecs[b_idx], dtype=float)
                        if n_used < min_segments:
                            com_vals.append((np.nan, np.nan))
                            if store_mag:
                                mag_vals.append(np.nan)
                            if count_based_mag:
                                mag_ns.append(n_used)
                            reasons.append(COMR_EMPTY_BUCKET)
                        else:
                            com_vals.append((np.nan, np.nan))
                            if store_mag:
                                mag_vals.append(float(np.nanmean(v[:, 2])))
                            if count_based_mag:
                                mag_ns.append(n_used)
                            reasons.append(COMR_OK)
                    else:
                        com_vals.append((np.nan, np.nan))
                        if store_mag:
                            mag_vals.append(np.nan)
                        if count_based_mag:
                            mag_ns.append(0)

                        # prioritize "strongest" failure signal
                        if st["n_segments_total"] == 0:
                            reason = COMR_EMPTY_BUCKET
                        elif st["n_wall_contact_filtered"] > 0:
                            reason = COMR_SEG_WALL_CONTACT_FILTER
                        elif st["n_meddist_filtered"] > 0:
                            reason = COMR_SEG_MEDDIST_FILTER
                        elif st["n_meddist_nan"] > 0:
                            reason = COMR_SEG_MEDDIST_NAN
                        elif st["n_all_nan_x_or_y"] > 0:
                            reason = COMR_SEG_ALL_NAN_X_OR_Y
                        elif st["n_empty_xy"] > 0:
                            reason = COMR_SEG_EMPTY_XY
                        elif st["n_mean_nan"] > 0:
                            reason = COMR_SEG_MEAN_NAN
                        elif st["n_excluded_pair"] > 0:
                            reason = COMR_EXCLUDED_PAIR
                        elif st["n_too_short_excl_endpoints"]:
                            reason = COMR_SEG_TOO_SHORT_EXCL_ENDPOINTS
                        else:
                            reason = COMR_SEG_TOO_SHORT

                        reasons.append(reason)
                    details.append(
                        {
                            "why": "per_segment",
                            "bucket": int(b_idx),
                            "agg_mode": str(agg_mode),
                            "min_med_mm": float(min_med_mm),
                            "min_between_reward_trajectories": int(min_segments),
                            **st,
                        }
                    )

                this_training[fly_key] = com_vals
                if store_mag:
                    this_training_mag[fly_key] = mag_vals
                if count_based_mag:
                    this_training_mag_n[fly_key] = mag_ns
                if store_mag:
                    if verbose:
                        self._printBucketVals(
                            mag_vals, f=fly_idx, msg=flyDesc(fly_idx), prec=3
                        )
                if getattr(self.opts, "com_sli_debug", False):
                    this_training_reason[fly_key] = reasons
                    this_training_detail[fly_key] = details

            self.syncCOM.append(this_training)
            if store_mag:
                self.syncCOMMag.append(this_training_mag)
            if count_based_mag:
                self.syncCOMMagN.append(this_training_mag_n)
            if getattr(self.opts, "com_sli_debug", False):
                self.syncCOMMag_reason.append(this_training_reason)
                self.syncCOMMag_detail.append(this_training_detail)

    def debugRewardLgTurns(self, max_examples_per_trn: int = 5):
        if not hasattr(self, "reward_lgturn_pathlen_mm") or not hasattr(
            self, "reward_lgturn_turn_start_frame"
        ):
            print("[reward-turn-debug] missing reward-anchored outputs")
            return

        for trn_i, trn in enumerate(self.trns):
            on = np.asarray(self._getOn(trn, calc=False, f=0), dtype=int)
            if on.size == 0:
                print(f"[reward-turn-debug] {trn.name()}: no rewards")
                continue

            window_ends = np.r_[on[1:], trn.stop]

            print(f"\n[reward-turn-debug] {trn.name()}  n_rewards={len(on)}")
            for fly_idx, fly_key in (
                ((0, "exp"), (1, "ctrl")) if len(self.trx) > 1 else ((0, "exp"),)
            ):
                if (
                    fly_idx >= len(self.trx)
                    or getattr(self.trx[fly_idx], "_bad", False)
                    or self.trx[fly_idx].bad()
                ):
                    print(f"  {fly_key}: bad trajectory")
                    continue

                vals = (
                    self.reward_lgturn_pathlen_mm[fly_idx][trn_i]
                    if trn_i < len(self.reward_lgturn_pathlen_mm[fly_idx])
                    else []
                )
                sts = (
                    self.reward_lgturn_turn_start_frame[fly_idx][trn_i]
                    if trn_i < len(self.reward_lgturn_turn_start_frame[fly_idx])
                    else []
                )

                n_eff = min(len(on), len(vals), len(sts))
                finite_mask = np.isfinite(np.asarray(vals[:n_eff], dtype=float))
                n_found = int(finite_mask.sum())

                print(f"  {fly_key}: turns_found={n_found}/{n_eff}")

                # show a few found examples
                shown = 0
                for j in range(n_eff):
                    if not finite_mask[j]:
                        continue
                    rf = int(on[j])
                    we = int(window_ends[j])
                    ts = int(sts[j]) if sts[j] is not None else -1
                    v = float(vals[j])

                    # invariant checks
                    if not (rf < ts < we):
                        print(
                            f"    WARNING: window violation at reward_idx={j}: rf={rf} ts={ts} we={we}"
                        )
                    if v < 0:
                        print(f"    WARNING: negative path_len at reward_idx={j}: {v}")

                    print(
                        f"    reward_idx={j} rf={rf} we={we} turn_st={ts} L_mm={v:.3f}"
                    )
                    shown += 1
                    if shown >= max_examples_per_trn:
                        break

    def bySyncBucketMeanRewardLgTurnPathLen(self):
        """
        For each sync bucket, compute the mean path length (mm) from a real reward
        (LED on frame) until the start of the first accepted large turn within that
        reward -> next-reward window.

        Uses:
            self.reward_lgturn_pathlen_mm[fly_idx][trn_i]  (aligned to real rewards)

        Stores:
            self.syncMeanRewardLgTurnPathLen: list (per training) of dicts with keys 'exp' and
                optionally 'ctrl', each mapping to per-bucket means (mm).
            self.syncMeanRewardLgTurnPathLenN: same shape, but counts of rewards-with-turn per bucket.
            self.syncNumRewardsPerBucket: list (per training) of per-bucket reward counts (shared schedule).
        """
        df = self._numRewardsMsg(True, silent=True)

        self.syncMeanRewardLgTurnPathLen = []
        self.syncMeanRewardLgTurnPathLenN = []
        self.syncNumRewardsPerBucket = []

        # Guard: reward-anchored analysis must have run
        if not hasattr(self, "reward_lgturn_pathlen_mm"):
            for trn in self.trns:
                fi, n_buckets, _ = self._syncBucket(trn, df)
                n_buckets = int(n_buckets or 0)
                self.syncMeanRewardLgTurnPathLen.append({"exp": [np.nan] * n_buckets})
                self.syncMeanRewardLgTurnPathLenN.append({"exp": [0] * n_buckets})
                self.syncNumRewardsPerBucket.append([0] * n_buckets)
            return

        fly_keys = ("exp", "ctrl") if len(self.trx) > 1 else ("exp",)

        for trn_i, trn in enumerate(self.trns):
            fi, n_buckets, _ = self._syncBucket(trn, df)
            n_buckets = int(n_buckets or 0)

            this_training = {}
            this_training_n = {}

            # Shared reward schedule for this training
            on = np.asarray(self._getOn(trn, calc=False, f=0), dtype=int)

            # If no buckets, keep consistent structure
            if fi is None or n_buckets == 0:
                for fly_key in fly_keys:
                    this_training[fly_key] = [np.nan] * n_buckets
                    this_training_n[fly_key] = [0] * n_buckets
                self.syncMeanRewardLgTurnPathLen.append(this_training)
                self.syncMeanRewardLgTurnPathLenN.append(this_training_n)
                self.syncNumRewardsPerBucket.append([0] * n_buckets)
                continue

            # Bucket boundaries + "full bucket" mask
            starts = [int(fi + k * df) for k in range(n_buckets)]
            complete = [(trn.stop - s) >= df for s in starts]

            # Reward counts per bucket (shared across flies)
            rewards_per_bucket = [0] * n_buckets
            for rf in on:
                if rf < fi or rf >= trn.stop:
                    continue
                b_idx = int((rf - fi) // df)
                if b_idx < 0 or b_idx >= n_buckets:
                    continue
                if not complete[b_idx]:
                    continue
                rewards_per_bucket[b_idx] += 1

            # Per-fly binning of path length values
            for fly_key, traj in (("exp", self.trx[0]),) + (
                (("ctrl", self.trx[1]),) if ("ctrl" in fly_keys) else ()
            ):
                fly_idx = 0 if fly_key == "exp" else 1

                if getattr(traj, "_bad", False) or traj.bad():
                    this_training[fly_key] = [np.nan] * n_buckets
                    this_training_n[fly_key] = [0] * n_buckets
                    continue

                # Fetch reward-aligned values (may be empty if analysis skipped for this fly)
                vals = []
                if fly_idx < len(self.reward_lgturn_pathlen_mm):
                    per_fly = self.reward_lgturn_pathlen_mm[fly_idx]
                    if trn_i < len(per_fly):
                        vals = per_fly[trn_i] or []

                # If lengths don't align, be defensive and only iterate the overlap
                n_eff = min(len(on), len(vals))

                sums = np.zeros(n_buckets, dtype=float)
                counts = np.zeros(n_buckets, dtype=int)

                for j in range(n_eff):
                    rf = int(on[j])
                    v = vals[j]

                    if rf < fi or rf >= trn.stop:
                        continue
                    b_idx = int((rf - fi) // df)
                    if b_idx < 0 or b_idx >= n_buckets:
                        continue
                    if not complete[b_idx]:
                        continue
                    if v is None or np.isnan(v):
                        continue

                    sums[b_idx] += float(v)
                    counts[b_idx] += 1

                means = [np.nan] * n_buckets
                ns = [0] * n_buckets
                for b_idx in range(n_buckets):
                    if not complete[b_idx]:
                        continue
                    if counts[b_idx] > 0:
                        means[b_idx] = sums[b_idx] / counts[b_idx]
                        ns[b_idx] = int(counts[b_idx])

                this_training[fly_key] = means
                this_training_n[fly_key] = ns

            self.syncMeanRewardLgTurnPathLen.append(this_training)
            self.syncMeanRewardLgTurnPathLenN.append(this_training_n)
            self.syncNumRewardsPerBucket.append(rewards_per_bucket)

    def bySyncBucketMeanLgTurnStartDist(self):
        """
        For each sync bucket, compute the mean distance (mm) from reward-circle center
        at which an accepted large turn starts.

        Results:
            self.syncMeanLgTurnStartDist: list (per training) of dicts with 'exp' and
                optionally 'ctrl' keys mapping to per-bucket means.
            self.syncMeanLgTurnStartDistN: same shape, but counts per bucket.
        """
        df = self._numRewardsMsg(True, silent=True)

        self.syncMeanLgTurnStartDist = []
        self.syncMeanLgTurnStartDistN = []

        # Guard: large-turn analysis must have run
        if not hasattr(self, "lg_turn_start_frames") or not hasattr(
            self, "lg_turn_start_dists_mm"
        ):
            for trn in self.trns:
                fi, n_buckets, _ = self._syncBucket(trn, df)
                n_buckets = int(n_buckets or 0)
                self.syncMeanLgTurnStartDist.append({"exp": [np.nan] * n_buckets})
                self.syncMeanLgTurnStartDistN.append({"exp": [0] * n_buckets})
            return

        for trn in self.trns:
            fi, n_buckets, _ = self._syncBucket(trn, df)
            n_buckets = int(n_buckets or 0)

            this_training = {}
            this_training_n = {}

            fly_keys = ("exp", "ctrl") if len(self.trx) > 1 else ("exp",)

            # If no buckets, keep consistent structure
            if fi is None or n_buckets == 0:
                for fly_key in fly_keys:
                    this_training[fly_key] = [np.nan] * n_buckets
                    this_training_n[fly_key] = [0] * n_buckets
                self.syncMeanLgTurnStartDist.append(this_training)
                self.syncMeanLgTurnStartDistN.append(this_training_n)
                continue

            # Bucket boundaries + "full bucket" mask (wallpct-style)
            starts = [int(fi + k * df) for k in range(n_buckets)]
            complete = [(trn.stop - s) >= df for s in starts]

            for fly_key, traj in (("exp", self.trx[0]),) + (
                (("ctrl", self.trx[1]),) if ("ctrl" in fly_keys) else ()
            ):
                fly_idx = 0 if fly_key == "exp" else 1

                if getattr(traj, "_bad", False) or traj.bad():
                    this_training[fly_key] = [np.nan] * n_buckets
                    this_training_n[fly_key] = [0] * n_buckets
                    continue

                range_idx = trn.n  # trn_ranges index (0=pre, 1..N=trainings)

                frames = []
                dists = []
                if fly_idx < len(self.lg_turn_start_frames):
                    if range_idx < len(self.lg_turn_start_frames[fly_idx]):
                        frames = self.lg_turn_start_frames[fly_idx][range_idx] or []
                        dists = self.lg_turn_start_dists_mm[fly_idx][range_idx] or []

                sums = np.zeros(n_buckets, dtype=float)
                counts = np.zeros(n_buckets, dtype=int)

                for fm, dist_mm in zip(frames, dists):
                    if dist_mm is None or np.isnan(dist_mm):
                        continue
                    if fm < fi or fm >= trn.stop:
                        continue

                    b_idx = int((fm - fi) // df)
                    if b_idx < 0 or b_idx >= n_buckets:
                        continue
                    if not complete[b_idx]:
                        continue  # NEW: do not include events in incomplete trailing buckets

                    sums[b_idx] += float(dist_mm)
                    counts[b_idx] += 1

                means = [np.nan] * n_buckets
                ns = [0] * n_buckets
                for b_idx in range(n_buckets):
                    if not complete[b_idx]:
                        continue  # keep NaN/0 for incomplete buckets
                    if counts[b_idx] > 0:
                        means[b_idx] = sums[b_idx] / counts[b_idx]
                        ns[b_idx] = int(counts[b_idx])

                this_training[fly_key] = means
                this_training_n[fly_key] = ns

            self.syncMeanLgTurnStartDist.append(this_training)
            self.syncMeanLgTurnStartDistN.append(this_training_n)

    def bySyncBucketMeanBetweenRewardMaxDist(self, exclude_wall_contact=None):
        """
        For each sync bucket, compute the mean per-segment maximum distance (mm)
        from the reward-circle center across between-reward trajectories.

        Results:
            self.syncMeanBetweenRewardMaxDist: list (per training) of dicts with
                'exp' and optionally 'ctrl' keys mapping to per-bucket means.
            self.syncMeanBetweenRewardMaxDistN: same shape, but counts per bucket.
        """
        df = self._numRewardsMsg(True, silent=True)

        self.syncMeanBetweenRewardMaxDist = []
        self.syncMeanBetweenRewardMaxDistN = []

        fly_keys = ("exp", "ctrl") if len(self.trx) > 1 else ("exp",)
        exclude_wall_contact = bool(
            getattr(self.opts, "between_reward_maxdist_exclude_wall_contact", False)
            if exclude_wall_contact is None
            else exclude_wall_contact
        )
        debug_export = bool(
            getattr(self.opts, "between_reward_maxdist_sli_debug", False)
        )

        def _slice_start_stop(sl) -> tuple[int, int]:
            a = 0 if getattr(sl, "start", None) is None else int(sl.start)
            b = 0 if getattr(sl, "stop", None) is None else int(sl.stop)
            return a, b

        def _any_overlap_with_wall_regions(wall_regions, s: int, e: int) -> bool:
            if not wall_regions:
                return False
            s = int(s)
            e = int(e)
            for sl in wall_regions:
                a, b = _slice_start_stop(sl)
                if min(b, e) > max(a, s):
                    return True
            return False

        warned_missing_wall_contact = [False]

        for trn in self.trns:
            fi, n_buckets, _ = self._syncBucket(trn, df)
            n_buckets = int(n_buckets or 0)

            this_training = {}
            this_training_n = {}

            if fi is None or n_buckets == 0:
                for fly_key in fly_keys:
                    this_training[fly_key] = [np.nan] * n_buckets
                    this_training_n[fly_key] = [0] * n_buckets
                self.syncMeanBetweenRewardMaxDist.append(this_training)
                self.syncMeanBetweenRewardMaxDistN.append(this_training_n)
                continue

            starts = [int(fi + k * df) for k in range(n_buckets)]
            complete = [(trn.stop - s) >= df for s in starts]

            for fly_key in fly_keys:
                fly_idx = 0 if fly_key == "exp" else 1
                traj = self.trx[fly_idx]

                if getattr(traj, "_bad", False) or traj.bad():
                    this_training[fly_key] = [np.nan] * n_buckets
                    this_training_n[fly_key] = [0] * n_buckets
                    continue

                wall_regions = None
                wc = None
                if exclude_wall_contact:
                    wall_regions = self._extract_wall_contact_regions(traj)
                    if wall_regions is None:
                        n_win = int(max(0, n_buckets * int(df)))
                        wc = build_wall_contact_mask_for_window(
                            self,
                            traj.f,
                            fi=int(fi),
                            n_frames=int(n_win),
                            enabled=True,
                            warned_missing_wc=warned_missing_wall_contact,
                            log_tag="between_reward_maxdist",
                        )

                sums = np.zeros(n_buckets, dtype=float)
                counts = np.zeros(n_buckets, dtype=int)
                dbg_total = 0
                dbg_kept = 0
                dbg_excl_regions = 0
                dbg_excl_mask = 0
                dbg_nonfinite = 0
                dbg_examples = []

                for seg in self._iter_between_reward_segment_com(
                    trn,
                    fly_idx,
                    fi=fi,
                    df=df,
                    n_buckets=n_buckets,
                    complete=complete,
                    relative_to_reward=True,
                    per_segment_min_meddist_mm=0.0,
                    exclude_wall=False,
                    wc=None,
                    exclude_nonwalk=False,
                    nonwalk_mask=None,
                    min_walk_frames=2,
                    dist_stats=("max",),
                    debug=False,
                    yield_skips=False,
                ):
                    dbg_total += 1
                    b_idx = int(getattr(seg, "b_idx", -1))
                    max_d_mm = float(getattr(seg, "max_d_mm", np.nan))
                    s = int(getattr(seg, "s", -1))
                    e = int(getattr(seg, "e", -1))
                    if b_idx < 0 or b_idx >= n_buckets:
                        continue
                    if not complete[b_idx]:
                        continue
                    if exclude_wall_contact:
                        if wall_regions is not None and _any_overlap_with_wall_regions(
                            wall_regions, s, e
                        ):
                            dbg_excl_regions += 1
                            if debug_export and len(dbg_examples) < 5:
                                dbg_examples.append(
                                    f"region b={b_idx} s={s} e={e} dmax={max_d_mm:g}"
                                )
                            continue
                        if wc is not None:
                            s2 = max(0, min(s - int(fi), len(wc)))
                            e2 = max(0, min(e - int(fi), len(wc)))
                            if e2 > s2 and np.any(wc[s2:e2]):
                                dbg_excl_mask += 1
                                if debug_export and len(dbg_examples) < 5:
                                    dbg_examples.append(
                                        f"mask b={b_idx} s={s} e={e} dmax={max_d_mm:g}"
                                    )
                                continue
                    if not np.isfinite(max_d_mm):
                        dbg_nonfinite += 1
                        continue
                    sums[b_idx] += max_d_mm
                    counts[b_idx] += 1
                    dbg_kept += 1

                means = [np.nan] * n_buckets
                ns = [0] * n_buckets
                min_segments = min_between_reward_sync_bucket_trajectories(self.opts)
                for b_idx in range(n_buckets):
                    if not complete[b_idx]:
                        continue
                    if counts[b_idx] > 0 and counts[b_idx] >= min_segments:
                        means[b_idx] = sums[b_idx] / counts[b_idx]
                        ns[b_idx] = int(counts[b_idx])
                    else:
                        ns[b_idx] = int(counts[b_idx])

                this_training[fly_key] = means
                this_training_n[fly_key] = ns
                if debug_export:
                    src = (
                        "regions"
                        if wall_regions is not None
                        else ("mask" if wc is not None else "none")
                    )
                    print(
                        "[between_reward_maxdist] {} {} {}: total={} kept={} "
                        "excl_regions={} excl_mask={} nonfinite={} wall_src={} per_bucket={}".format(
                            getattr(self, "fn", "va"),
                            trn.name(),
                            fly_key,
                            dbg_total,
                            dbg_kept,
                            dbg_excl_regions,
                            dbg_excl_mask,
                            dbg_nonfinite,
                            src,
                            ns,
                        )
                    )
                    for ex in dbg_examples:
                        print(f"[between_reward_maxdist]   example: {ex}")

            self.syncMeanBetweenRewardMaxDist.append(this_training)
            self.syncMeanBetweenRewardMaxDistN.append(this_training_n)

    def bySyncBucketMedDist(self):
        """
        For each sync-bucket, compute the median of per-frame distances to the
        reward-circle center.

        Results in self.syncMedDist: a list (per training) of dicts with 'exp' and
        optionally 'ctrl' keys mapping to median distances.
        """
        df = self._numRewardsMsg(True, silent=True)
        self.syncMedDist = []

        for trn in self.trns:
            # build bucket boundaries from the first‐reward frame
            fi, n_buckets, _ = self._syncBucket(trn, df)
            n_buckets = int(n_buckets)
            this_training = {}

            if fi is None:
                for fly_key in ("exp", "ctrl"):
                    this_training[fly_key] = [np.nan for _ in range(n_buckets)]
                self.syncMedDist.append(this_training)
                continue

            starts = [int(fi + k * df) for k in range(int(n_buckets))]
            ends = [s + df for s in starts]
            # la guards against partial buckets
            la = min(trn.stop, int(trn.start + n_buckets * df))
            buckets = [(s, e) for s, e in zip(starts, ends) if e <= la]

            for fly_key, traj in (("exp", self.trx[0]),) + (
                (("ctrl", self.trx[1]),) if len(self.trx) > 1 else ()
            ):
                # find correct reward‐circle center for this fly
                fly_idx = 0 if fly_key == "exp" else 1
                if self.trx[fly_idx]._bad:
                    this_training[fly_key] = [np.nan] * n_buckets
                    continue

                cx, cy, _ = trn.circles(fly_idx)[0]

                med_vals = []
                for s, e in buckets:
                    b_idx = len(med_vals)

                    if self.is_excluded_pair(fly_idx, trn.n - 1, b_idx):
                        med_vals.append(np.nan)
                        continue

                    idxs = np.arange(s, e)
                    xs = traj.x[idxs]
                    ys = traj.y[idxs]

                    # per-frame distances
                    ds = np.hypot(xs - cx, ys - cy)
                    if ds.size == 0:
                        med_vals.append(np.nan)
                    else:
                        med_vals.append(
                            np.nanmedian(ds) / (self.xf.fctr * self.ct.pxPerMmFloor())
                        )

                missing = int(n_buckets) - len(med_vals)
                if missing > 0:
                    med_vals.extend([np.nan] * missing)
                this_training[fly_key] = med_vals

            self.syncMedDist.append(this_training)

    # calculates 1) number of calculated and control rewards during entire pre-
    # training and 2) reward PI for final 10 minutes of pre-training
    def calcRewardsPre(self):
        self.numRewardsTotPrePost = [[] for _ in range(4)]
        self.numPreCrossings = [[] for _ in range(len(self.flies))]
        t, self.rewardPIPre = self.trns[0], []
        (
            start,
            stop,
        ) = (
            self.startPre,
            t.start,
        )
        for f in self.flies:
            preOns = [
                self._countOn(
                    t.start - self._min2f(10), t.start, calc=True, ctrl=ctrl, f=f
                )
                for ctrl in (False, True)
            ]
            self.numPreCrossings[f].append(np.sum(preOns))
            self.rewardPIPre.append(util.prefIdx(*preOns, n=self.opts.piTh))
            for j, ctrl in enumerate((False, True)):
                self.numRewardsTotPrePost[j].append(
                    self._countOn(start, stop, calc=True, ctrl=ctrl, f=f)
                )

    def calcPreFloorExploration(self, mm_bin_size=1.0):
        """
        Estimate the fraction of the chamber floor explored during pre-training
        for each fly in this VideoAnalysis instance.

        For each fly, the floor region is subdivided into ~1 mm x 1 mm bins in
        physical coordinates (using pxPerMmFloor() and the template-matching
        scaling factor). A bin is marked as 'visited' if the ellipse center
        enters it at least once during pre-training (from startPre up to the
        start of the first training session).

        Results are stored in self.preFloorExploredFrac, a list aligned with
        self.flies (index 0 = experimental fly, index 1 = yoked control if present).
        """
        if mm_bin_size <= 0:
            raise ValueError(
                f"got invalid argument value of {mm_bin_size} for mm_bin_size. "
                "Bin sizes must be > 0."
            )
        # Default to NaN if something is missing / incompatible
        self.preFloorExploredFrac = [np.nan for _ in self.flies]

        # Need at least one training and startPre indices
        if not hasattr(self, "trns") or len(self.trns) == 0:
            return
        if not hasattr(self, "startPre"):
            return

        try:
            base_px_per_mm = self.ct.pxPerMmFloor()
        except AttributeError:
            # No floor scaling available
            return

        # Template-matching scaling factor
        fctr = getattr(self.xf, "fctr", 1.0)
        px_per_mm = base_px_per_mm * fctr
        if px_per_mm <= 0:
            return

        # Pre-training frame range
        t0 = self.trns[0]
        start = self.startPre
        stop = t0.start
        if start >= stop:
            return

        # Loop over slots (0 = experimental, 1 = yoked) and corresponding raw fly IDs
        for slot_idx, raw_f in enumerate(self.trxf):
            # Floor rectangle in frame coordinates for this fly
            try:
                (xl, yt), (xr, yb) = self.ct.floor(self.xf, raw_f)
            except Exception:
                continue

            width_px = xr - xl
            height_px = yb - yt
            if width_px <= 0 or height_px <= 0:
                continue

            # Grid size in mm (ceil so we cover partial bins at edges)
            n_x = int(np.ceil((width_px / px_per_mm) / mm_bin_size))
            n_y = int(np.ceil((height_px / px_per_mm) / mm_bin_size))
            if n_x <= 0 or n_y <= 0:
                continue

            visited = np.zeros((n_y, n_x), dtype=bool)

            # Trajectory for this slot (ellipse centers in frame coordinates)
            if slot_idx >= len(self.trx):
                continue
            trj = self.trx[slot_idx]
            xs = np.asarray(trj.x[start:stop], dtype=float)
            ys = np.asarray(trj.y[start:stop], dtype=float)

            # Drop NaNs and positions outside the floor rectangle
            mask = np.isfinite(xs) & np.isfinite(ys)
            if not np.any(mask):
                continue
            xs = xs[mask]
            ys = ys[mask]

            x_rel = xs - xl
            y_rel = ys - yt

            # Keep only points inside the floor bounds
            inside = (
                (x_rel >= 0) & (x_rel < width_px) & (y_rel >= 0) & (y_rel < height_px)
            )
            if not np.any(inside):
                continue

            x_rel = x_rel[inside]
            y_rel = y_rel[inside]

            # Convert to mm and then to bin indices
            x_mm = x_rel / px_per_mm
            y_mm = y_rel / px_per_mm

            ix = np.floor(x_mm / mm_bin_size).astype(int)
            iy = np.floor(y_mm / mm_bin_size).astype(int)

            # Clamp indices to grid bounds and mark visited
            valid = (ix >= 0) & (ix < n_x) & (iy >= 0) & (iy < n_y)
            if not np.any(valid):
                continue

            ix = ix[valid]
            iy = iy[valid]
            visited[iy, ix] = True

            total_bins = n_x * n_y
            if total_bins > 0:
                frac = visited.sum() / float(total_bins)
            else:
                frac = np.nan

            self.preFloorExploredFrac[slot_idx] = frac

    def _masked_num_rewards_tot(self, calc: bool):
        """
        Return a masked version of numRewardsTot[calc][0],
        where exclusions from reward_exclusion_mask are applied as NaN.
        """
        raw = self.numRewardsTot[calc][0]
        masked = []
        idx = 0

        for t_idx, trn in enumerate(self.trns):
            for f, _ in enumerate(self.flies):
                if idx >= len(raw):
                    break
                vals = list(raw[idx])
                mask_len = len(self.reward_exclusion_mask[t_idx][f])
                if len(vals) < mask_len:
                    vals.extend([np.nan] * (mask_len - len(vals)))

                new_vals = []
                for b_idx in range(mask_len):
                    if self.is_excluded_pair(f, t_idx, b_idx):
                        new_vals.append(np.nan)
                    else:
                        new_vals.append(vals[b_idx])
                masked.append(tuple(new_vals))
                idx += 1
        return masked

    def calcContactlessRewardsForCSV(
        self, evt_name, boundary_orientation, t, n_bkts, trj, contact_idxs
    ):
        """
        Calculates contactless rewards for CSV output based on event and training phase.

        This method computes contactless rewards for CSV output, focusing on specific events
        and training phases within the experimental setup. The calculations are performed as follows:

        - If the event name does not match "wall_contact" or the boundary orientation is not present in the
          contactless rewards data, the method returns without further action.

        - If the training session is in the pre-reward phase:
          - Initializes pre-reward session data for contactless rewards.
          - Computes contactless rewards for the pre-reward phase using the
            `calcContactlessRewardsForSyncBucket` method.

        - If the training session is the final segment of the last training session:
          - Aggregates pre-reward session data.
          - Computes contactless rewards for CSV output by combining pre-reward and final training
            session data.
          - Converts the aggregated data into numeric values suitable for CSV output using the
            `convert_rewards_to_numeric` method.

        Parameters:
        - evt_name (str): The name of the event for which contactless rewards are calculated.
        - boundary_orientation (str): The orientation of boundaries associated with the event.
        - t (Training): The training session during which the event occurred.
        - n_bkts (int): The number of buckets used for analysis.
        - trj (Trajectory): The trajectory object associated with the event.
        - contact_idxs (list): Indices of contact events related to the event.

        Note:
        This method provides essential functionality for analyzing contactless rewards within
        the experimental setup. It handles different event scenarios and training phases to
        ensure accurate computation and representation of contactless reward data for CSV output.
        """
        if (
            evt_name != "wall_contact"
            or boundary_orientation not in self.contactless_rewards
        ):
            return
        if t.n == 1:
            self.contactless_rewards[boundary_orientation]["pre"].append(0)
            self.contactless_trajectory_lengths[boundary_orientation]["pre"].append([])
            self.contactless_max_dists[boundary_orientation]["pre"].append([])
            self.calcContactlessRewardsForSyncBucket(
                trj,
                contact_idxs,
                trj.en[False],
                trj.pre_reward_range.start,
                trj.pre_reward_range.stop,
                self.contactless_rewards[boundary_orientation]["pre"],
                self.contactless_trajectory_lengths[boundary_orientation]["pre"],
                self.contactless_max_dists[boundary_orientation]["pre"],
            )
        elif t.n == 3 and trj.f + 1 == len(self.trx):
            self.contactless_rewards[boundary_orientation]["csv"] = [
                list(self.contactless_rewards[boundary_orientation]["pre"])
            ]
            nf = len(self.flies)
            for i in range(len(self.trns)):
                if i == 0:
                    for f in self.flies:
                        self.contactless_rewards[boundary_orientation]["csv"][
                            -1
                        ].append(
                            self.contactless_rewards[boundary_orientation]["trn"][
                                i * nf + f
                            ][0]
                        )
                if i > 0:
                    for f in self.flies:
                        self.contactless_rewards[boundary_orientation]["csv"][
                            -1
                        ].append(
                            self.contactless_rewards[boundary_orientation]["trn"][
                                i * nf + f
                            ][n_bkts - 2]
                        )
            for period_tp in ("pre", "trn"):
                self.convert_rewards_to_numeric(boundary_orientation, period_tp)

    def floorCenter(self, f=0):
        if not hasattr(self, "_floor_center") or f not in self._floor_center:
            floor = list(self.ct.floor(self.xf, f=self.trxf[f]))
            floor_center = np.transpose(
                np.expand_dims(
                    (
                        0.5 * (floor[0][0] + floor[1][0]),
                        0.5 * (floor[0][1] + floor[1][1]),
                    ),
                    0,
                )
            )
            if not hasattr(self, "_floor_center"):
                self._floor_center = {f: floor_center}
            else:
                self._floor_center[f] = floor_center
        else:
            floor_center = self._floor_center[f]
        return floor_center

    def calcContactlessRewardsForSyncBucket(
        self,
        trj,
        wall_contact_idxs,
        reward_idxs,
        fi,
        la,
        contactless_rewards,
        contactless_trajectory_lengths,
        contactless_max_dists,
    ):
        """
        Calculates contactless rewards and related metrics for a sync bucket.

        This method computes contactless rewards and associated metrics for a specific sync bucket
        within the experimental setup. It processes trajectory data and event indices to derive
        contactless reward values, trajectory lengths, and maximum distances from a designated
        floor center point.

        The calculation involves the following steps:
        - Determining the floor center coordinates based on the trajectory's floor position.
        - Filtering reward indices within the specified bucket time range.
        - Iterating through reward indices to compute trajectory lengths and distances traveled
          without wall contact.
        - Calculating the average contactless reward value and related metrics for the bucket.
        - Handling cases where no rewards or insufficient rewards are present.

        Parameters:
        - trj (Trajectory): The trajectory object associated with the synchronous time bucket.
        - wall_contact_idxs (list): Indices of wall contact events within the trajectory.
        - reward_idxs (ndarray): Indices of reward events within the specified time bucket.
        - fi (int): The start index of the time bucket.
        - la (int): The end index of the time bucket.
        - contactless_rewards (list): List to store contactless reward values for the bucket.
        - contactless_trajectory_lengths (list): List to store trajectory lengths for the bucket.
        - contactless_max_dists (list): List to store maximum distances from the reward circle
          center during contactless reward trajectories in the bucket.

        Note:
        This method plays a crucial role in analyzing contactless behavior during specific
        time intervals within the experimental sessions. It provides essential insights into
        fly movements and interactions with experimental elements, contributing to a deeper
        understanding of behavioral patterns and responses.
        """
        floor_center = self.floorCenter(trj.f)
        reward_idxs = reward_idxs[(reward_idxs >= fi) & (reward_idxs < la)]
        num_rwds = len(reward_idxs)
        if num_rwds == 0:
            contactless_trajectory_lengths[-1] = np.mean(
                contactless_trajectory_lengths[-1]
            )
            contactless_max_dists[-1] = np.mean(contactless_max_dists[-1])
            contactless_rewards[-1] = np.nan
            return
        prev_rew = reward_idxs[0]
        indices = []
        for rew_idx in reward_idxs[1:]:
            if (
                len(
                    wall_contact_idxs[
                        (wall_contact_idxs > prev_rew) & (wall_contact_idxs < rew_idx)
                    ]
                )
                == 0
            ):
                trj_xy = trj.xy(i1=prev_rew, i2=rew_idx)
                dist_trav = trj.distTrav(prev_rew, rew_idx)
                indices.append(rew_idx)
                contactless_trajectory_lengths[-1].append(dist_trav)
                contactless_rewards[-1] += 1
                contactless_max_dists[-1].append(
                    np.amax(np.linalg.norm(np.array(trj_xy) - floor_center, axis=0))
                )
            prev_rew = rew_idx
        contactless_rewards[-1] /= num_rwds
        if len(contactless_trajectory_lengths[-1]) > 0:
            contactless_trajectory_lengths[-1] = np.mean(
                contactless_trajectory_lengths[-1]
            )
            contactless_max_dists[-1] = np.mean(contactless_max_dists[-1])
        else:
            contactless_trajectory_lengths[-1] = np.nan
            contactless_max_dists[-1] = np.nan

        if num_rwds < self.opts.piTh:
            contactless_rewards[-1] = np.nan

    @staticmethod
    def centre_for(training_ranges, frame_idx):
        # ranges are (start, stop, cx, cy)
        for s, e, cx, cy in training_ranges:
            if s <= frame_idx < e:
                return cx, cy
        # fallback – shouldn’t happen
        return training_ranges[-1][2], training_ranges[-1][3]

    @staticmethod
    def val_to_numeric(entry):
        """
        Converts a value to its numeric equivalent.

        This static method is responsible for converting a given value to its numeric equivalent.
        It handles various data types such as floats and strings, including special cases like
        'nan' values.

        Parameters:
        - entry (float, str): The value to be converted to numeric.

        Returns:
        - float: The numeric equivalent of the input value.

        Note:
        This method provides a robust conversion mechanism, ensuring compatibility and consistency
        in handling different types of data within the context of contactless rewards calculation
        and processing.
        """
        if type(entry) == float:
            return entry
        if type(entry) == str:
            if "nan" in entry:
                return np.nan
            else:
                return float(entry.split(" (")[0])

    def convert_rewards_to_numeric(self, boundary_orientation, period_tp):
        """
        Converts contactless rewards to numeric values.

        This method converts contactless rewards stored in string format to their numeric equivalents.
        It iterates through the specified rewards data structure and applies the `val_to_numeric`
        function to each entry, converting strings representing numeric values to actual floats.

        Parameters:
        - boundary_orientation (str): The orientation of the boundary being analyzed for contact events.
        - period_tp (str): The period type indicating whether rewards are for the pre-reward or
          training phase.

        Note:
        The conversion to numeric values facilitates further analysis and processing of contactless
        rewards, ensuring consistency and compatibility with numerical data operations and computations.
        """
        for i, entry in enumerate(
            self.contactless_rewards[boundary_orientation][period_tp]
        ):
            if type(entry) != tuple and type(entry) != list:
                self.contactless_rewards[boundary_orientation][period_tp][i] = (
                    self.val_to_numeric(entry)
                )
            else:
                self.contactless_rewards[boundary_orientation][period_tp][i] = list(
                    entry
                )
                for j, subentry in enumerate(entry):
                    self.contactless_rewards[boundary_orientation][period_tp][i][j] = (
                        self.val_to_numeric(subentry)
                    )

    def get_boundary_orientations(self, evt_name):
        """
        Determines the boundary orientations relevant to a given event name for analysis.

        This method identifies the applicable boundary orientations for various types of events, such as wall contacts,
        agarose contacts, and turning events. Each event type is associated with specific orientations of boundaries that
        are crucial for its analysis. The method returns a tuple of strings indicating these orientations, facilitating
        targeted analysis based on the event's nature.

        Parameters:
        - evt_name (str): The name of the event for which to determine the relevant boundary orientations. It interprets
                        specific keywords within the event name (e.g., "wall_contact", "agarose", "turn") to categorize
                        the event and determine the appropriate orientations for analysis.

        Returns:
        - tuple: A tuple of strings representing the boundary orientations relevant to the specified event. Possible values
                include identifiers for specific orientations or categories of boundaries (e.g., "tb" for top and bottom,
                "all" for all boundaries).

        Examples:
        - Calling `get_boundary_orientations("wall_contact")` would return the orientations associated with wall contact events.
        - Calling `get_boundary_orientations("agarose_contact")` would return `("tb",)`, indicating top and bottom boundaries
          for agarose contact events.
        - Calling `get_boundary_orientations("inside_line_turn")` would return `("all",)`, indicating all boundaries are
          considered for turning events.
        """
        if evt_name == "wall_contact":
            return self.wall_orientations
        elif "agarose" in evt_name or "boundary" in evt_name:
            return ("tb",)
        elif "turn" in evt_name:
            return ("all",)

    def setup_sb_contact_events(self, evt_name, boundary_orientations, is_turn):
        """
        Initializes the setup for analyzing contact events or turns within synchronization buckets (SBs)
        based on the event type and boundary orientations.

        This method configures various attributes essential for the detailed analysis and reporting of
        contact events (e.g., wall or agarose contacts) or turning events. It sets up logging headers, CSV
        attribute names for data export, and initializes data structures for tracking specific metrics such
        as rewards without contact, trajectory lengths, and maximum distances without contact for wall contact
        events.

        Parameters:
        - evt_name (str): The name of the event, indicating the type of contact or turning event being analyzed.
        - boundary_orientations (tuple): A tuple of strings indicating the orientations of boundaries involved
                                        in the event, facilitating targeted analysis.
        - is_turn (bool): A flag indicating whether the event is a turning event, which requires additional
                        setup for duration tracking.
        """
        if evt_name in ("wall_contact", "agarose_contact", "boundary_contact"):
            self.boundary_tp = "_".join(evt_name.split("_")[:-1])
            self.csv_attr_name = "%s_contact_evts_for_csv" % self.boundary_tp
            self.sb_contact_evt_log_header = (
                "%s-contact events per reward" % self.boundary_tp
            )
        elif "_turn" in evt_name:
            self.boundary_tp = evt_name.split("_turn")[0].split("_")[-1]
            self.csv_attr_name = "%s_evts_for_csv" % evt_name
            self.sb_contact_evt_log_header = "%s turns per %s-contact event" % (
                self.boundary_tp,
                self.boundary_tp,
            )
            if "_line" in evt_name:
                self.sb_contact_evt_log_header = "%s-line %s" % (
                    evt_name.split("_line")[0],
                    self.sb_contact_evt_log_header,
                )
            else:
                self.ellipse_ref_pt = evt_name.split("_")[0]
                self.sb_contact_evt_log_header += (
                    f" (contact events begin when {self.ellipse_ref_pt} of"
                    " fitted ellipse crosses boundary)"
                )
        if evt_name == "wall_contact":
            self.contactless_rewards = {
                boundary_orientation: {"pre": [], "trn": [], "csv": []}
                for boundary_orientation in ("all", "agarose_adj")
            }
            self.contactless_trajectory_lengths = {
                boundary_orientation: {"pre": [], "trn": [], "csv": []}
                for boundary_orientation in ("all", "agarose_adj")
            }
            self.contactless_max_dists = {
                boundary_orientation: {"pre": [], "trn": [], "csv": []}
                for boundary_orientation in ("all", "agarose_adj")
            }
        self.N = self.opts.n_rewards_start_end_avg
        self.evts = []
        if is_turn:
            self.evt_durations = []
            if hasattr(self, "evts_counts"):
                delattr(self, "evts_counts")
        else:
            self.evts_counts = []
        print(("\n%s:" % self.sb_contact_evt_log_header))
        if evt_name == "wall_contact":
            self.wall_orientation_idx = boundary_orientations.index(
                self.opts.wall_orientation
            )
        self.firsts_by_trn = []

    def determineTurnDirectionality(
        self, boundary_tp, turn_tp, ext_data=None, trj=None, boundary_combo="tb"
    ):
        """
        Determines the turn directionality towards the center based on trajectory data.

        Parameters:
        - boundary_tp (str): The type of boundary interaction involved (e.g., "tb" for top-bottom).
        - turn_tp (str): The type of turn involved, which could be "inside" or "outside".
        - ext_data (dict, optional): If provided, uses this data to determine turning, instead of internal data.

        Returns:
        - dict or None: Returns a dictionary containing the turn directionality results if ext_data is provided,
          otherwise updates internal state.
        """
        debug = False
        results = {} if ext_data is not None else None

        trx = [trj] if trj is not None else self.trx

        for trj in trx:
            if trj.bad():
                continue

            if "line" in turn_tp:
                ellipse_ref_pt = "edge"
                turn_type = "inside" if "inside" in turn_tp else "outside"
                # Use data from ext_data if provided, otherwise use internal data
                if ext_data:
                    turn_boolean = ext_data[boundary_tp][boundary_combo][
                        ellipse_ref_pt
                    ]["turning"] == (1 if turn_type == "inside" else 2)
                else:
                    turn_boolean = trj.boundary_event_stats[boundary_tp][
                        boundary_combo
                    ][ellipse_ref_pt]["turning"] == (1 if turn_type == "inside" else 2)
            else:
                ellipse_ref_pt = turn_tp
                turn_type = "all"
                # Use data from ext_data if provided, otherwise use internal data
                if ext_data:
                    turn_boolean = (
                        ext_data[boundary_tp][boundary_combo][ellipse_ref_pt]["turning"]
                        > 0
                    )
                else:
                    turn_boolean = (
                        trj.boundary_event_stats[boundary_tp][boundary_combo][
                            ellipse_ref_pt
                        ]["turning"]
                        > 0
                    )

            turn_starts_ends = util.trueRegions(turn_boolean)

            if boundary_tp == "circle":
                floor_center_x, floor_center_y = None, None
                training_ranges = ext_data["circle"]["ctr"]["ctr"]["training_ranges"]
            else:
                floor_center = self.floorCenter(trj.f)
                floor_center_x, floor_center_y = floor_center[0][0], floor_center[1][0]
                training_ranges = None

            if results is not None:
                turn_directionality_data = self.collectTurnDirectionalityStats(
                    trj,
                    turn_starts_ends,
                    floor_center_x,
                    floor_center_y,
                    debug,
                    training_ranges,
                )
                results.setdefault(boundary_tp, {}).setdefault(ellipse_ref_pt, {})[
                    turn_type
                ] = turn_directionality_data
            else:
                self.updateTurnDirectionalityStats(
                    trj,
                    boundary_tp,
                    boundary_combo,
                    ellipse_ref_pt,
                    turn_type,
                    turn_starts_ends,
                    floor_center_x,
                    floor_center_y,
                    debug,
                    training_ranges,
                )

        return results

    def collectTurnDirectionalityStats(
        self,
        trj,
        turn_starts_ends,
        floor_center_x,
        floor_center_y,
        debug,
        training_ranges=None,
    ):
        """
        Collects the boundary event statistics for turn directionality based on the provided parameters.

        Returns:
        - dict: Collected turn directionality statistics for the trajectory.
        """
        turn_data = {}
        debug_rows = []  # For CSV output
        max_debug_rows = 250

        for start_end in turn_starts_ends:
            start, end = start_end.start, start_end.stop
            if start == end or end == len(trj.x):
                continue
            # raw positions
            sx, sy = trj.x[start], trj.y[start]
            ex, ey = trj.x[end], trj.y[end]

            if training_ranges is not None:
                cx, cy = VideoAnalysis.centre_for(training_ranges, start)
            else:
                cx, cy = floor_center_x, floor_center_y

            # compute vectors
            svx, svy = cx - sx, cy - sy
            evx, evy = cx - ex, cy - ey

            sh = round(np.degrees(trj.velAngles[start]), 2)
            eh = round(np.degrees(trj.velAngles[end]), 2)

            turn_toward = self.calculate_turn_toward_center(
                np.array([svx, svy]), np.array([evx, evy]), sh, eh
            )

            turn_data[start] = turn_toward

            if debug:
                print(f"start/end index: {start}, {end}")
                print(
                    f"start pos: ({sx:.2f}, {sy:.2f})   end pos: ({ex:.2f}, {ey:.2f})"
                )
                print(f"start heading: {sh}°   end heading: {eh}°")
                print(
                    f"start vec: ({svx:.2f}, {svy:.2f})   end vec: ({evx:.2f}, {evy:.2f})"
                )
                print(f"is turn toward center? {turn_toward}")
                print("-" * 40)

                if len(debug_rows) < max_debug_rows:
                    debug_rows.append(
                        {
                            "start_index": start,
                            "end_index": end,
                            "start_x": round(sx, 2),
                            "start_y": round(sy, 2),
                            "end_x": round(ex, 2),
                            "end_y": round(ey, 2),
                            "start_heading_deg": sh,
                            "end_heading_deg": eh,
                            "start_vec_x": round(svx, 2),
                            "start_vec_y": round(svy, 2),
                            "end_vec_x": round(evx, 2),
                            "end_vec_y": round(evy, 2),
                            "toward_center": turn_toward,
                        }
                    )

        # write out CSV if in debug mode
        if debug and debug_rows:
            csv_path = (
                f"turn_direction_debug_{trj.id}.csv"
                if hasattr(trj, "id")
                else "turn_direction_debug.csv"
            )
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=debug_rows[0].keys())
                writer.writeheader()
                writer.writerows(debug_rows)
            print(f"\nWrote {len(debug_rows)} debug events to {csv_path}\n")

        return turn_data

    def updateTurnDirectionalityStats(
        self,
        trj,
        boundary_tp,
        boundary_combo,
        ellipse_ref_pt,
        turn_type,
        turn_starts_ends,
        floor_center_x,
        floor_center_y,
        debug,
        training_ranges=None,
    ):
        """
        Updates the boundary event statistics for turn directionality based on the provided parameters.

        Handles the update of internal state statistics based on turning events, processing each
        start and stop event to calculate directional vectors and updating the stats dictionary.

        Parameters:
        - trj: The trajectory object being processed.
        - boundary_tp (str): Type of boundary interaction.
        - ellipse_ref_pt (str): Reference point on the ellipse involved in the turn.
        - turn_type (str): Specifies whether the turn is "inside" or "outside".
        - turn_starts_ends: Regions where turning starts and ends.
        - floor_center_x (float): X-coordinate of the floor center.
        - floor_center_y (float): Y-coordinate of the floor center.
        - debug (bool): Flag to control debug output.

        Returns:
        - None: Directly modifies the trajectory object's internal statistics.
        """

        if ellipse_ref_pt not in trj.boundary_event_stats[boundary_tp][boundary_combo]:
            trj.boundary_event_stats[boundary_tp][boundary_combo][ellipse_ref_pt] = {}
        if (
            "turn_direction_toward_ctr"
            not in trj.boundary_event_stats[boundary_tp][boundary_combo][ellipse_ref_pt]
        ):
            trj.boundary_event_stats[boundary_tp][boundary_combo][ellipse_ref_pt][
                "turn_direction_toward_ctr"
            ] = {}
        if (
            turn_type
            not in trj.boundary_event_stats[boundary_tp][boundary_combo][
                ellipse_ref_pt
            ]["turn_direction_toward_ctr"]
        ):
            trj.boundary_event_stats[boundary_tp][boundary_combo][ellipse_ref_pt][
                "turn_direction_toward_ctr"
            ][turn_type] = {}

        for start_end in turn_starts_ends:
            start, end = start_end.start, start_end.stop
            if start == end or end == len(trj.x):
                continue
            start_pos_x, start_pos_y = trj.x[start], trj.y[start]
            end_pos_x, end_pos_y = trj.x[end], trj.y[end]

            if training_ranges is not None:
                cx, cy = VideoAnalysis.centre_for(training_ranges, start)
            else:
                cx, cy = floor_center_x, floor_center_y

            start_vector = np.array([cx - start_pos_x, cy - start_pos_y])
            start_heading_angle = np.degrees(trj.velAngles[start])
            end_vector = np.array([cx - end_pos_x, cy - end_pos_y])

            end_heading_angle = np.degrees(trj.velAngles[end])
            turn_direction_toward_ctr = self.calculate_turn_toward_center(
                start_vector, end_vector, start_heading_angle, end_heading_angle
            )

            trj.boundary_event_stats[boundary_tp][boundary_combo][ellipse_ref_pt][
                "turn_direction_toward_ctr"
            ][turn_type][start] = turn_direction_toward_ctr

            if debug:
                print("Debug Info:")
                print("floor center:", floor_center_x, floor_center_y)
                print("start/end index:", start, end)
                print("start position:", start_pos_x, start_pos_y)
                print("before degree conversion:", trj.velAngles[start])
                print("start heading angle:", start_heading_angle)
                print("start vector to center:", start_vector)
                print("end position:", end_pos_x, end_pos_y)
                print("end heading angle:", end_heading_angle)
                print("end vector to center:", end_vector)
                print("is turn toward center?", turn_direction_toward_ctr)
                input()

        if debug:
            print("all results for turn direction toward center:")
            print(
                trj.boundary_event_stats[boundary_tp][boundary_combo][ellipse_ref_pt][
                    "turn_direction_toward_ctr"
                ][turn_type]
            )

    def calculate_turn_toward_center(
        self, start_vector, end_vector, start_angle, end_angle
    ):
        """
        Calculates if the turn is towards the center based on the provided vectors and angles.

        Parameters:
        - start_vector (np.array): The vector from the start position to the center.
        - end_vector (np.array): The vector from the end position to the center.
        - start_angle (float): The heading angle at the start of the turn.
        - end_angle (float): The heading angle at the end of the turn.

        Returns:
        - bool: True if the turn is toward the center, False otherwise.
        """
        start_to_center_angle = np.degrees(np.arctan2(start_vector[1], start_vector[0]))
        end_to_center_angle = np.degrees(np.arctan2(end_vector[1], end_vector[0]))
        start_delta = util.angleDiff(start_to_center_angle, start_angle, absVal=True)
        end_delta = util.angleDiff(end_to_center_angle, end_angle, absVal=True)
        return end_delta < start_delta

    def process_sb_contact_events(self, evt_name, boundary_orientations, is_turn):
        """
        Processes synchronization bucket (SB) contact events for each trajectory in the analysis,
        calculating statistics such as event counts, durations, and specific metrics for contactless
        events, based on the event type and boundary orientations.

        This method iterates over each training session and trajectory, computing metrics for contact
        events (or turns, if applicable) within each synchronization bucket. It supports detailed analysis
        for both standard contact events (wall or agarose) and turning events, adjusting the calculation
        based on the event's nature and the specified boundary orientations. For wall contact events,
        additional metrics like contactless rewards, trajectory lengths, and maximum distances without
        contact are calculated.

        Parameters:
        - evt_name (str): The name of the event being analyzed, which determines the type of analysis
                          performed and the metrics calculated.
        - boundary_orientations (tuple): Specifies the orientations of boundaries involved in the event,
                                         facilitating targeted analysis for each specified orientation.
        - is_turn (bool): Indicates whether the event is a turning event, affecting the metrics and
                          calculations performed.

        The processing involves several steps:
        - For each trajectory, synchronization buckets are defined and analyzed to count the occurrences
          of the specified event within each bucket.
        - For turning events, durations of turns within each bucket are also calculated.
        - Specific handling for wall contact events includes calculating metrics for periods without
          contact, aiding in understanding the flies' behavior in relation to the chamber boundaries.
        - Metrics are prepared for export in CSV format and for detailed logging.

        This method is designed to handle a wide range of event types and boundary orientations, ensuring
        flexibility in analyzing different aspects of the flies' interactions with chamber boundaries.
        """
        for t in self.trns:
            print(t.name())
            self.evts.append([])
            if is_turn:
                self.evt_durations.append([])
            else:
                self.evts_counts.append([])
            for i, trj in enumerate(self.trx):
                calc_rewards = self._getOn(t, calc=True, f=trj.f)
                ctrl_entries = self._getOn(t, ctrl=True, calc=True, f=trj.f)
                df = self._min2f(self.opts.syncBucketLenMin)
                fi, n, _ = self._syncBucket(t, df)
                n = int(n)
                orig_fi = fi
                self.firsts_by_trn.append(orig_fi)
                rewards_for_fly = self.numRewardsTot[1][0][trj.f :: len(self.flies)]
                if trj._bad or fi is None or None in self.firsts_by_trn:
                    if "turn" in evt_name:
                        n_measures_per_trn = 1
                    else:
                        n_measures_per_trn = 2
                    placeholder_nans = np.array(
                        [
                            [np.nan]
                            * len(self.flies)
                            * (len(self.trns) + 1)
                            * n_measures_per_trn
                        ]
                    )
                    for boundary_orientation in boundary_orientations:
                        if (
                            evt_name == "wall_contact"
                            and boundary_orientation in self.contactless_rewards
                        ):
                            self._append(
                                self.contactless_rewards[boundary_orientation]["trn"],
                                [np.nan] * n,
                                trj.f,
                                n,
                            )
                            self._append(
                                self.contactless_trajectory_lengths[
                                    boundary_orientation
                                ]["trn"],
                                [np.nan] * n,
                                trj.f,
                                n,
                            )
                            self._append(
                                self.contactless_max_dists[boundary_orientation]["trn"],
                                [np.nan] * n,
                                trj.f,
                                n,
                            )
                            self.convert_rewards_to_numeric(boundary_orientation, "trn")
                            trj.va.contactless_rewards[boundary_orientation]["csv"] = [
                                placeholder_nans[0][: int(len(placeholder_nans[0]) / 2)]
                            ]
                    if t.n == len(self.trns):
                        for boundary_orientation in boundary_orientations:
                            if (
                                evt_name == "wall_contact"
                                and boundary_orientation
                                in self.contactless_trajectory_lengths
                            ):
                                self.contactless_trajectory_lengths[
                                    boundary_orientation
                                ]["csv"] = np.array([np.nan] * 2)
                                self.contactless_max_dists[boundary_orientation][
                                    "csv"
                                ] = np.array([np.nan] * 2)
                            if not hasattr(trj.va, "boundary_event_rel_changes"):
                                trj.va.boundary_event_rel_changes = {
                                    evt_name: {boundary_orientation: []}
                                }
                            if evt_name not in trj.va.boundary_event_rel_changes:
                                trj.va.boundary_event_rel_changes[evt_name] = {
                                    boundary_orientation: []
                                }
                            if (
                                boundary_orientation
                                not in trj.va.boundary_event_rel_changes[evt_name]
                            ):
                                trj.va.boundary_event_rel_changes[evt_name][
                                    boundary_orientation
                                ] = []
                            if (
                                len(
                                    trj.va.boundary_event_rel_changes[evt_name][
                                        boundary_orientation
                                    ]
                                )
                                < i + 1
                            ):
                                trj.va.boundary_event_rel_changes[evt_name][
                                    boundary_orientation
                                ].append(np.nan)
                    setattr(trj.va, self.csv_attr_name, placeholder_nans)
                    for _ in boundary_orientations:
                        self.evts[-1].append(np.full(int(n), np.nan))
                        if is_turn:
                            self.evt_durations[-1].append(np.full(int(n), np.nan))
                        else:
                            self.evts_counts[-1].append(np.full(int(n), np.nan))
                    self._printBucketVals(
                        self.evts[-1][-1], trj.f, msg=flyDesc(trj.f), prec=2
                    )
                    if not hasattr(trj, "boundary_event_rel_raw_stats"):
                        trj.boundary_event_rel_raw_stats = {
                            evt_name: {
                                tp: {"start": np.nan} for tp in boundary_orientations
                            }
                        }
                    else:
                        trj.boundary_event_rel_raw_stats[evt_name] = {
                            tp: {"start": np.nan} for tp in boundary_orientations
                        }

                    continue
                num_rewards = rewards_for_fly[t.n - 1]
                la = min(t.stop, t.start + n * df)
                for j, boundary_orientation in enumerate(boundary_orientations):
                    if evt_name == "wall_contact":
                        contactless_rewards = []
                        contactless_trajectory_lengths = []
                        contactless_max_dists = []
                    if boundary_orientation == self.opts.wall_orientation:
                        self.wall_orientation_idx = j
                    evts_for_trj = []
                    durations_for_trj = []
                    fi = orig_fi
                    if not hasattr(self, "ellipse_ref_pt") or "_line" in evt_name:
                        self.ellipse_ref_pt = "edge"
                    idxs_all = trj.boundary_event_stats[self.boundary_tp][
                        boundary_orientation
                    ][self.ellipse_ref_pt]["contact_start_idxs"]
                    if "_turn" in evt_name:
                        contact_idxs = idxs_all
                        if "_line" in evt_name:
                            turning_indices = []
                            turn_type = 1 if "inside" in evt_name else 2
                            for idx in trj.boundary_event_stats[self.boundary_tp][
                                boundary_orientation
                            ]["edge"]["turning_indices"]:
                                if (
                                    trj.boundary_event_stats[self.boundary_tp][
                                        boundary_orientation
                                    ]["edge"]["turning"][idxs_all[idx]]
                                    == turn_type
                                ):
                                    turning_indices.append(idx)
                            idxs_all = idxs_all[turning_indices]
                        else:
                            turning_indices = trj.boundary_event_stats[
                                self.boundary_tp
                            ][boundary_orientation][self.ellipse_ref_pt][
                                "turning_indices"
                            ]
                            contact_idxs = idxs_all
                            idxs_all = idxs_all[turning_indices]

                    calc_entries_per_bucket = []
                    ctrl_entries_per_bucket = []
                    while fi + df <= la:
                        mask_for_indexing = (idxs_all >= fi) & (idxs_all < fi + df)
                        if "_turn" not in evt_name:
                            raw_count = int(np.count_nonzero(mask_for_indexing))

                            # per-bucket counts of calc rewards and control entries
                            n_calc = int(
                                np.count_nonzero(
                                    (calc_rewards >= fi) & (calc_rewards < fi + df)
                                )
                            )
                            n_ctrl = int(
                                np.count_nonzero(
                                    (ctrl_entries >= fi) & (ctrl_entries < fi + df)
                                )
                            )

                            # stash temporarily; we’ll threshold after the loop
                            evts_for_trj.append(raw_count)
                            # make sure these two lists exist before the loop (see Part B below)
                            calc_entries_per_bucket.append(n_calc)
                            ctrl_entries_per_bucket.append(n_ctrl)

                            if (
                                evt_name == "wall_contact"
                                and boundary_orientation in self.contactless_rewards
                            ):
                                contactless_rewards.append(0)
                                contactless_trajectory_lengths.append([])
                                contactless_max_dists.append([])
                                self.calcContactlessRewardsForSyncBucket(
                                    trj,
                                    idxs_all,
                                    calc_rewards,
                                    fi,
                                    fi + df,
                                    contactless_rewards,
                                    contactless_trajectory_lengths,
                                    contactless_max_dists,
                                )
                        else:  # handle turns
                            num_turns = len(idxs_all[mask_for_indexing])
                            num_contacts = len(
                                contact_idxs[
                                    (contact_idxs >= fi) & (contact_idxs < fi + df)
                                ]
                            )
                            num_events = (
                                num_turns / num_contacts
                                if num_contacts >= self.opts.turn_contact_thresh
                                else np.nan
                            )
                            durations_for_bucket = [
                                [sl.stop - sl.start]
                                for sl in [
                                    trj.boundary_event_stats[self.boundary_tp][
                                        boundary_orientation
                                    ][self.ellipse_ref_pt]["boundary_contact_regions"][
                                        idx
                                    ]
                                    for idx in np.array(turning_indices)[
                                        mask_for_indexing
                                    ]
                                ]
                            ]
                            durations_for_trj.append(np.mean(durations_for_bucket))
                            evts_for_trj.append(num_events)
                        fi += df
                    if (
                        evt_name == "wall_contact"
                        and boundary_orientation in self.contactless_rewards
                    ):
                        self._append(
                            self.contactless_rewards[boundary_orientation]["trn"],
                            contactless_rewards,
                            trj.f,
                            n,
                        )
                        self._append(
                            self.contactless_trajectory_lengths[boundary_orientation][
                                "trn"
                            ],
                            contactless_trajectory_lengths,
                            trj.f,
                            n,
                        )
                        self._append(
                            self.contactless_max_dists[boundary_orientation]["trn"],
                            contactless_max_dists,
                            trj.f,
                            n,
                        )
                        if t.n == len(self.trns):
                            self.contactless_trajectory_lengths[boundary_orientation][
                                "csv"
                            ].append(
                                self.contactless_trajectory_lengths[
                                    boundary_orientation
                                ]["trn"][len(self.flies) * (t.n - 1) + trj.f][n - 2]
                            )
                            self.contactless_max_dists[boundary_orientation][
                                "csv"
                            ].append(
                                self.contactless_max_dists[boundary_orientation]["trn"][
                                    len(self.flies) * (t.n - 1) + trj.f
                                ][n - 2]
                            )
                    if "_turn" not in evt_name:
                        # Base arrays
                        counts_raw = np.asarray(
                            evts_for_trj, dtype=float
                        )  # raw event counts (no gating yet)
                        calc_arr = np.asarray(calc_entries_per_bucket, dtype=int)
                        ctrl_arr = np.asarray(ctrl_entries_per_bucket, dtype=int)

                        # ---- 1) COUNTS METRIC (relaxed gate: calc + ctrl) ----
                        counts_ok = (calc_arr + ctrl_arr) >= self.opts.piTh
                        counts_out = counts_raw.copy()
                        counts_out[~counts_ok] = np.nan
                        counts_out = np.where(np.isinf(counts_out), np.nan, counts_out)

                        pad = int(n - len(counts_out))
                        self.evts_counts[-1].append(
                            np.hstack((counts_out, [np.nan] * pad))
                            if pad > 0
                            else counts_out
                        )

                        # ---- 2) RATIO METRIC (status quo, calc-only gate) ----
                        # num_rewards should be per-bucket; align defensively
                        nr = np.asarray(num_rewards, dtype=float)[: len(counts_raw)]

                        ratio_ok = calc_arr >= self.opts.piTh
                        bad_div = (nr == 0) | ~np.isfinite(nr)

                        ev = counts_raw.astype(float)
                        # apply calc-only threshold first
                        ev[~ratio_ok] = np.nan
                        # divide where both threshold passes and denominator is valid
                        do_div = ratio_ok & ~bad_div
                        ev[do_div] = ev[do_div] / nr[do_div]
                        # invalid denominators become NaN (already handled by ~do_div)

                        ev = np.where(np.isinf(ev), np.nan, ev)
                        ev = np.hstack((ev, [np.nan] * pad)) if pad > 0 else ev

                        # store the ratio metric
                        self.evts[-1].append(ev)
                        evts_for_trj = ev
                    else:
                        evts_for_trj = np.where(
                            evts_for_trj == np.inf, np.nan, evts_for_trj
                        )
                        n_missing_buckets = int(n - len(evts_for_trj))
                        self.evts[-1].append(
                            np.hstack((evts_for_trj, n_missing_buckets * [np.nan]))
                        )
                    if is_turn:
                        self.evt_durations[-1].append(
                            np.hstack((durations_for_trj, n_missing_buckets * [np.nan]))
                        )
                    if (
                        self.boundary_tp == "agarose"
                        or self.boundary_tp == "boundary"
                        or (
                            self.boundary_tp == "wall"
                            and boundary_orientation == self.opts.wall_orientation
                        )
                    ):
                        self._printBucketVals(
                            evts_for_trj, trj.f, msg=flyDesc(trj.f), prec=2
                        )

                    ContactEventTrainingComparison(
                        self.N,
                        t,
                        n,
                        rewards_for_fly,
                        trj,
                        evt_name,
                        self.boundary_tp,
                        boundary_orientation,
                        event_indices=idxs_all,
                        opts=self.opts,
                        save_stats=i + 1 == len(self.trx)
                        and j + 1 == len(boundary_orientations),
                        aux_data=(
                            {"contact_idxs": contact_idxs}
                            if "_turn" in evt_name
                            else {}
                        ),
                    ).calcContactMetrics()
                    self.calcContactlessRewardsForCSV(
                        evt_name, boundary_orientation, t, n, trj, idxs_all
                    )

    def print_sb_contact_output(self, evt_name, is_turn):
        """
        Prints the output of the synchronization bucket (SB) contact event analysis, including
        relative changes and metrics for each fly, based on the specified event type and whether
        it involves turning events.

        This method displays detailed results for the contact or turning events analyzed,
        indicating the relative change in contact events or turn durations across the experimental
        period. It adapts the output based on the type of boundary interaction (e.g., agarose or wall contacts)
        and the specific orientation of the wall involved in the event. Additionally, it handles the
        presentation of data based on the chosen reward boundary range option set in the analysis options.

        Parameters:
        - evt_name (str): The name of the event, determining the type of contact event and influencing
                        the output content.
        - is_turn (bool): Indicates whether the event is a turning event, affecting the calculation and
                        presentation of turn duration data.

        The method first determines the description of the boundary contact range based on the analysis options.
        It then iterates over each fly, printing the relative change in contact events or turn durations, along
        with additional statistics such as the start and end points of the analyzed range. The method also
        prepares and stores the events and, if applicable, turn durations for potential further analysis or export.

        Note:
        This method serves as the concluding step in presenting the analysis of contact events by SB, offering
        a clear and concise summary of the findings for each fly involved in the study.
        """
        self.bnd_contact_range_desc = "T1 first bucket to T2 last bucket"
        print(
            (
                "\nrelative change, %s, %s:"
                % (self.sb_contact_evt_log_header, self.bnd_contact_range_desc)
            )
        )
        if self.boundary_tp in ("agarose", "boundary"):
            tp_to_print = "tb"
        elif "turn" in evt_name:
            if "agarose" in evt_name:
                tp_to_print = "tb"
            else:
                tp_to_print = "all"
        else:
            tp_to_print = self.opts.wall_orientation
        for i, val in enumerate(self.boundary_event_rel_changes[evt_name][tp_to_print]):
            print(
                (
                    "  %s: %.2f" % (flyDesc(i), val * 100)
                    + ("%" if ~np.isnan(val) else "")
                    + (
                        (
                            " (%.2f to %.2f)"
                            % (
                                self.trx[i].boundary_event_rel_raw_stats[evt_name][
                                    tp_to_print
                                ][1],
                                self.trx[i].boundary_event_rel_raw_stats[evt_name][
                                    tp_to_print
                                ][2],
                            )
                        )
                        if 1
                        in self.trx[i].boundary_event_rel_raw_stats[evt_name][
                            tp_to_print
                        ]
                        and not np.isnan(
                            self.boundary_event_rel_changes[evt_name][tp_to_print][i]
                        )
                        else ""
                    )
                )
            )
        if not hasattr(self, "boundary_events"):
            self.boundary_events = {evt_name: np.array(self.evts)}
        else:
            self.boundary_events[evt_name] = np.array(self.evts)
        if (not is_turn) and hasattr(self, "evts_counts"):
            if not hasattr(self, "boundary_event_counts"):
                self.boundary_event_counts = {evt_name: np.array(self.evts_counts)}
            else:
                self.boundary_event_counts[evt_name] = np.array(self.evts_counts)
        if is_turn:
            array_to_save = np.array(self.evt_durations) / self.fps
            if not hasattr(self, "boundary_event_durations"):
                self.boundary_event_durations = {evt_name: array_to_save}
            else:
                self.boundary_event_durations[evt_name] = array_to_save

    def _extract_wall_contact_mask(self, traj):
        """
        Returns a boolean array aligned to video frames indicating wall contact,
        or None if unavailable.
        """
        try:
            leaf = traj.boundary_event_stats["wall"]["all"]["edge"]
        except Exception:
            return None
        m = leaf.get("boundary_contact", None)
        if m is None:
            return None
        m = np.asarray(m)
        if m.ndim != 1:
            return None
        return m.astype(bool, copy=False)

    def _extract_wall_contact_regions(self, traj):
        """
        Returns wall-contact regions as absolute-frame half-open intervals, or
        None if unavailable.
        """
        try:
            return traj.boundary_event_stats["wall"]["all"]["edge"][
                "boundary_contact_regions"
            ]
        except Exception:
            return None

    def contactEventsBySyncBucket(self, evt_name):
        """
        Analyzes and processes contact events by synchronization bucket for a specified event type.

        This method organizes contact events, including turns if specified in the event name, by sync buckets,
        facilitating the alignment of events across different trajectories or instances for comparative analysis. It encompasses
        a three-step process: setting up the contact events, processing them, and then printing the output.

        Parameters:
        - evt_name (str): The name of the event to analyze, indicating the type of contact event, with the presence of '_turn'
                        signifying whether the event is a turning event.

        The method first identifies the boundary orientations involved in the event, sets up the data structures for analyzing
        contact events by synchronization buckets, processes these events to generate relevant statistics, and finally prints
        the results in a structured format.

        Note:
        This method is integral to the analysis of contact events in video trajectories, where synchronization buckets are
        used to segment and analyze the temporal distribution and frequency of these events within the video data.
        """
        is_turn = "_turn" in evt_name
        boundary_orientations = self.get_boundary_orientations(evt_name)

        self.setup_sb_contact_events(evt_name, boundary_orientations, is_turn)

        self.process_sb_contact_events(evt_name, boundary_orientations, is_turn)

        self.print_sb_contact_output(evt_name, is_turn)

    def byPostBucket(self):
        """
        Executes a series of analyses related to the post-reward phase of the experiment, focusing on
        the positional and reward preference indices, as well as the calculation of rewards obtained by
        flies during this phase.

        This method serves as a high-level orchestrator that sequentially calls:
        - `positionalPiPost()` to calculate and report the positional preference index (PI) of flies,
          indicating their preference for specific areas within the arena during the post-reward phase.
        - `calcRewardsPost()` to calculate and report the number of rewards (entries into reward areas) obtained
          by the flies during the post-reward phase.
        - `rewardPiPost()` to calculate and report the reward PI, analyzing the flies' preference for one type
          of reward over another during the post-reward phase.

        Parameters:
        - None

        By aggregating these analyses, this method provides a comprehensive overview of flies' behavior
        and preferences in the post-reward phase, encapsulating their positional preferences, engagement
        with reward areas, and reward preferences in a structured and sequential manner.
        """
        self.positionalPiPost()
        self.calcRewardsPost()
        self.rewardPiPost()

    FRAC_OF_BUCK_FOR_PI = 0.05

    def positionalPiPost(self):
        """
        Calculates and reports the positional preference index (PI) of flies in post-reward
        conditions by analyzing their proximity to defined areas (circles) within the arena.

        This method evaluates the flies' positional preferences during the post-reward phase of
        the experiment, using a defined radius multiplier to determine the effective radius around
        points of interest (usually reward sites). The PI is calculated for each synchronization
        bucket during the post-reward phase, indicating the relative preference for one area over
        another, based on the fly's locations within these defined radii.

        The method iterates over each training session that includes a symmetric control (symmetric
        placement of rewards or other stimuli) and calculates the PI based on the fly's positions
        relative to the centers of interest. The PI is a ratio indicating the preference for one
        area over another, adjusted for the total number of frames the fly is within the defined
        radius of any area of interest.

        Notes:
        - The PI is calculated as `(nf[0] - nf[1]) / nfsum`, where `nf[0]` and `nf[1]` are the
          frame counts within the radius of the first and second areas of interest, respectively,
          and `nfsum` is the sum of these counts.
        - The method prints the PI values for each analyzed bucket in the post-reward phase, along
          with a summary that includes the total post-reward duration and the radius multiplier used
          for defining the area of interest.
        - Only the first fly's trajectory is analyzed in this implementation, and the method asserts
          that the trajectory data should not be marked as 'bad' to proceed with the analysis.
        """
        blm, rm = self.opts.piBucketLenMin, self.opts.radiusMult
        df = self._min2f(blm)
        self.posPI, self.posPITrns = [], []
        print(
            "\npositional PI (r*%s) by post bucket (%s min):"
            % (util.formatFloat(rm, 2), util.formatFloat(blm, 1))
        )

        trx = self.trx[0]  # fly 1
        (x, y), bad = trx.xy(), trx.bad()
        assert not bad
        for t in self.trns:
            if not t.hasSymCtrl():
                continue
            fi, la, pis, r = t.stop, t.postStop, [], t.r * rm
            print("%s (total post: %s)" % (t.name(), frame2hm(la - fi, self.fps)))
            while fi + df <= la:
                xb, yb = x[fi : fi + df], y[fi : fi + df]
                nf = [
                    np.count_nonzero(np.linalg.norm([xb - cx, yb - cy], axis=0) < r)
                    for (cx, cy, __) in t.circles()
                ]
                nfsum = sum(nf)
                pis.append(
                    np.nan
                    if nfsum < self.FRAC_OF_BUCK_FOR_PI * df
                    else (nf[0] - nf[1]) / nfsum
                )
                fi += df
            self._printBucketVals(["%.2f" % pi for pi in pis], f=0)
            self.posPITrns.append(t)
            self.posPI.append((pis[0] if pis and not bad else np.nan,))

    def calcRewardsPost(self):
        """
        Calculates and reports the number of calculated rewards obtained by flies during the post-reward
        phase of the experiment. This method focuses exclusively on rewards defined by the flies' entries
        into a defined reward area.

        The method iterates over each training session and fly, counting the entries into the reward area
        during the post-reward phase. The count starts from the transition point between the training and
        post-reward phases, adjusted for the number of non-post buckets to ensure focus on the post-reward
        analysis. Each fly's reward count is reported, providing insight into their engagement with the
        reward areas after the training sessions have concluded.
        """
        calc, ctrl, nnpb = True, False, self.numNonPostBuckets
        df = self._numRewardsMsg(False)
        self.numRewardsPost, self.numRewardsPostPlot = [], []
        for i, t in enumerate(self.trns):
            print(
                t.name()
                + (
                    "  (values in parentheses are still training)"
                    if i == 0 and nnpb > 0
                    else ""
                )
            )
            for f in self.flies:
                nOns = self._countOnByBucket(
                    t.stop - df * nnpb, t.postStop, df, calc, ctrl, f
                )
                if self.numPostBuckets is None:
                    VideoAnalysis.numPostBuckets = len(nOns)
                nOns1 = nOns[nnpb - 1 :]
                self._printBucketVals(
                    nOns1, f, msg=self._rewardType(calc, ctrl, f), nParen=1
                )
                self._append(self.numRewardsPost, nOns1, f, n=4)
                self._append(self.numRewardsPostPlot, nOns, f, n=self.numPostBuckets)

    def distBetweenCalcForCSV(self):
        """
        Prepares and returns a list of average distances between calculated rewards, along with the
        number of rewards, formatted for CSV export. This method processes the distances calculated
        before the experiment (pre-condition) and during each training session, adjusting for rewards
        obtained and handling cases with insufficient data by marking them as NaN.

        The method iterates over each training session and fly, extracting the average distances
        between calculated rewards and the number of rewards obtained. It handles various scenarios:
        - When no rewards are calculated or data is insufficient, it marks the distance as NaN and
          includes the count of rewards calculated.
        - It adjusts the values based on the training session and concatenates them to a list intended
          for CSV export.

        Parameters:
        - None

        Returns:
        - A list of strings, each representing the average distance between calculated rewards for a
          fly in a specific training session, formatted as "<average distance> (<number of rewards>)"
          or just "<average distance>" if the number of rewards is not applicable.

        This method facilitates the analysis and reporting of how the distance between rewards changes
        over the course of the experiment, providing insights into flies' interactions with the reward
        areas in relation to the number of rewards they obtained.
        """
        values = self.avgDistBtwnCalcPre
        n_bkts = int(len(self.avgDistancesByBkt[0]) / len(self.flies))
        for t in self.trns:
            bucket_offset = 0 if t.n == 1 else n_bkts - 2
            for f in self.flies:
                distBtwnCalcVals = self.avgDistBtwnCalc[(t.n - 1) * len(self.flies) + f]
                if np.isnan(distBtwnCalcVals[0]):
                    values.extend([np.nan, np.nan])
                elif np.isnan(distBtwnCalcVals[1]):
                    values.extend(
                        [
                            distBtwnCalcVals[0],
                            np.nan,
                        ]
                    )
                else:
                    values.extend(
                        list(self.avgDistBtwnCalc[(t.n - 1) * len(self.flies) + f])
                    )
            for f in self.flies:
                dist = self.avgDistancesByBkt[t.n - 1][n_bkts * f + bucket_offset]
                rewards_for_fly = self.numRewardsTot[1][0][f :: len(self.flies)]
                if not (
                    ~np.isnan(dist)
                    or len(rewards_for_fly[t.n - 1]) < bucket_offset + 1
                    or np.isnan(rewards_for_fly[t.n - 1][bucket_offset])
                ):
                    dist = np.nan
                values.append(dist)

        return values

    # returns list containing per-fly lists of reward PI values in the following
    # order: last 10 min of pre, T1's first sync bucket, T1's first two
    # post-buckets, T2's last sync bucket, T2's first two post-buckets, T3's last
    # sync bucket, and T3's first two post-buckets
    def rewardPiCombined(self):
        pis = []
        spacing = 1 if self.noyc else 2
        for f in self.flies:
            rpis, rpips = self.rewardPI[f::spacing], self.rewardPiPst[f::spacing]
            alt_rpips = self.rewardPiPstNoSync[f::spacing]
            postVals = []
            for i, rpip in enumerate(rpips):
                if i == 2:
                    # special format for training 3 - includes single bucket without sync
                    postVals.append([rpip[0], alt_rpips[i][0], rpip[1]])
                else:
                    postVals.append(rpip[0:2])
            postVals = util.concat(postVals)
            pis.append([self.rewardPIPre[f], rpis[0][0]] + postVals)
            for tIdx, valsIdx in ((1, 4), (2, 7)):
                if tIdx + 1 > len(self.trns):
                    continue
                if np.all(np.isnan(self.buckets)):
                    nBuckets = 0
                else:
                    # buckets marks the start/end indices, so the
                    # quantity is one fewer than the length.
                    nBuckets = len(self.buckets[tIdx]) - 1
                rpisForTrn = np.array(rpis[tIdx])
                pis[f].insert(
                    valsIdx,
                    # select one bucket back from the theoretical final bucket
                    (np.nan if nBuckets == 0 else rpisForTrn[nBuckets - 2]),
                )
        interspersed_pis = []
        for i in range(len(pis[0])):
            for j in range(len(pis)):
                interspersed_pis.append(pis[j][i])
        return [interspersed_pis]

    def rewardPiPost(self):
        """
        Calculate post-period PI and total target/control circle entries by bucket.

        POST_SYNC and RI_START_POST default to fixed: both flies count from post
        onset, including that frame, without waiting for control entry or skipping
        the first target entry. The standard and NoSync series therefore agree
        under the default policy; both are retained for existing consumers.
        Optional preceding training buckets retain their full counting intervals.
        """
        calc, blm, nnpb = True, self.opts.rpiPostBucketLenMin, self.rpiNumNonPostBuckets
        print(
            "\nreward PI by post %sbucket (%s min)"
            % ("" if POST_SYNC is ST.fixed else "sync ", util.formatFloat(blm, 1))
        )
        df = self._min2f(blm)
        self.rewardPiPst = []
        self.rewardPiPstNoSync = []
        self.numPostCrossings = []
        self.numPostCrossingsNoSync = []
        for i, t in enumerate(self.trns):
            print(
                t.name()
                + (
                    "  (values in parentheses are still training)"
                    if i == 0 and nnpb > 0
                    else ""
                )
            )
            pfi = util.none2val(self._postSyncBucket(t), t.postStop)
            fiRi = util.none2val(
                self._idxSync(RI_START_POST, t, pfi, t.postStop), t.postStop
            )
            for f in self.flies:
                for useSync in (True, False):
                    nOns = []
                    crossings = []
                    for ctrl in (False, True):
                        nOns.append(
                            util.concat(
                                self._countOnByBucket(fi, la, df, calc, ctrl, f, fiC)
                                for fi, la, fiC in (
                                    (t.stop - df * nnpb, t.stop, None),
                                    (pfi, t.postStop, fiRi if useSync else None),
                                )
                            )
                        )

                        if useSync and ctrl and t.n == len(self.trns):
                            self.numRewardsTotPrePost[3].append(np.sum(nOns[1]))
                    pis = util.prefIdx(nOns[0], nOns[1], n=self.opts.piTh)
                    crossings = np.add(nOns[0], nOns[1])
                    if self.rpiNumPostBuckets is None:
                        VideoAnalysis.rpiNumPostBuckets = (
                            nnpb + (t.len(post=True) - 3 * self.fps) // df
                        )
                    self._append(
                        self.rewardPiPst if useSync else self.rewardPiPstNoSync,
                        pis,
                        f,
                        n=self.rpiNumPostBuckets,
                    )
                    self._append(
                        (
                            self.numPostCrossings
                            if useSync
                            else self.numPostCrossingsNoSync
                        ),
                        crossings,
                        f,
                        n=self.rpiNumPostBuckets,
                    )
                    if useSync:
                        self._printBucketVals(
                            pis, f, msg=flyDesc(f), prec=2, nParen=nnpb
                        )

    # - - -

    # analyzes, e.g., time between rewards
    def byReward(self):
        self.byActualReward()
        self.byCalcReward()

    def byTraining(self):
        """
        Collects data having one value per training (and potentially per pre- and post-period).
        Updates the `pctInC` attribute based on the contents of the `pctInC` attribute of `Trajectory`
        instances in `self.trx`.

        The `pctInC` attribute is a dictionary with keys 'rwd' and 'custom', each containing
        lists of percentages for the reward circle and custom circle, respectively.
        """
        self.pctInC = {}

        # Iterate over the keys in the pctInC dictionary ('rwd' and 'custom')
        for key in ["rwd", "custom"]:
            self.pctInC[key] = [
                [trj.pctInC[key][i] for trj in self.trx if not trj._bad]
                for i in range(len(self.trx[0].pctInC[key]))
            ]

    def _byRewardMsg(self, calc):
        """
        Prints a message specifying the criteria for comparing rewards in the experiment based on
        the calculation type, and returns the number of rewards to compare.

        This method outputs a message to indicate the comparison being made between sets of rewards
        within the experiment, specifically stating whether the comparison is based on calculated or
        actual rewards. It details the number of rewards in the first set versus the next set for
        comparison, as specified in the experiment options.

        Parameters:
        - calc (bool): Indicates whether the comparison is based on calculated rewards (True) or actual
                       rewards (False).

        Returns:
        - int: The number of rewards specified for comparison, as defined in the experiment options.

        The method is primarily used for logging purposes, to clearly communicate the basis of reward
        comparisons being conducted as part of the experiment's analysis.
        """
        nrc = self.opts.numRewardsCompare
        print("\nby %s reward: (first %d vs. next %d)" % (cVsA_l(calc), nrc, nrc))
        return nrc

    def _plot(self, sp, data, title, xlabel, ylabel, ylim, f=None):
        """
        Creates a subplot with data and optional moving averages, customized with titles, labels, and limits.

        This method generates a plot or a subplot within a larger figure, plotting the raw data along with
        moving averages for specified window sizes. It's designed to be flexible, allowing customization of
        the plot's appearance, including the color and style of the lines, the plot title, axis labels, and
        the y-axis limits. Special handling is provided for certain cases, such as when plotting data for a
        single fly.

        Parameters:
        - sp (tuple): Subplot configuration as a tuple (nrows, ncols, index), specifying the layout and
                      position of the subplot within a figure.
        - data (list or np.array): The data to be plotted.
        - title (str): The title of the plot.
        - xlabel (str): Label for the x-axis.
        - ylabel (str): Label for the y-axis.
        - ylim (tuple): A tuple specifying the limits of the y-axis (min, max).
        - f (int, optional): Specifies whether the plot is for a single fly (f=1) or for aggregated data.
                             Certain lines or averages may be omitted based on this parameter.

        The method supports visualization for analyzing trends in the data, with conditional plotting of
        moving averages using different window sizes (e.g., 25, 50, 100, 200) to smooth the data and reveal
        underlying patterns. The color and style of these lines can be adjusted, and specific configurations
        are applied based on the context of the data being plotted (e.g., data for a single fly versus
        aggregated data).

        Note:
        This method is intended for internal use within the class for data visualization purposes, especially
        when analyzing time series data or distances in an experimental context.
        """

        def xrng(ys, off=0):
            return list(range(1 + off, len(ys) + 1 + off))

        ax = plt.subplot(*sp)
        if f != 1:
            plt.plot(xrng(data), data, color="0.5")
        for i, (n, c) in enumerate(
            ((25, (0.5, 0.5, 0)), (50, "g"), (100, "b"), (200, "r"))
        ):
            if f == 1 and n != 100:
                continue
            if len(data) > n:
                avgs = np.convolve(data, np.ones(n) / n, mode="valid")
                plt.plot(xrng(avgs), avgs, color=c, linestyle="--" if f == 1 else "-")
                if sp[2] == 1:
                    plt.text(
                        0.75,
                        0.85 - i * 0.08,
                        "n = %d" % n,
                        color=c,
                        transform=ax.transAxes,
                    )
        if title:
            plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.ylim(*ylim)

    def _firstNVsNext(self, data, n, lbl, appendTo, f=None):
        """
        Compares and reports the averages of the first N and the next N data points in a given dataset,
        optionally for a specific entity (e.g., a fly). This method calculates the mean of these segments
        and appends the results to a provided list. It also prints a summary of the comparison, indicating
        average values or noting if the data is considered 'bad' and thus not suitable for analysis.

        Parameters:
        - data (list or np.array): The dataset from which to extract and compare segments.
        - n (int): The number of data points in each segment for comparison.
        - lbl (str): A label describing the data being compared (e.g., "time between [s]", "distance between").
        - appendTo (list): A list to which the comparison results (tuples of averages) will be appended.
        - f (int, optional): An identifier for a specific entity within the dataset, such as a fly number.
                             If provided, the comparison is considered in the context of this entity.

        The method segments the data into the first N and next N points, calculates the mean of each segment,
        and handles cases where the dataset is insufficient (marking such comparisons as NaN). It's designed
        to support analyses where comparing sequential segments of data is meaningful, such as analyzing
        behavioral changes or performance over time.

        Note:
        This method is particularly useful in experimental contexts where understanding the change or
        difference between sequential segments of data can provide insights into behavioral or performance
        trends, especially when analyzing time series data or spatial measurements.
        """
        bad = self._bad(f)
        a = tuple(
            (
                np.mean(data[i * n : (i + 1) * n])
                if not self._bad(f) and (i + 1) * n <= len(data)
                else np.nan
            )
            for i in range(2)
        )
        appendTo.append(a)
        print(
            "  avg. %s%s: %s"
            % (
                lbl,
                "" if f is None else " (%s)" % (flyDesc(f)),
                self._vals("%.1f vs. %.1f" % a, f),
            )
        )

    def _distTrav(self, f, on):
        """
        Calculates the distances traveled by a fly between consecutive rewards, ensuring the sum of
        these distances matches the total distance traveled from the first to the last reward.

        This method iterates through pairs of consecutive rewards, calculating the distance traveled
        by the fly between each pair. It is designed to work with individual flies, identified by
        their index, and uses the trajectory data stored in the class to perform the calculations.

        Parameters:
        - f (int): The index of the fly for which to calculate distances.
        - on (list or np.array): A list or array of reward occurrence times for the specified fly.

        Returns:
        - list: A list of distances traveled between consecutive rewards. If the fly's trajectory is
                marked as 'bad' or if there are no rewards, an empty list is returned.

        This method is crucial for analyzing the spatial dynamics of how flies interact with rewards
        over time, providing a detailed look at the distances covered in pursuit of these rewards.

        Note:
        - The method asserts that the sum of individual distances matches the total distance from the
          first to the last reward, serving as a consistency check for the trajectory data.
        """
        if self._bad(f):
            return []
        trx, db = self.trx[f], []
        for fi, la in zip(on[:-1], on[1:]):
            db.append(trx.distTrav(fi, la))
        dt = trx.distTrav(on[0], on[-1]) if len(on) else np.nan
        assert not db or np.isnan(dt) or np.isclose(sum(db), dt)
        return db

    def byActualReward(self):
        """
        Analyzes and compares the time and distance between actual rewards obtained by flies
        during training sessions. This method calculates the average time and distance between
        the first N rewards and the subsequent N rewards, where N is specified by the experiment's
        configuration. It also generates plots for these metrics if visualization is enabled.

        The method iterates over each training session, extracting the actual reward occurrences
        for each fly and then calculating the time intervals and distances between rewards. It
        leverages the `_firstNVsNext` method to compare these intervals and distances for the first
        N rewards versus the next N rewards, appending the results to class attributes for further
        analysis or reporting. If plotting is enabled, it visualizes these comparisons for each
        training session and each fly, showcasing the temporal and spatial dynamics of reward
        interactions.

        Parameters:
        - None

        This method provides a detailed look at how flies' interactions with rewards evolve over
        the course of training, highlighting any changes in behavior that may occur as flies become
        more experienced or fatigued. By comparing the first N rewards to the next N, it offers
        insights into learning patterns, efficiency changes, or preferences that develop over time.

        Note:
        - The comparison metric (time or distance between rewards) and the number of rewards to compare
          (N) are configurable, allowing for flexible analysis tailored to specific experimental goals.
        - Visualization of these metrics is optional and can be controlled through the experiment's
          configuration settings, aiding in the interpretation and presentation of the findings.
        """
        nrc = self._byRewardMsg(False)
        self.avgTimeBetween, self.avgDistBetween = [], []
        if self.opts.showPlots:
            plt.figure(util.basename(self.fn), (20, 10))
        for i, t in enumerate(self.trns):
            print(t.name())
            tnl, xlbl = t.name(short=False), "reward"
            on = self._getOn(t)
            nr = len(on) if self.opts.plotAll else nrc * 2 + 1
            on1 = on[:nr]

            ylbl = "time between [s]"
            tb = np.diff(on1) / self.fps
            self._firstNVsNext(tb, nrc, ylbl, self.avgTimeBetween)
            if self.opts.showPlots:
                self._plot((2, 3, 1 + i), tb, tnl, xlbl, ylbl, (0, 40))

            ylbl = "distance between"
            for f in self.flies:
                db = self._distTrav(f, on1)
                self._firstNVsNext(db, nrc, ylbl, self.avgDistBetween, f)
                if self.opts.showPlots and not self._bad(f):
                    self._plot((2, 3, 4 + i), db, None, xlbl, ylbl, (0, 1600), f)

    def calcDistanceBetweenRewardsPre(self):
        """
        Calculates the average distance traveled by each fly between rewards in the pre-reward phase,
        specifically within a ten-minute window leading up to the start of the first training session.

        This method assesses the flies' movement in relation to reward locations before any training has
        commenced, offering insights into their natural movement patterns or initial exploratory behavior.
        For each fly, it filters reward events occurring within the ten-minute pre-training window and
        calculates the average distance traveled between these reward points.

        The method accounts for cases where flies are marked as having bad data or where the number of
        reward events does not meet a predefined threshold (`piTh`), setting the average distance for
        these cases to NaN. The calculated averages are stored for each fly, providing a basis for
        comparison with post-training behavior or for analyzing initial exploratory tendencies.

        Parameters:
        - None

        Notes:
        - The analysis is limited to a ten-minute window immediately preceding the first training session,
          focusing on pre-training exploratory behavior.
        - Flies with insufficient reward events or marked as 'bad' are excluded from the calculation, ensuring
          the reliability of the data considered in the analysis.
        - The resulting average distances are appended to `avgDistBtwnCalcPre`, offering a concise summary of
          pre-training movement in relation to reward locations for each fly.
        """
        self.avgDistBtwnCalcPre = []
        ten_min_in_frames = self.fps * 10 * 60
        reward_range = slice(self.trns[0].start - ten_min_in_frames, self.trns[0].start)
        for f in self.flies:
            if self.trx[f].bad():
                self.avgDistBtwnCalcPre.append(np.nan)
                continue
            on = self.trx[f].en[False]
            on = on[(on >= reward_range.start) & (on < reward_range.stop)]
            if len(on) < self.opts.piTh:
                self.avgDistBtwnCalcPre.append(np.nan)
                continue
            db = np.array(self._distTrav(f, on))
            self.avgDistBtwnCalcPre.append(np.mean(db))

    def is_excluded_pair(self, f, t_idx, b_idx):
        """
        Return True if either this fly or its yoked control partner
        is excluded for the given training t_idx and bucket b_idx.
        """
        if self.noyc or bool(getattr(self.opts, "independent_exclusion", False)):
            return self.reward_exclusion_mask[t_idx][f][b_idx]

        partner = 1 - f
        return (
            self.reward_exclusion_mask[t_idx][f][b_idx]
            or self.reward_exclusion_mask[t_idx][partner][b_idx]
        )

    def byCalcReward(self):
        """
        Analyzes calculated rewards obtained by flies, evaluating the time and distance between
        these rewards. This method extends the analysis to include pre-experiment calculations
        and comparisons for each training session.

        Initially, the method calculates the average distance between calculated rewards before
        the experiment starts. It then iterates through each training session, analyzing the
        calculated rewards obtained by each fly. For each fly, it calculates:
        - The time intervals between consecutive calculated rewards.
        - The distances traveled between consecutive calculated rewards.

        The analysis compares the first N calculated rewards to the subsequent N, where N is a
        configurable number specified in the experiment's settings. The method prints the training
        session names and computes the average time and distance between calculated rewards, appending
        these averages to class attributes for further analysis or reporting.

        Parameters:
        - None

        This method provides insights into the behavioral dynamics of flies in relation to calculated
        rewards, highlighting how their interactions with reward areas evolve over the course of the
        training. By focusing on calculated rewards, it offers an understanding of flies' movements
        and decisions based on their perception of reward locations, rather than actual reward delivery.

        Note:
        - The method prepares data for potential visualization, plotting the results if enabled in
          the experiment's configuration settings. It is particularly useful for assessing learning
          patterns, efficiency changes, or preferences that develop over time in response to calculated
        rewards.
        """
        nrc = self._byRewardMsg(True)
        self.avgTimeBtwnCalc, self.avgDistBtwnCalc = [], []
        self.avgDistancesByBkt = []
        self.calcDistanceBetweenRewardsPre()
        for t in self.trns:
            print(t.name())
            self.avgDistancesByBkt.append([])
            on = [self._getOn(t, True, f=f) for f in self.flies]
            db = [np.array(self._distTrav(f, on[f])) for f in self.flies]
            for f in self.flies:
                tb = np.diff(on[f][: nrc * 2 + 1]) / self.fps
                self._firstNVsNext(tb, nrc, "time between [s]", self.avgTimeBtwnCalc, f)
            for f in self.flies:
                if t.n == len(self.trns) and f == 0:
                    self.t_lengths_for_plot = []
                    if self.opts.wall:
                        self.t_length_contactless_mask = []
                self._firstNVsNext(
                    db[f], nrc, "distance between", self.avgDistBtwnCalc, f
                )
                if self._bad(f):
                    self.avgDistancesByBkt[-1].extend(
                        [np.nan] * (len(self.buckets[t.n - 1]) - 1)
                    )
                    continue
                num_rewards = self.numRewardsTot[1][0][f :: len(self.flies)][t.n - 1]
                for i, bkt in enumerate(self.buckets[t.n - 1][:-1]):
                    bkt_range = [bkt, self.buckets[t.n - 1][i + 1]]
                    if (
                        None in bkt_range
                        or np.any(np.isnan(bkt_range))
                        or num_rewards[i] < self.opts.piTh
                    ):
                        self.avgDistancesByBkt[-1].append(np.nan)
                        continue
                    distance_mask = (on[f] > bkt_range[0]) & (on[f] <= bkt_range[1])
                    if np.all(distance_mask == False):
                        self.avgDistancesByBkt[-1].append(np.nan)
                        continue
                    distance_mask[util.trueRegions(distance_mask)[0].stop - 1] = False
                    if t.n == 3 and f == 0:
                        new_t_lengths = db[f][distance_mask[:-1]]
                        self.t_lengths_for_plot.extend(new_t_lengths)
                        reward_idxs = on[f][distance_mask]

                        if self.opts.wall:
                            bcis = self.trx[f].boundary_event_stats["wall"]["all"][
                                "edge"
                            ]["contact_start_idxs"]
                            new_t_length_contactless_mask = np.zeros(
                                (len(new_t_lengths)), dtype=int
                            )
                            prev_rew = reward_idxs[0]
                            for j, rew_idx in enumerate(reward_idxs[1:]):
                                if len(bcis[(bcis > prev_rew) & (bcis < rew_idx)]) == 0:
                                    new_t_length_contactless_mask[j] = 1
                                prev_rew = rew_idx
                            self.t_length_contactless_mask.extend(
                                new_t_length_contactless_mask
                            )

                    self.avgDistancesByBkt[-1].append(
                        np.mean(db[f][distance_mask[:-1]])
                    )
                if t.n == len(self.trns) and f == 0:
                    self.t_lengths_for_plot = np.array(self.t_lengths_for_plot)
                    if self.opts.wall:
                        self.t_length_contactless_mask = np.array(
                            self.t_length_contactless_mask
                        ).astype(bool)

    def _mean_and_shortest_tail_idx(
        self,
        x: np.ndarray,
        *,
        q: float,
        n_min: int,
        k_floor: int,
    ) -> tuple[float, np.ndarray]:
        """
        Return (mean_of_shortest_tail, idx_used_into_original_x).

        idx_used is the indices (into x) of the k shortest finite entries used.
        If not enough data, returns (np.nan, empty idx).
        """
        x = np.asarray(x, dtype=float)
        finite = np.isfinite(x)
        if finite.sum() < max(2, int(n_min)):
            return np.nan, np.asarray([], dtype=int)

        idx_f = np.flatnonzero(finite)
        xf = x[idx_f]
        n = xf.size

        # Number of segments in tail:
        # - "shortest q%" => ceil(q*n)
        # - enforce k_floor
        k = int(np.ceil(float(q) * float(n)))
        k = max(int(k_floor), k)
        k = min(k, n)

        # Indices (within xf) of the k smallest
        ord_k = np.argpartition(xf, k - 1)[:k]
        # Map back to original x indices
        idx_used = idx_f[ord_k]

        mean_val = float(np.mean(x[idx_used])) if idx_used.size else np.nan
        return mean_val, np.sort(idx_used)

    def plot_shortest_tail_examples(
        self,
        *,
        trn_index: int,
        fly: int,
        num: int = 6,
        pad: int = 5,
        zoom: bool = True,
        zoom_radius_mm: float | None = None,
        title_suffix: str = "",
    ):
        """
        Plot up to `num` stored shortest-tail intervals for (trn_index, fly),
        using EventChainPlotter.plot_between_reward_interval.
        """
        if (
            not hasattr(self, "shortestTailExamples")
            or self.shortestTailExamples is None
        ):
            print(
                "[plot_shortest_tail_examples] No stored examples; run with keep_examples=True."
            )
            return

        ex = self.shortestTailExamples[trn_index].get(fly, [])
        if not ex:
            print(
                f"[plot_shortest_tail_examples] No examples for fly {fly}, trn {trn_index+1}."
            )
            return

        trj = self.trx[fly] if isinstance(self.trx, dict) else None
        if trj is None:
            # adapt this line to however you access trajectories by fly id
            trj = next((t for t in self.trx if getattr(t, "f", None) == fly), None)
        if trj is None:
            print(
                f"[plot_shortest_tail_examples] Could not locate trajectory for fly {fly}."
            )
            return

        ecp = EventChainPlotter(trj=trj, va=self)
        for i, item in enumerate(ex[: max(1, int(num))]):
            ecp.plot_between_reward_interval(
                trn_index=trn_index,
                start_reward=item["start_reward"],
                end_reward=item["end_reward"],
                pad=pad,
                zoom=zoom,
                zoom_radius_mm=zoom_radius_mm,
                title_suffix=f"{title_suffix} | tail seg {i+1} (db={item['dist']:.2f})",
            )

    def export_shortest_tail_examples(
        self,
        *,
        trainings=None,
        flies=None,
        topk: int = 6,
        num_intervals: int = 6,
        pad: int = 5,
        zoom: bool = True,
        zoom_radius_mm: float | None = None,
        outdir: str | None = None,
        pick: str = "largest_delta",  # or "random"
    ):
        """
        Export plots for between-reward intervals that *actually contributed* to the
        shortest-tail mean metric.

        If `flies` is None, selects up to `topk` flies automatically per training.
        """
        if (
            not hasattr(self, "shortestTailExamples")
            or self.shortestTailExamples is None
        ):
            print(
                "[export_shortest_tail_examples] No stored examples. Run shortest-tail with keep_examples=True."
            )
            return

        if trainings is None:
            t_indices = list(range(len(self.trns)))
        else:
            t_indices = sorted(
                {int(t) - 1 for t in trainings if 1 <= int(t) <= len(self.trns)}
            )

        meta = getattr(self, "shortestTailMeta", {}) or {}
        q = meta.get("q", None)
        n_min = meta.get("n_min", None)
        k_floor = meta.get("k_floor", None)
        video_id = os.path.splitext(os.path.basename(self.fn))[0]

        base_outdir = outdir or "imgs/between_rewards/shortest_tail_examples"
        os.makedirs(base_outdir, exist_ok=True)

        def _auto_pick_flies(vals: np.ndarray, fly_ids: list[int]) -> list[int]:
            ok = np.isfinite(vals)
            if not ok.any():
                return []

            v = vals.copy()
            mu = float(np.nanmean(v))
            if pick == "random":
                idx = np.flatnonzero(ok)
                rng = np.random.default_rng(0)
                rng.shuffle(idx)
                idx = idx[: int(topk)]
                return [fly_ids[i] for i in idx]

            # default: largest deviation from mean
            dev = np.abs(v - mu)
            dev[~ok] = -np.inf
            idx = np.argsort(dev)[::-1][: int(topk)]
            return [fly_ids[i] for i in idx if np.isfinite(dev[i])]

        # fly IDs used in the per-fly array order
        fly_ids = [f for f in self.flies if (self.noyc or f == 0)]  # mirrors your loop

        for ti in t_indices:
            vals = self.shortestTailMeanDistByTrn[ti]
            if vals is None:
                print(
                    f"[export_shortest_tail_examples] No shortest-tail values for trn {ti+1}."
                )
                continue

            if flies is None:
                chosen_flies = _auto_pick_flies(vals, fly_ids)
            else:
                chosen_flies = [int(f) for f in flies]

            if not chosen_flies:
                print(
                    f"[export_shortest_tail_examples] No flies selected for trn {ti+1}."
                )
                continue

            # per training subdir
            trn_dir = os.path.join(base_outdir, f"trn{ti+1}")
            os.makedirs(trn_dir, exist_ok=True)

            for f in chosen_flies:
                if self._bad(f):
                    continue
                ex = self.shortestTailExamples[ti].get(f, [])
                if not ex:
                    continue

                # get the fly’s per-training metric for labeling
                try:
                    i_f = fly_ids.index(f)
                    v_f = vals[i_f]
                except Exception:
                    v_f = np.nan

                # trajectory + plotter
                trj = self.trx[f]
                ecp = EventChainPlotter(trj=trj, va=self)

                suffix = (
                    f"[q={q}, n_min={n_min}, k_floor={k_floor}] tail_mean={v_f:.2f}mm"
                )

                for j, item in enumerate(ex[: max(1, int(num_intervals))]):
                    sr = item["start_reward"]
                    er = item["end_reward"]

                    out_path = os.path.join(
                        trn_dir,
                        f"{video_id}__fly{f}_seg{j+1}_rw{sr}-{er}_pad{int(pad)}.png",
                    )
                    ecp.plot_between_reward_interval(
                        trn_index=ti,
                        start_reward=sr,
                        end_reward=er,
                        pad=pad,
                        zoom=zoom,
                        zoom_radius_mm=zoom_radius_mm,
                        out_path=out_path,
                        title_suffix=suffix,
                    )

    def byShortestBetweenRewardDistances(
        self,
        *,
        trainings=None,
        q: float = 0.05,
        n_min: int = 15,
        k_floor: int = 3,
        calc: bool = True,
        ctrl: bool = False,
        keep_examples: bool = True,
        max_examples_per_fly: int = 10,
    ):
        """
        For each selected training session, compute per-fly mean distance among the
        shortest-tail between-reward segments, then aggregate across flies.

        Parameters
        ----------
        trainings : sequence[int] | None
            1-based training indices to compute. If None, compute all trainings.
        q : float
            Tail fraction (default 0.05).
        n_min : int
            Minimum number of segments per fly/training required to compute metric.
        k_floor : int
            Minimum number of segments used in shortest-tail mean.
        calc : bool
            If True, use calculated rewards (Trajectory.en[ctrl]) instead of delivered rewards (self.on)
        ctrl : bool
            Only relevant when calc=True; chooses which 'en' stream to use.
        keep_examples : bool
            If True, store which between-reward intervals were used to compute each
            fly's shortest-tail mean. These can be passed to
            EventChainPlotter.plot_between_reward_interval(...)
        max_examples_per_fly : int
            Maximum number of examples to save if keep_examples=True.
        """
        # Resolve which trainings to compute (internal indices)
        if trainings is None:
            t_indices = list(range(len(self.trns)))
        else:
            # parse_training_selector is 1-based.
            t_indices = []
            for ti in trainings:
                try:
                    t0 = int(ti) - 1
                except Exception:
                    continue
                if 0 <= t0 < len(self.trns):
                    t_indices.append(t0)
        t_indices = sorted(set(t_indices))

        px_per_mm = self.ct.pxPerMmFloor() * self.xf.fctr

        # Per-training per-fly arrays (aligned to self.trns length)
        self.shortestTailMeanDistByTrn = [None] * len(self.trns)
        self.shortestTailMeanDistByTrn_mean = [np.nan] * len(self.trns)
        self.shortestTailMeanDistByTrn_n = [0] * len(self.trns)
        self.shortestTailMeta = dict(
            q=q, n_min=n_min, k_floor=k_floor, trainings=trainings, calc=calc, ctrl=ctrl
        )

        # Store which intervals were used (per training, per fly)
        # Structure:
        #   self.shortestTailExamples[ti][f] = list of dicts:
        #       {"start_reward": int, "end_reward": int, "dist": float, "seg_idx": int}
        self.shortestTailExamples = (
            [dict() for _ in range(len(self.trns))] if keep_examples else None
        )

        for ti in t_indices:
            t = self.trns[ti]
            vals = []

            for f in self.flies:
                if not self.noyc and f != 0:
                    continue
                if self._bad(f):
                    vals.append(np.nan)
                    if keep_examples:
                        self.shortestTailExamples[ti][f] = []
                    continue

                # rewards per fly during training
                on = self._getOn(t, calc=calc, ctrl=ctrl, f=f)
                if on is None or len(on) < 2:
                    vals.append(np.nan)
                    if keep_examples:
                        self.shortestTailExamples[ti][f] = []
                    continue

                on = np.asarray(on, dtype=int)
                db = (
                    np.asarray(self._distTrav(f, on), dtype=float) / px_per_mm
                )  # len(db) == len(on)-1
                mean_val, idx_used = self._mean_and_shortest_tail_idx(
                    db, q=q, n_min=n_min, k_floor=k_floor
                )
                vals.append(mean_val)

                if keep_examples:
                    examples = []
                    # idx_used are indices into db, and db[i] corresponds to on[i] -> on[i+1]
                    for seg_i in idx_used[: max(0, int(max_examples_per_fly))]:
                        sr = int(on[seg_i])
                        er = int(on[seg_i + 1])
                        d = float(db[seg_i]) if np.isfinite(db[seg_i]) else np.nan
                        examples.append(
                            dict(
                                start_reward=sr,
                                end_reward=er,
                                dist=d,
                                seg_idx=int(seg_i),
                            )
                        )
                    self.shortestTailExamples[ti][f] = examples

            vals = np.asarray(vals, dtype=float)
            self.shortestTailMeanDistByTrn[ti] = vals
            self.shortestTailMeanDistByTrn_mean[ti] = (
                float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
            )
            self.shortestTailMeanDistByTrn_n[ti] = int(np.isfinite(vals).sum())

    # - - -

    # - - -

    # analyze after RDP simplification
    def rdpAnalysis(self):
        blm, eps, t = 10, self.opts.rdp, self.trns[-1]
        print("\nanalysis after RDP simplification (epsilon %.1f)" % eps)
        self.rdpInterval = "last %s min of %s" % (util.formatFloat(blm, 1), t.name())
        print(self.rdpInterval)
        assert self.circle and len(self.trns) == 3 and t.tp is t.TP.center
        self.rdpAvgLL, self.rdpTA = [], []
        on = self._getOn(t)
        f1, d, ta = None, [[], []], [[], []]
        for f2 in util.inRange(on, t.stop - self._min2f(blm), t.stop):
            if f1:
                for f in self.flies:
                    sxy = self.trx[f].xyRdp(f1, f2 + 1, epsilon=eps)
                    d[f].extend(util.distances(sxy[0]))
                    ta[f].append(util.turnAngles(sxy[0]))
            f1 = f2
        print("avg. line length")
        for f in self.flies:
            mll = np.mean(d[f]) if len(d[f]) >= RDP_MIN_LINES else np.nan
            print("  %s: %.1f" % (flyDesc(f), mll))
            self._append(self.rdpAvgLL, mll, f)
        print("turn analysis")
        for f in self.flies:
            nt, ndc = 0, 0
            for ta1 in ta[f]:
                tas = np.sign(ta1)
                assert np.count_nonzero(tas) == len(tas) == len(ta1)
                # note: RDP should guarantee there are no 0-degree turns
                nt += len(tas)
                ndc += np.count_nonzero(np.diff(tas))
            print(
                "  %s: same direction: %s  number turns: %d"
                % (flyDesc(f), "{:.2%}".format((nt - ndc) / nt) if nt else "-", nt)
            )
            self.rdpTA.append(None if self._bad(f) else ta[f])

    # - - -

    # calculate chamber background
    # note: used for both heatmaps and LED detector; only one background saved
    #  currently (correct only if heatmaps and LED detector not used together)
    def background(self, channel=BACKGROUND_CHANNEL, indent=0):
        if self.bg is None:
            print(" " * indent + "calculating background (channel: %d)..." % channel)
            n, nf, nmax, frames = 0, 11, self.trns[-1].postStop, []
            dn = nmax * 0.8 / nf
            for i in range(nf):
                n += random.randint(util.intR(0.2 * dn), util.intR(1.8 * dn))
                frames.append(
                    util.toChannel(util.readFrame(self.cap, min(n, nmax - 1)), channel)
                )
            self.bg = np.median(frames, axis=0)
        return self.bg

    # note: assumes template coordinates
    #  e.g., for large chamber w/out yoked controls, mirror() makes flies 1-3
    #   look like fly 0
    # TODO: replace with Xformer's built-in _mirror()?
    def mirror(self, xy):
        if self.ct in (CT.large, CT.large2):
            sep = 321 if self.ct is CT.large2 else 268
            return [
                2 * sep - xy[0] if self.ef % 2 else xy[0],
                2 * sep - xy[1] if self.noyc and self.ef > 1 else xy[1],
            ]
        else:
            return xy

    def _heatmapBounds(self, f):
        if self.ct is CT.regular:
            xym = np.array(((-30, 108)[f], -24))
            xyM = np.array(((90, 228)[f], 164))
        elif self.ct is CT.htl:
            # First-pass HTL support: start with the canonical local chamber floor
            # and extend it slightly so the heatmap is not clipped to the floor.
            floor_tl, floor_br = self.ct.value["floor"]
            sw = 15
            xym = np.array((floor_tl[0] - sw, floor_tl[1] - sw))
            xyM = np.array((floor_br[0] + sw, floor_br[1] + sw))
        elif self.ct is CT.large:
            sw = 36
            xym = np.array((4 - sw, (4 - sw, 286)[f]))
            xyM = np.array((250, (250, 532 + sw)[f]))
        elif self.ct is CT.large2:
            sw = 37
            xym = np.array((5 - sw, (5 - sw, 339.5)[f]))
            xyM = np.array((302.5, (302.5, 637 + sw)[f]))
        else:
            error("heatmap not yet implemented")
        return xym, xyM

    def _heatmapCoords(self, trx, f, fi, la):
        if self.ct is CT.htl:
            return [a[fi:la] for a in self.xf.f2t(trx.x, trx.y, f=self.trxf[f])]
        return self.mirror([a[fi:la] for a in self.xf.f2t(trx.x, trx.y)])

    def _heatmapTrainingFrameRange(self, t):
        """Return the requested training heatmap window, or None if unavailable."""
        bucket = getattr(self.opts, "hm_sync_bucket", None)
        head_minutes = getattr(self.opts, "hm_sync_bucket_head_minutes", None)
        tail_minutes = getattr(self.opts, "hm_sync_bucket_tail_minutes", None)
        portion_minutes = head_minutes if head_minutes is not None else tail_minutes
        if bucket is None:
            if portion_minutes is not None:
                raise ValueError(
                    "--hm-sync-bucket-head-minutes and "
                    "--hm-sync-bucket-tail-minutes require --hm-sync-bucket"
                )
            return t.start, t.stop
        if bucket < 1:
            raise ValueError("--hm-sync-bucket must be >= 1")
        if portion_minutes is not None and portion_minutes > self.opts.syncBucketLenMin:
            raise ValueError(
                "Heatmap sync-bucket portion must not exceed --sb "
                f"({self.opts.syncBucketLenMin:g} min)"
            )

        df = self._min2f(self.opts.syncBucketLenMin)
        sync_start, _, _ = self._syncBucket(t, df)
        if sync_start is None or not np.isfinite(sync_start):
            return None

        fi = int(sync_start + (bucket - 1) * df)
        la = fi + df
        # Match the other sync-bucket analyses: only complete buckets count.
        if la > t.stop:
            return None
        if portion_minutes is not None:
            portion_frames = self._min2f(portion_minutes)
            if head_minutes is not None:
                la = fi + portion_frames
            else:
                fi = la - portion_frames
        return fi, la

    def _heatmapPreTrainingFrameRange(self):
        """Return the fixed trailing pre-training heatmap window, if complete."""
        if not self.trns or not hasattr(self, "startPre"):
            return None
        la = int(self.trns[0].start)
        fi = la - self._min2f(self.opts.hm_pre_minutes)
        if fi < self.startPre:
            return None
        return fi, la

    def _debugHeatmapAlignment(
        self, *, trx, t, f, fi, la, xym, xyM, xy, fiRi=None, period="training"
    ):
        if not (getattr(self.opts, "hm_align_debug", False) and self.ct is CT.htl):
            return

        finite = np.isfinite(xy[0]) & np.isfinite(xy[1])
        x_all = xy[0][finite]
        y_all = xy[1][finite]

        walking = np.asarray(trx.walking[fi:la], dtype=bool)
        keep = finite & walking
        if period == "post" and fiRi is not None and fiRi > fi:
            keep[: fiRi - fi] = False
        x_walk = xy[0][keep]
        y_walk = xy[1][keep]

        oob = False
        if x_all.size and y_all.size:
            oob = not (
                xym[0] < np.nanmin(x_all)
                and np.nanmax(x_all) < xyM[0]
                and xym[1] < np.nanmin(y_all)
                and np.nanmax(y_all) < xyM[1]
            )

        circle_msg = "none"
        if period == "training" and t.circles(f):
            cx, cy, r = t.circles(f)[0]
            cxy = self.xf.f2t(cx, cy, f=self.trxf[f])
            local_cxy = util.tupleSub(cxy, xym)
            circle_msg = (
                f"center_local=({local_cxy[0]:.2f}, {local_cxy[1]:.2f}) "
                f"center_global=({cxy[0]:.2f}, {cxy[1]:.2f}) r={r}"
            )

        def _fmt(vals):
            if vals.size:
                return f"{np.min(vals):.2f}..{np.max(vals):.2f}"
            return "empty"

        print(
            "[hm-align] %s fly_local=%d fly_abs=%d %s row=%s "
            "frames=%d..%d bounds=(%.2f, %.2f)->(%.2f, %.2f) "
            "x_all=%s y_all=%s x_walk=%s y_walk=%s oob=%s circle=%s"
            % (
                util.basename(self.fn),
                f,
                self.trxf[f],
                t.sname(),
                period,
                fi,
                la,
                xym[0],
                xym[1],
                xyM[0],
                xyM[1],
                _fmt(x_all),
                _fmt(y_all),
                _fmt(x_walk),
                _fmt(y_walk),
                oob,
                circle_msg,
            )
        )

    def _calculateHeatmapForFrameRange(
        self, *, trx, t, f, fi, la, xym, xyM, bins, rng, period, fiRi=None
    ):
        """Calculate one heatmap using the common pre/training/post pipeline."""
        xy = self._heatmapCoords(trx, f, fi, la)
        self._debugHeatmapAlignment(
            trx=trx,
            t=t,
            f=f,
            fi=fi,
            la=la,
            xym=xym,
            xyM=xyM,
            xy=xy,
            fiRi=fiRi,
            period=period,
        )
        for a, m, M in zip(xy, xym, xyM):
            finite = a[np.isfinite(a)]
            if finite.size and not (m < np.min(finite) and np.max(finite) < M):
                self.heatmapOOB = True
            if period == "post" and fiRi is not None:
                a[0 : fiRi - fi] = np.nan
        xy = [a[trx.walking[fi:la]] for a in xy]
        assert np.array_equal(np.isnan(xy[0]), np.isnan(xy[1]))
        xy = [a[~np.isnan(a)] for a in xy]
        # Due to interpolation, there should be no NaNs due to lost flies.
        mp = np.histogram2d(xy[0], xy[1], bins=bins, range=rng)[0]
        return mp.T, la - fi, xym

    def _heatmapPostStartType(self):
        """Return the post-start policy used only by occupancy heatmaps."""
        mode = getattr(self.opts, "hm_post_start", "fixed")
        if mode == "fixed":
            return ST.fixed
        if mode == "control":
            return ST.control if self.circle else ST.fixed
        raise ValueError("Heatmap post start must be 'fixed' or 'control'")

    # calculate maps for heatmaps
    def calcHm(self):
        self.heatmap, self.heatmapPost = [[], []], [[], []]  # index: fly, training
        self.heatmapPre = [None, None]  # index: fly
        self.heatmapOOB = False
        periods = set(getattr(self.opts, "hm_periods", ("training", "post")))
        startPost = self._heatmapPostStartType()

        if "pre" in periods:
            t = self.trns[0]
            frame_range = self._heatmapPreTrainingFrameRange()
            for f in self.flies:
                xym, xyM = self._heatmapBounds(f)
                trx = self.trx[f]
                if trx.bad() or frame_range is None:
                    self.heatmapPre[f] = (None, None, xym)
                    continue
                bins = [int(el) for el in (xyM - xym) / HEATMAP_DIV]
                rng = np.vstack((xym, xyM)).T
                fi, la = frame_range
                self.heatmapPre[f] = self._calculateHeatmapForFrameRange(
                    trx=trx,
                    t=t,
                    f=f,
                    fi=fi,
                    la=la,
                    xym=xym,
                    xyM=xyM,
                    bins=bins,
                    rng=rng,
                    period="pre",
                )

        for i, t in enumerate(self.trns):
            for f in self.flies:
                xym, xyM = self._heatmapBounds(f)
                bins, rng = [int(el) for el in (xyM - xym) / HEATMAP_DIV], np.vstack(
                    (xym, xyM)
                ).T
                trx = self.trx[f]
                for j, hm in enumerate((self.heatmap, self.heatmapPost)):
                    period = "post" if j else "training"
                    if period not in periods:
                        hm[f].append((None, None, xym))
                        continue
                    if j == 0:
                        frame_range = self._heatmapTrainingFrameRange(t)
                        skip = frame_range is None
                        if not skip:
                            fi, la = frame_range
                    else:
                        # note: should there be limit how late fi can be?
                        fi = util.none2val(self._postSyncBucket(t, skip=0))
                        la = fi + self._min2f(self.opts.rpiPostBucketLenMin)
                        if la > t.postStop:
                            error(
                                "post training bucket length (%g min) exceeds post period"
                                % self.opts.rpiPostBucketLenMin
                            )
                        fiRi = util.none2val(
                            self._idxSync(startPost, t, fi, la, skip=0), la
                        )
                        skip = not la <= t.postStop  # correct also if la is NaN
                    if trx.bad() or skip:
                        hm[f].append((None, None, xym))
                        continue
                    hm[f].append(
                        self._calculateHeatmapForFrameRange(
                            trx=trx,
                            t=t,
                            f=f,
                            fi=fi,
                            la=la,
                            xym=xym,
                            xyM=xyM,
                            fiRi=fiRi if j else None,
                            period=period,
                            bins=bins,
                            rng=rng,
                        )
                    )

    # - - -

    # positional preference
    def posPref(self):
        blm, numB = self.opts.piBucketLenMin, self.opts.numBuckets
        print(
            "\npositional preference (for top), including "
            + util.formatFloat(blm, 1)
            + "-min post buckets:"
        )
        if self.opts.skip:
            print("  " + skipMsg(self.opts.skip))
        self.posPI, sf = [], self._min2f(self.opts.skip)
        self.botToTopCrossings = []

        for t in self.trns:
            print(t.name())
            self.botToTopCrossings.append([])
            for f in self.flies:
                fi, la, df = t.start, t.postStop, t.len() / numB
                pis, o = [], []
                n_top_crossings = 0
                while fi + df <= la:
                    fiI, skip = util.intR(fi), False
                    ivs = (
                        [(fiI, fiI + sf)] if self.opts.skip and self.opts.skipPI else []
                    ) + [(fiI + sf, util.intR(fi + df))]
                    for i, (f1, f2) in enumerate(ivs):
                        y = self.trx[f].y[f1:f2]
                        inT, inB = y < t.yTop, y > t.yBottom
                        vt, vb = (len(util.trueRegions(a)) for a in (inT, inB))
                        if len(o) < numB:
                            n_top_crossings += vt
                        elif len(o) == numB:
                            n_top_crossings = vt
                        nt, nb = (np.count_nonzero(a) for a in (inT, inB))
                        if i == len(ivs) - 1:
                            skip |= vt < self.opts.minVis or vb < self.opts.minVis
                        if len(ivs) > 1 and i == 0:
                            skip |= nt == 0 or nb == 0
                    pi = util.prefIdx(nt, nb)
                    pis.append(np.nan if skip else pi)
                    o.append("%s%.2f" % ("post: " if len(o) == numB else "", pi))
                    if len(o) >= numB:
                        self.botToTopCrossings[-1].append(n_top_crossings)
                    fi += df
                    if len(o) == numB:
                        df = self._min2f(blm)
                        assert np.isclose(fi, t.stop)
                self._append(self.posPI, pis, f, n=2)
                print("  %s: %s" % (flyDesc(f), ", ".join(o)))
                self.printBotToTopCrossings(blm)

    def printBotToTopCrossings(self, blm):
        print(
            "\n# crossings from bottom to top, including "
            + util.formatFloat(blm, 1)
            + "-min post buckets:"
        )
        for t in self.trns:
            print(t.name())
            for f in self.flies:
                ct_list = self.botToTopCrossings[t.n - 1]
                out = [
                    f"{'post: ' if i + 1 == len(ct_list) else ''}{item}"
                    for i, item in enumerate(ct_list)
                ]
                print(f"  {flyDesc(f)}: {', '.join(out)}")

    # positional preference for open loop protocols (both on-off and alternating
    #  side)
    def posPrefOL(self):
        print("\npositional preference for LED side:")
        self.posPI = []
        for t in self.trns:
            print(t.name())
            assert t.yTop == t.yBottom
            ivs = ((self.startPre + 1, t.start), (t.start, t.stop))
            # y coordinate of trajectory can be NaN for frame startPre
            on = self._getOn(t)
            if not self.alt:
                off = util.inRange(self.off, t.start, t.stop)
            img = self.extractChamber(util.readFrame(self.cap, on[0] + 2))
            if self.ct is not CT.regular:
                self.trx[0].annotateTxt(img, show="f")
            self.olimg = img
            assert on[0] + 1 < on[1] and on[0] <= t.start + 1 and on[-1] <= t.stop

            def posPrefByFly():
                with np.errstate(invalid="ignore"):  # suppress warnings due to NaNs
                    inT, pis = self.trx[f].y < t.yTop, []
                if self.alt:
                    for i in range(1, len(on), 2):
                        inT[on[i] : on[i + 1] if i + 1 < len(on) else t.stop] ^= True
                else:
                    mask = np.zeros_like(inT, dtype=int)
                    mask[on] = 1
                    mask[off] -= 1
                    mask = np.cumsum(mask)
                    assert mask.min() == 0 and mask.max() == 1
                for i, (f1, f2) in enumerate(ivs):
                    inT1, pre, onOff = inT[f1:f2], i == 0, i == 1 and not self.alt
                    useMask = pre or onOff
                    # for HtL, tracking may not have started at beginning of pre period
                    if useMask:
                        mask1 = ~np.isnan(self.trx[f].y[f1:f2]) if pre else mask[f1:f2]
                    maskFlagRange = 2 if onOff else 1
                    for j in range(maskFlagRange):
                        if self.trx[f].bad():
                            pis.append(np.nan)
                        else:
                            if not (
                                pre
                                or j == 1
                                or not np.any(np.isnan(self.trx[f].y[f1:f2]))
                            ):
                                return [np.nan] * len(ivs) * maskFlagRange
                            if j == 1:
                                mask1 ^= 1
                            nt = np.count_nonzero(inT1 & mask1 if useMask else inT1)
                            nb = (np.count_nonzero(mask1) if useMask else f2 - f1) - nt
                            pis.append(util.prefIdx(nt, nb))
                return pis

            for f in self.flies:
                pis = posPrefByFly()
                self._append(self.posPI, pis, f, n=2 if self.alt else 3)
                print(
                    "  %s: %.2f (pre), %.2f%s"
                    % (
                        flyDesc(f),
                        pis[0],
                        pis[1],
                        "" if self.alt else " (on), %.2f (off)" % pis[2],
                    )
                )

    def plotYOverTime(self):
        df, nr, fn = (
            self._min2f(self.opts.piBucketLenMin),
            4,
            util.basename(self.fn, False),
        )
        ledC = "#70e070" if self.opts.green else "#ff8080"
        for t in self.trns:
            assert t.ct is CT.regular
            plt.figure(figsize=(20, 4 * nr))
            yc = self.xf.t2fY(70)
            for f in self.flies:
                fi, la = t.start, t.stop
                dm = max(
                    abs(y - yc)
                    for y in util.minMax(self.trx[f].y[t.start : t.postStop])
                )
                ymm = (yc - dm, yc + dm)
                for post in (False, True):
                    plt.subplot(nr, 1, 1 + 2 * f + post)
                    plt.yticks([])
                    plt.ylim(ymm[::-1])
                    if post:
                        fi, la = t.stop, min(t.stop + df, t.postStop)
                    x = self._f2min(np.arange(fi, la))
                    xmm = x[[0, -1]]
                    plt.xlim(xmm)
                    y = self.trx[f].y[fi:la]
                    for e in self._f2min(util.inRange(self.on, fi, la)):
                        plt.plot((e, e), ymm, color=ledC)
                    plt.plot(x, y, color=".2")
                    if hasattr(t, "yTop"):
                        for y in (t.yTop, t.yBottom):
                            plt.plot(xmm, (y, y), color=".5", ls="--")
                    plt.title(
                        "post"
                        if post
                        else "fly %d%s" % (f + 1, " [%s]" % t.name() if f == 0 else "")
                    )
            plt.savefig(TRX_IMG_FILE % (fn, t.n), bbox_inches="tight")
            plt.close()

    # - - -

    def distance(self):
        """
        Calculates and reports the distance traveled by each fly within each training session,
        segmented according to a predefined number of intervals (buckets).

        This method iterates through each training session and divides the session into equal-sized
        intervals based on the number of buckets specified in the options. It calculates the distance
        traveled by each fly within these intervals, summing up these distances to obtain the total
        distance traveled during the session. The method verifies the consistency of these calculations
        by comparing the sum of interval distances to the total distance computed directly from the
        start to the stop of the training session.
        """
        numB = self.opts.numBuckets
        print("\ndistance traveled:")
        for t in self.trns:
            print(t.name())
            df = t.len() / numB
            for f in self.flies:
                la, ds, trx = t.start, [], self.trx[f]
                for i in range(numB):
                    fi, la = la, t.start + util.intR((i + 1) * df)
                    ds.append(trx.distTrav(fi, la))
                td = sum(ds)
                assert np.isclose(trx.distTrav(t.start, t.stop), td)
                self._printBucketVals(ds, f, "%s (%.0f)" % (flyDesc(f), td), prec=0)

    # - - -

    # speed stats
    def speed(self):
        preLenMin, spMinNFrms, bt = 10, 100, SPEED_ON_BOTTOM
        print(
            "\nspeed stats (with values for "
            + util.formatFloat(preLenMin, 1)
            + "-min pre period first):"
        )
        df = self._min2f(preLenMin)
        self.speed, self.stopFrac = [], []
        self.speedLbl = "speed %s[%s/s]" % (
            "bottom " if bt else "",
            "mm" if bt else "px",
        )
        fi = self.startPre
        if getattr(self.opts, "skipFT", False):
            # A skipped training can end on startPre with a final stimulation.
            # Exclude its stop frame, just as for subsequent trainings below.
            fi = max(fi, self.fns["startPost"][0] + 1)
        for t in self.trns:
            print(t.name())
            # check whether pulse in pre period
            on = util.inRange(self.on, fi, t.start)
            pls = on[-1] if len(on) else t.start
            assert len(on) <= 1  # at most one pulse in pre period
            fi = t.stop + 1  # pulse can happen on t.stop frame
            for f in self.flies:
                trx = self.trx[f]
                noSp = not hasattr(trx, "sp")
                sps, stpFs = [], []
                for pre in (True, False):
                    if noSp:
                        continue
                    f1, f2 = (pls - df, pls) if pre else (t.start, t.stop)
                    sp1 = trx.sp[f1:f2]
                    if bt:
                        sp1 = sp1[trx.onBottomPre[f1:f2]] / trx.pxPerMmFloor
                        # print ">>>", t.n, f, pre, len(sp1)
                    sps.append(np.nan if len(sp1) < spMinNFrms else np.mean(sp1))
                    nw, df12 = np.count_nonzero(trx.walking[f1:f2]), f2 - f1
                    stpFs.append((df12 - nw) / df12)
                print(
                    "  %s: %s"
                    % (
                        flyDesc(f),
                        (
                            "avg. %s: " % self.speedLbl
                            + "%s, stop fraction: %s"
                            % (
                                self._vals(util.join(", ", sps, p=1), f),
                                self._vals(util.join(", ", stpFs, p=2), f),
                            )
                        ),
                    )
                )
                self._append(self.speed, sps, f)
                self._append(self.stopFrac, stpFs, f)

    # rewards per minute
    def rewardsPerMinute(self):
        """Whole-training RPM over the same post-initial-reward window as RPD."""
        self.rewardsPerMin = []
        for t in self.trns:
            # Exclude the T0 reward from both counting and elapsed time.
            fi, la = self._syncBucket(t, skip=1)[0], t.stop
            rpm = (
                np.nan
                if fi is None or not np.isfinite(fi) or not np.isfinite(la) or la <= fi
                else self._countOn(fi, la, calc=True, ctrl=False, f=0)
                / self._f2min(la - fi)
            )
            self._append(self.rewardsPerMin, rpm, f=0)

    # - - -

    def initLedDetector(self):
        """
        Initializes the LED detection algorithm by determining the threshold needed to distinguish between
        LED on and off states in the video frames. This method selects a specific algorithm based on the
        configuration and calculates a brightness threshold using a sample of video frames.

        Two algorithms are available for LED detection:
        - Version 1 focuses on the maximum brightness value in a specified channel.
        - Version 2 calculates the difference from the background, identifying the kth-highest value
          as the feature of interest.

        The method computes the average "LED off" brightness level and establishes a threshold above
        which the LED is considered to be on. This threshold is calculated as the mean "LED off" brightness
        plus a multiple of its standard deviation, where the multiplier is specified in the options.

        Parameters:
        - None

        This initialization process involves selecting a portion of the frame to analyze, adjusting for
        background brightness if necessary, and calculating the threshold based on the variability of
        brightness levels observed in a sample of frames. This approach ensures that subsequent analyses
        can accurately detect when the LED is activated, a critical factor in experiments where LED signals
        are used as rewards or cues.

        Note:
        - The choice of algorithm and the calculation of the threshold are designed to accommodate different
          experimental setups and lighting conditions, ensuring reliable LED detection across various scenarios.
        """
        v, ch = 2, 2  # version (1 or 2)
        assert v in (1, 2)
        (xm, ym), (xM, yM) = self.ct.floor(self.xf, f=self.ef)
        if v == 1:
            k, bg = 1, 0
            print("  algorithm: max (channel: %d)" % ch)
        else:
            k = 10
            print("  algorithm: background difference, kth-highest value (k=%d)" % k)
            bg = self.background(channel=ch, indent=2)[ym:yM, xm:xM]
        k1 = (xM - xm) * (yM - ym) - k

        # closure stores, e.g., which part of frame to use
        def feature(frame):
            return np.partition(frame[ym:yM, xm:xM, ch] - bg, k1, axis=None)[k1]

        self.feature = feature
        print('  reading frames to learn "LED off"...')
        vs = [self.feature(util.readFrame(self.cap, n + 20)) for n in range(100)]
        self.ledOff = np.mean(vs)
        self.ledTh = self.ledOff + self.opts.delayCheckMult * np.std(vs)

    # returns combined image if no key given; otherwise, memorizes the given
    #  frame sequence and increments c[key]
    def _delayImg(self, i1=None, i2=None, key=None, c=None):
        if not hasattr(self, "_dImgs"):
            self._dImgs, self._dHdrs = {}, {}
            self._dNc = None if i1 is None else i2 - i1
        if key is None:
            imgs, hdrs = [], []
            for key in sorted(self._dImgs):
                imgs.extend(self._dImgs[key])
                hdrs.extend(self._dHdrs[key])
            return util.combineImgs(imgs, hdrs=hdrs, nc=self._dNc)[0] if imgs else None

        if c is not None:
            c[key] += 1

        assert i1 is not None and i2 is not None
        if key not in self._dImgs:
            self._dImgs[key], self._dHdrs[key] = [], []
        imgs, hdrs = self._dImgs[key], self._dHdrs[key]
        n = len(imgs) / (i2 - i1)
        if n > 1:
            return
        trx = self.trx[0]
        imgs.extend(trx._annImgs(i1, i2, show="td"))
        for i in range(i1, i2):
            if i == i1:
                hdr = "frame %d" % i
            else:
                hdr = key if i == i1 + 1 and n == 0 else ""
            hdrs.append(hdr)

    def _delayCheckError(self, msg, i1, i2, data, expl=""):
        self._delayImg(i1, i2, msg)
        cv2.imwrite(DELAY_IMG_FILE, self._delayImg())
        error("\n%s %s%s" % (msg, data, "\n" + expl if expl else ""))

    def delayCheck(self):
        """
        Performs a delay check for "LED on" events, analyzing the timing between a fly's entry into the reward
        circle and the LED activation to ensure proper synchronization of reward delivery.

        This method iterates through "LED on" events, reading frames around each event to detect the fly's
        entry into the reward circle and the subsequent LED activation. It checks for anomalies such as long
        delays in LED activation, missing frames, or premature LED activation. The method prints a summary
        of the findings, including the average delay, minimum and maximum delays, and instances of long
        delays. If any issues are detected, such as missing "on" signals or unexpected delays, appropriate
        error handling or logging is performed.

        Parameters:
        - None

        The method initializes LED detection parameters and proceeds to analyze each "LED on" event, taking
        into account the specific training session and the location of the reward circle. It calculates the
        delay between the fly entering the circle and the LED turning on, logging any deviations from expected
        behavior. The results include a detailed report on the average delay, the distribution of delays,
        and specific cases of long delays or other anomalies.

        Notes:
        - This analysis is crucial for ensuring the integrity of the experiment's design, particularly the
          timing of reward delivery, which may affect the flies' learning and behavior.
        - The method generates a comprehensive report on the delay check, including statistics on measured
          delays and any anomalies detected during the analysis.
        """
        print('\n"LED on" delay check')
        trx = self.trx[0]  # fly 1
        ts = trx.ts
        if ts is None:
            print("  skipped (timestamps missing)")
            return
        self.initLedDetector()

        print('  reading frames around each "LED on" event...')
        kLd, kM = "long delay", "measured"
        c, dlts, preD, ledMax, npr = collections.Counter(), [], 2, 0, 0
        ldfs = [[] for t in self.trns]
        for i, fi in enumerate(self.on):
            npr += 1  # events processed
            util.printF("\r  %d: %d" % (i, fi))
            t = Training.get(self.trns, fi)
            if not t:
                c["not training (wake-up)"] += 1
                continue
            f1, f2 = fi - preD, fi + 3
            cx, cy, r = t.circles()[False]
            isIn = [util.distance(trx.xy(j), (cx, cy)) < r for j in range(f1, f2)]
            en = np.nonzero(np.diff(np.array(isIn, np.int)) == 1)[0]
            if en.size != 1:
                self._delayImg(f1, f2, "%d enter events" % en.size, c)
                continue
            ts1, en = ts[f1:f2], en[0] + 1
            if np.any(np.diff(ts1) > 1.5 / self.fps):
                self._delayImg(f1, f2, "missing frame", c)
                continue
            vs = [self.feature(util.readFrame(self.cap, j)) for j in range(f1 + en, f2)]
            ledMax = max(ledMax, max(vs))
            isOn = [v > self.ledTh for v in vs]
            if isOn[0]:
                self._delayImg(f1, f2, "not off at enter", c)
                continue
            if np.any(trx.nan[f1 : f1 + en + 1]):
                self._delayImg(f1, f2, "fly lost", c)
                continue
            on = np.nonzero(isOn)[0]
            if not on.size:
                expl = (
                    '  "on" hard to detect for HtL corner/side chambers, '
                    + "possibly adjust --dlyCk"
                    if self.ct is CT.htl
                    else ""
                )
                self._delayCheckError('missing "on"', f1, f2, (isIn, en, isOn), expl)
            else:
                dlt = ts1[on[0] + en] - ts1[en]
                c[kM] += 1
                if dlt < 0.5 / self.fps:
                    self._delayCheckError('"on" too soon', f1, f2, (isIn, en, isOn))
                if dlt > 1.5 / self.fps:
                    self._delayImg(f1, f2, kLd, c)
                    ldfs[t.n - 1].append(fi)
                dlts.append(dlt)

        tc = sum(c[k] for k in c if k not in (kLd, kM))
        assert tc + c[kM] == npr
        print(
            '\n  skipped "LED on" events:%s'
            % (" ({:.1%})".format(tc / npr) if tc else "")
        )
        if tc:
            for k in sorted(c):
                if k != kM:
                    print(
                        "    %d (%s): %s%s"
                        % (
                            c[k],
                            "{:.1%}".format(c[k] / npr),
                            k,
                            " (not skipped)" if k == kLd else "",
                        )
                    )
        else:
            print("    none")
        print(
            "  classifier: avg. off: %.1f, threshold: %.1f, max. on: %.1f"
            % (self.ledOff, self.ledTh, ledMax)
        )
        print('  "LED on" events measured: %d' % c[kM])
        if c[kM]:
            print(
                "    delay: mean: %.3fs, min: %.3fs, max: %.3fs  (1/fps: %.3fs)"
                % (np.mean(dlts), np.amin(dlts), np.amax(dlts), 1 / self.fps)
            )
            if c[kLd]:
                print("    long delays (> 1.5/fps): {:.1%}".format(c[kLd] / c[kM]))
                for i, t in enumerate(self.trns):
                    if ldfs[i]:
                        print(
                            "      t%d: %s"
                            % (t.n, util.join(", ", ldfs[i], lim=8, end=True))
                        )
        img = self._delayImg()
        if img is not None:
            cv2.imwrite(DELAY_IMG_FILE, img)
