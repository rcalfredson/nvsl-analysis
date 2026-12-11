# -*- coding: utf-8 -*-
#
# analyze learning experiments
#
# 18 Sep 2015 by Ulrich Stern
#
# notes:
# * naming:
#  calculated reward: entering of actual or virtual (fly 2) training circle
#  control reward: entering of control circle ("top vs. bottom")
#
# TODO
# * always for new analysis: make sure bad trajectory data skipped
#  - check this for recent additions
#  - if checkValues() is used, this is checked
# * rewrite to store data for postAnalyze() and writeStats() in dict?
# * rename reward -> response (where better)
# * write figures
# * compare tracking with Ctrax?
# * separate options for RDP and epsilon
# * fly 0, 1, and 2 used in comments
# * move CT to common.py?
#

# standard libraries
import argparse
import collections
import copy
import csv
from datetime import datetime
import itertools
import logging
import os
from pathlib import Path
import random
import re
import sys
import timeit
from typing import Optional
import warnings

# third-party libraries
import cv2
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st
import seaborn as sns
from statsmodels.stats.multitest import multipletests

# custom modules and functions
from src.utils.common import (
    dual_circle_ratio_to_rows,
    areaUnderCurve,
    CT,
    cVsA_l,
    flatten_auc_entries,
    flyDesc,
    is_nan,
    maybe_sentence_case,
    pch,
    pick_above_or_expand,
    pick_non_overlapping_y,
    propagate_nans,
    skipMsg,
    store_auc_entries,
    sync_bucket_endpoint_xlabel,
    ttest_1samp,
    ttest_ind,
    ttest_rel,
    writeImage,
)
from src.utils.constants import (
    CONTACT_BUFFER_OFFSETS,
    MIDLINE_BOUNDARY_DIST,
    HEATMAP_DIV,
    POST_SYNC,
    RDP_MIN_TURNS,
    SAVE_AUC_TYPES,
    SPEED_ON_BOTTOM,
    ST,
    WALL_CONTACT_DEFAULT_THRESH_STR,
)
from src.analysis.random_frame_windows import (
    sample_non_overlapping_frame_windows_from_domains,
)
from src.analysis.agarose_reward_geometry_audit import export_geometry_audit_csv
from src.analysis.training_rpd_summary import report_training_rewards_per_distance
from src.analysis.heatmap_pairing import (
    prepare_paired_heatmaps,
    skipped_eligibility_record,
)
from src.analysis.motion import CircularMotionDetector
from src.exporting.agarose_sli_bundle import export_agarose_sli_bundle
from src.exporting.cross_experiment_correlation import (
    export_closed_loop_sli_csv,
    export_open_loop_preference_csv,
)
from src.exporting.rpid_auc_audit import (
    DEFAULT_RPID_AUC_AUDIT_CSV,
    write_rpid_auc_audit_csv,
)
from src.exporting.between_reward_maxdist_sli_bundle import (
    build_between_reward_maxdist_sli_bundle,
    export_between_reward_maxdist_sli_bundle,
)
from src.exporting.commag_sli_bundle import (
    build_commag_sli_bundle,
    export_commag_sli_bundle,
)
from src.exporting.running_pi_sli_bundle import export_running_pi_sli_bundle
from src.exporting.cum_rewards_sli_bundle import (
    build_cum_rewards_sli_bundle,
    export_cum_rewards_sli_bundle,
)
from src.exporting.lgturn_startdist_sli_bundle import export_lgturn_startdist_sli_bundle
from src.exporting.reward_lgturn_pathlen_sli_bundle import (
    export_reward_lgturn_pathlen_sli_bundle,
)
from src.exporting.reward_lv_sli_bundle import export_reward_lv_sli_bundle
from src.exporting.speed_sli_bundle import export_speed_sli_bundle
from src.exporting.return_prob_outer_radius_sli_bundle import (
    export_return_prob_outer_radius_sli_bundle,
)
from src.exporting.return_prob_excursion_bin_sli_bundle import (
    export_return_prob_excursion_bin_sli_bundle,
)
from src.exporting.return_leg_tortuosity_excursion_bin_sli_bundle import (
    export_return_leg_tortuosity_excursion_bin_sli_bundle,
)
from src.exporting.return_leg_tortuosity_excursion_bin_examples import (
    export_return_leg_tortuosity_excursion_bin_examples,
)
from src.exporting.post_wall_departure_tortuosity_sli_bundle import (
    export_post_wall_departure_tortuosity_sli_bundle,
)
from src.exporting.post_wall_departure_tortuosity_examples import (
    export_post_wall_departure_tortuosity_examples,
)
from src.exporting.turnback_excursion_bin_sli_bundle import (
    export_turnback_excursion_bin_sli_bundle,
)
from src.exporting.turnback_outer_radius_sli_bundle import (
    export_turnback_outer_radius_sli_bundle,
)
from src.exporting.turn_prob_dist_sli_bundle import export_turn_prob_dist_sli_bundle
from src.exporting.turnback_sli_bundle import export_turnback_sli_bundle
from src.exporting.turnback_home_vector_alignment_sli_bundle import (
    export_turnback_home_vector_alignment_examples,
    export_turnback_home_vector_alignment_sli_bundle,
)
from src.exporting.turn_home_vector_alignment_sli_bundle import (
    export_turn_home_vector_alignment_sli_bundle,
    parse_radius_ranges_mm as parse_turn_home_vector_alignment_radius_ranges_mm,
    radius_range_slug as turn_home_vector_alignment_radius_range_slug,
)
from src.exporting.wallpct_sli_bundle import export_wallpct_sli_bundle
from src.exporting.wall_contacts_per_reward_interval import (
    save_wall_contacts_per_reward_interval_npz,
)
from src.exporting.wall_contacts_per_sync_bkt import save_wall_contacts_per_sync_bkt_npz
from src.exporting.weaving_sli_bundle import export_weaving_sli_bundle
from src.exporting.btw_rwd_shortest_tail_bundle import (
    export_btw_rwd_shortest_tail_bundle,
)
from src.exporting.btw_rwd_return_leg_dist_sli_bundle import (
    build_btw_rwd_return_leg_dist_sli_bundle,
    export_btw_rwd_return_leg_dist_sli_bundle,
)
from src.exporting.learner_metric_table import (
    export_learner_metric_table,
    parse_circle_pairs_mm,
)
from src.exporting.exit_events_from_csv import (
    export_exit_event_images_from_csv,
    ExitEventImageConfig,
)
from src.utils.agarose_debug import (
    save_agarose_dual_circle_debug_images,
    save_agarose_dual_circle_debug_table,
)
from src.plotting.between_reward_conditioned_maxdist_vs_disttrav import (
    BetweenRewardConditionedMaxDistVsDistTravConfig,
    BetweenRewardConditionedMaxDistVsDistTravPlotter,
    BetweenRewardConditionedMaxDistVsDistTravResult,
    plot_btw_rwd_conditioned_dmax_vs_disttrav_overlay,
)
from src.plotting.reward_count_hist import (
    RewardCountHistogramConfig,
    RewardCountHistogramPlotter,
)
from src.plotting.metric_sli_bundle_plotter import plot_metric_sli_bundle_data
from src.plotting.reward_count_totals import (
    RewardCountTotalsConfig,
    RewardCountTotalsPlotter,
)
from src.plotting.rewards_per_distance_totals import (
    RewardsPerDistanceTotalsConfig,
    RewardsPerDistanceTotalsPlotter,
)
from src.plotting.wall_contacts_per_reward_interval_totals import (
    WallContactsPerRewardIntervalTotalsConfig,
    WallContactsPerRewardIntervalTotalsPlotter,
)
from src.plotting.overlay_training_metric_scalar_bars import (
    load_export_npz as load_scalar_bar_export_npz,
    plot_overlays as plot_scalar_bar_overlays,
)
from src.plotting.cross_fly_correlations import plot_cross_fly_correlations, SLIContext
from src.plotting.event_chain_plotter import EventChainPlotter
from src.plotting.individual_strategy_plotter import plot_individual_strategy_overlays
from src.plotting.outside_circle_duration_plotter import OutsideCircleDurationPlotter
from src.plotting.palettes import (
    FLY_COLS,
    get_palette,
)
from src.utils.parsers import (
    decode_label_newlines,
    normalize_multiline_label,
    parse_distances,
    parse_training_selector,
    positive_finite_float,
)
from src.plotting.plot import plotAngularVelocity, plotTurnRadiusHist
from src.plotting.plot_customizer import (
    PlotCustomizer,
    TIME_PLOT_STATS_FONT_SCALE,
    apply_adaptive_legend_axes_edge_inset,
    compact_legend_spacing,
)
from src.plotting.time_series_auc import (
    auc_or_abc_test_values,
    compute_single_group_auc_test,
    format_auc_annotation,
    format_auc_stars,
    signed_auc_values,
)
from src.analysis.sli_tools import (
    compute_sli_per_fly,
    select_fractional_groups,
    SLISelectionSpec,
    compute_sli_set_groups,
    resolve_sync_bucket_selector,
)
from src.analysis.training import Training
from src.analysis.trajectory import Trajectory
from src.plotting.between_reward_com_mag_hist import (
    BetweenRewardCOMMagHistogramPlotter,
    BetweenRewardCOMMagHistogramConfig,
)
from src.plotting.between_reward_conditioned_com import (
    BetweenRewardConditionedCOMConfig,
    BetweenRewardConditionedCOMPlotter,
    BetweenRewardConditionedCOMResult,
    plot_btw_rwd_conditioned_com_overlay,
)
from src.plotting.between_reward_conditioned_disttrav import (
    BetweenRewardConditionedDistTravConfig,
    BetweenRewardConditionedDistTravPlotter,
    BetweenRewardConditionedDistTravResult,
    plot_btw_rwd_conditioned_disttrav_overlay,
)
from src.plotting.between_reward_distance_hist import (
    BetweenRewardDistanceHistogramPlotter,
    BetweenRewardDistanceHistogramConfig,
)
from src.plotting.between_reward_max_distance_hist import (
    DEFAULT_MAX_DISTANCE_BIN_EDGES_MM,
    BetweenRewardMaxDistanceHistogramConfig,
    BetweenRewardMaxDistanceHistogramPlotter,
)
from src.plotting.between_reward_normalized_distance_hist import (
    BetweenRewardNormalizedDistanceHistogramConfig,
    BetweenRewardNormalizedDistanceHistogramPlotter,
)
from src.plotting.between_reward_tortuosity_hist import (
    BetweenRewardTortuosityHistogramConfig,
    BetweenRewardTortuosityHistogramPlotter,
)
from src.plotting.between_reward_tortuosity_distance_box import (
    BetweenRewardTortuosityDistanceBoxConfig,
    BetweenRewardTortuosityDistanceBoxPlotter,
)
from src.plotting.between_reward_tortuosity_mean_swarm import (
    BetweenRewardTortuosityMeanSwarmConfig,
    BetweenRewardTortuosityMeanSwarmPlotter,
)
from src.plotting.between_reward_tortuosity_wall_scatter import (
    BetweenRewardTortuosityWallScatterConfig,
    BetweenRewardTortuosityWallScatterExporter,
)
from src.plotting.btw_rwd_return_leg_dist_totals import (
    ReturnLegDistTotalsConfig,
    ReturnLegDistTotalsPlotter,
)
from src.plotting.between_reward_hexbin_density import (
    BetweenRewardHexbinConfig,
    HexBinGridSpec,
    run_between_reward_hexbin_density,
)
from src.plotting.between_reward_polar_occupancy import (
    BetweenRewardPolarOccupancyPlotter,
    BetweenRewardPolarOccupancyConfig,
)
from src.plotting.annotation_layout import (
    dodge_annotation_reference_line,
    pad_sample_size_labels_over_markers,
    place_auc_annotation,
    move_two_group_legend_below_data_if_annotation_overlap,
    resolve_annotation_text_overlaps,
)
from src.plotting.axis_size import DEFAULT_PLOT_AXIS_SIZE_INCHES
from src.plotting.heatmap_style import (
    apply_heatmap_text_layout,
    heatmap_log_formatter,
)
from src.plotting.reward_raster_plotter import RewardRasterConfig, RewardRasterPlotter
from src.plotting.first_n_reward_diagnostics import (
    FirstNRewardDiagnosticsConfig,
    FirstNRewardDiagnosticsPlotter,
)
from src.plotting.first_n_reward_sli_comparison import (
    FirstNRewardSLIComparisonConfig,
    FirstNRewardSLIComparisonPlotter,
)
from src.plotting.sli_label_utils import pct_label, sli_extreme_plot_specs
from src.plotting.reward_reference_line import (
    add_reward_reference_line_arguments,
    draw_reward_reference_line,
)
from src.plotting.sli_axis_limits import (
    load_plot_sli_axis_limits,
    warn_if_sli_values_clipped,
)
from src.plotting.sync_bucket_axis_limits import (
    apply_sync_bucket_xticks,
    apply_sync_bucket_ytick_spacing,
    default_sync_bucket_ylim,
)
from src.plotting.turn_directionality_plotter import TurnDirectionalityPlotter
from src.plotting.turn_prob_dist_plotter import TurnProbabilityByDistancePlotter
from src.utils.debug_fly_groups import (
    init_fly_group_logging,
    log_fly_group,
    write_sorted_fly_list,
)
from src.utils.post_analyze import (
    report_turnback_sensitivity,
)
import src.utils.util as util
from src.utils.util import (
    ArgumentError,
    Tee,
    VideoError,
    AVI_X,
    COL_B,
    COL_BK,
    COL_W,
    WINDOWS,
)
from src.utils.util import error, warn
from src.utils.local_config import (
    add_tracking_arguments,
    load_local_analyze_config,
    parse_local_bool,
)
from src.analysis.video_analysis import (
    VideoAnalysis,
    per_va_processing_times,
    per_bnd_processing_times,
    per_lgt_processing_times,
)

CAM_NUM = re.compile(r"^c(\d+)__")
LOG_FILE = "__analyze.log"
STATS_FILE, VIDEO_COL = "learning_stats.csv", True
ANALYSIS_IMG_FILE = "imgs/analysis.png"
CIRCULAR_MOTION_IMG_FILE = "imgs/circular_motion__%s_min_buckets.png"
PIVOT_IMG_FILE = "imgs/pivots__%s_min_buckets.png"
CONTACT_EVENT_IMG_FILE = "imgs/%s_%s_contact__%%s_min_buckets.png"
CONTACT_EVENT_PER_RWD_IMG_FILE = "imgs/%s_%s_contact_per_rwd__%%s_min_buckets.png"
CONTACT_EVENT_PCT_TIME_IMG_FILE = "imgs/%s_%s_pct_time__%%s_min_buckets.png"
CONTACT_EVENT_DURATION_IMG_FILE = "imgs/%s_%s_contact_duration__%%s_min_buckets.png"
DIST_BTWN_REWARDS_FILE = "imgs/dist_btwn_%srewards__%%s_min_buckets.png"
MED_DIST_TO_REWARD_FILE = "imgs/med_dist_to_rwd_ctr%s__%%s_min_buckets.png"
COM_DIST_TO_REWARD_FILE = "imgs/com_dist_to_reward%s__%%s_min_buckets.png"
DIST_BTWN_REWARDS_HIST_FILE = "imgs/trajectory_len_dist%s.png"
MAX_DIST_REWARDS_FILE = "imgs/max_dist_from_center__%s_min_buckets.png"
CONTACTLESS_RWDS_IMG_FILE = "imgs/contactless_rewards_%s__%%s_min_buckets.png"
TURN_RADIUS_IMG_FILE = "imgs/turn_radius__%s_min_buckets.png"
REWARD_PI_IMG_FILE = "imgs/reward_pi__%s_min_buckets.png"
REWARD_PI_DIFF_IMG_FILE = "imgs/reward_pi_diff__%s_min_buckets.png"
REWARD_PI_POST_IMG_FILE = "imgs/reward_pi_post__%s_min_buckets.png"
REWARD_PI_POST_DIFF_IMG_FILE = "imgs/reward_pi_post_diff__%s_min_buckets.png"
DIST_BTWN_REWARDS_LABEL = "mean dist. between calc. rewards%s"
DIST_BTWN_REWARDS_IMG_FILE = "imgs/btw_rwd_dists.png"
BTW_RWD_MAXDIST_HIST_IMG_FILE = "imgs/btw_rwd_maxdist_hist.png"
BTW_RWD_NORM_DIST_HIST_IMG_FILE = "imgs/btw_rwd_norm_dists.png"
BTW_RWD_TORTUOSITY_HIST_IMG_FILE = "imgs/btw_rwd_tortuosity_hist.png"
BTW_RWD_TORTUOSITY_BOX_IMG_FILE = "imgs/btw_rwd_tortuosity_by_max_radius_box.png"
BTW_RWD_TORTUOSITY_MEAN_SWARM_IMG_FILE = "imgs/btw_rwd_tortuosity_mean_swarm.png"
REWARD_COUNT_HIST_IMG_FILE = "imgs/rwd_count_hist.png"
FIRST_N_REWARD_DIAGNOSTICS_CSV_FILE = "exports/first_n_reward_diagnostics.csv"
FIRST_N_REWARD_DIAGNOSTICS_PLOT_FILE = "imgs/first_n_reward_diagnostics.png"
FIRST_N_REWARD_SLI_COMPARISON_CSV_FILE = "exports/first_n_reward_sli_comparison.csv"
FIRST_N_REWARD_SLI_COMPARISON_PLOT_FILE = "imgs/first_n_reward_sli_comparison.png"
REWARD_COUNT_TOTAL_BARS_IMG_FILE = "imgs/rwd_totals.png"
RPD_TOTAL_BARS_IMG_FILE = "imgs/rpd_totals.png"
WALL_CONTACTS_PER_REWARD_INTERVAL_TOTAL_BARS_IMG_FILE = (
    "imgs/wall_contacts_per_reward_interval_totals.png"
)
BTW_RWD_COM_MAG_HIST_IMG_FILE = "imgs/btw_rwd_com_mag_hist.png"
BTW_RWD_DIST_BINNED_COM_IMG_FILE = "imgs/btw_rwd_dist_binned_com.png"
BTW_RWD_DIST_BINNED_DISTTRAV_IMG_FILE = "imgs/btw_rwd_dist_binned_disttrav.png"
BTW_RWD_RETURN_LEG_DIST_BARS_IMG_FILE = "imgs/btw_rwd_return_leg_dist_bars.png"
BTW_RWD_POLAR_IMG_FILE = "imgs/btw_rwd_polar.png"
BTW_RWD_MAXDIST_SLI_IMG_FILE = "imgs/between_reward_maxdist_sli%s.png"
BTW_RWD_RETURN_LEG_DIST_SLI_IMG_FILE = "imgs/between_reward_return_leg_dist_sli%s.png"
PSC_LABEL = "%% in circle\n(%s, %.1f-cm radius)"
TURN_IMG_FILE = "imgs/%s%s_turn%s%s__%%s_min_buckets.png"
PSC_CONC_IMG_FILE = "imgs/pref_slide_conc__%s_min_buckets.png"
PSC_SHIFT_IMG_FILE = "imgs/pref_slide_shift__%s_min_buckets.png"
TURN_LABEL = "turns per %s-contact event%s"
TURN_DURATION_LABEL = "mean turn duration (s)%s"
CONTACTLESS_RWDS_LABEL = "proportion contactless rewards, %s walls"
REWARDS_IMG_FILE = "imgs/rewards__%s_min_buckets.png"
RPD_IMG_FILE = "imgs/rewards_per_dist%s__%%s_min_buckets.png"
AGAROSE_AVOID_IMG_FILE = "imgs/agarose_avoid%s__%%s_min_buckets.png"
TURNBACK_TURN_IMG_FILE = "imgs/rwd_circle_turnback%s__%%s_min_buckets.png"
RRD_MEAN_DIST_IMG_FILE = "imgs/reward_return_dist__%s_min_buckets.png"
RUN_LENGTHS_IMG_FILE = "imgs/run_lengths.png"
TURN_ANGLES_IMG_FILE = "imgs/turn_angles.png"
HEATMAPS_IMG_FILE = "imgs/heatmaps%s.png"
OPEN_LOOP_IMG_FILE = "imgs/open_loop.png"

P = False  # whether to use paper style for plots
F2T = True  # whether to show only first two trainings for paper
LEG = False  # whether to show legend for paper

BORDER_WIDTH = 1


OP_LIN, OP_LOG = "I", "O"
OPTS_HM = (OP_LIN, OP_LOG)

customizer = PlotCustomizer(pch(11, "x-small"))

# - - -


class FlyDetector:
    pass  # required for unpickle()


# - - -


def _parse_float_csv(s: str | None) -> tuple[float, ...]:
    if not s:
        return ()
    parts = [p.strip() for p in s.split(",") if p.strip() != ""]
    return tuple(float(p) for p in parts)


def _parse_float_csv_or_none(s: str | None) -> tuple[float, ...] | None:
    vals = _parse_float_csv(s)
    return vals if vals else None


def _parse_float_csv_or_edge_groups_or_none(
    s: str | None,
) -> tuple[float, ...] | tuple[tuple[float, ...], ...] | None:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None

    # Segment separator
    if "|" in s:
        groups: list[tuple[float, ...]] = []
        for part in s.split("|"):
            part = part.strip()
            if not part:
                continue
            vals = _parse_float_csv(part)
            if vals:
                groups.append(vals)
        return tuple(groups) if groups else None

    # Original behavior
    return _parse_float_csv_or_none(s)


def _parse_hm_bounds_arg(
    s: str | None, flag_name: str
) -> tuple[float | None, float | None, float | None]:
    """Return heatmap bounds in pre, training, post order."""
    vals = _parse_float_csv(s)
    if not vals:
        return (None, None, None)
    if len(vals) == 1:
        return (vals[0], vals[0], vals[0])
    if len(vals) == 2:
        return (vals[0], vals[0], vals[1])
    if len(vals) == 3:
        return vals[0], vals[1], vals[2]
    raise ValueError(
        f"{flag_name} expects 'v', 'main,post', or 'pre,main,post', got: {s!r}"
    )


def _parse_heatmap_periods(s: str) -> tuple[str, ...]:
    allowed = ("pre", "training", "post")
    values = tuple(
        dict.fromkeys(p.strip().lower() for p in str(s).split(",") if p.strip())
    )
    if not values:
        raise argparse.ArgumentTypeError("--hm-periods must select at least one period")
    invalid = [p for p in values if p not in allowed]
    if invalid:
        raise argparse.ArgumentTypeError(
            "--hm-periods accepts only pre, training, and post; "
            f"got: {', '.join(invalid)}"
        )
    return tuple(p for p in allowed if p in values)


def _parse_axis_limits_arg(
    s: str | None, flag_name: str
) -> tuple[float | None, float | None]:
    vals = _parse_float_csv(s)
    if not vals:
        return (None, None)
    if len(vals) != 2:
        raise ValueError(f"{flag_name} expects 'min,max', got: {s!r}")
    lo, hi = vals
    if hi <= lo:
        raise ValueError(f"{flag_name} expects max > min, got: {s!r}")
    return (lo, hi)


def _parse_axis_size_arg(
    s: str | None, flag_name: str
) -> tuple[float | None, float | None]:
    vals = _parse_float_csv(s)
    if not vals:
        return (None, None)
    if len(vals) != 2 or vals[0] <= 0 or vals[1] <= 0:
        raise ValueError(f"{flag_name} expects positive 'width,height', got: {s!r}")
    return vals[0], vals[1]


def _parse_num_trainings_limit(num_trainings) -> int | None:
    """
    Legacy parser for plots that interpret --num-trainings as "show first N trainings".
    """
    if num_trainings is None:
        return None
    value = str(num_trainings).strip()
    if not value:
        return None
    if "," in value or "-" in value:
        raise ValueError(
            "--num-trainings only supports a single integer for this plot type; "
            "training selectors like '1,3' or '2-4' are currently supported for heatmaps."
        )
    limit = int(value)
    if limit < 1:
        raise ValueError("--num-trainings must be >= 1")
    return limit


def _local_between_reward_sli_plots_enabled() -> bool:
    cfg = load_local_analyze_config()
    raw_value = cfg.get("ENABLE_DEFAULT_BETWEEN_REWARD_SLI_PLOTS")
    if raw_value is None:
        return True
    return parse_local_bool(
        raw_value, key_name="ENABLE_DEFAULT_BETWEEN_REWARD_SLI_PLOTS"
    )


def _local_export_bundle_exit_early_enabled() -> bool:
    cfg = load_local_analyze_config()
    raw_value = cfg.get("EXPORT_BUNDLE_EXIT_EARLY")
    if raw_value is None:
        return False
    return parse_local_bool(raw_value, key_name="EXPORT_BUNDLE_EXIT_EARLY")


def _resolve_heatmap_training_indices(trns, selector) -> list[int]:
    """
    Heatmaps use --num-trainings as a 1-based training selector.
    Examples: "2", "1,3", "2-4".
    """
    if selector is None:
        return list(range(len(trns)))

    raw = str(selector).strip()
    if not raw:
        return list(range(len(trns)))

    selected_1based = parse_training_selector(raw)
    if not selected_1based:
        return list(range(len(trns)))

    invalid = [idx for idx in selected_1based if idx < 1 or idx > len(trns)]
    if invalid:
        raise ValueError(
            "--num-trainings selected training index/indices outside the available "
            f"range 1-{len(trns)}: {invalid}"
        )

    return [idx - 1 for idx in selected_1based]


def _parse_optional_choice(
    s: str | None,
    *,
    allowed: tuple[str, ...],
    flag_name: str,
) -> str | None:
    if s is None:
        return None
    value = str(s).strip()
    if not value:
        return None
    if value.lower() in ("none", "null"):
        return None
    if value not in allowed:
        allowed_txt = ", ".join(allowed)
        raise argparse.ArgumentTypeError(
            f"{flag_name} must be one of: {allowed_txt}, none, null"
        )
    return value


def _effective_skip_first_sync_buckets_opts_only(opts, *local_attr_names: str) -> int:
    gskip = int(getattr(opts, "skip_first_sync_buckets", 0) or 0)
    if gskip < 0:
        gskip = 0

    lskip = 0
    for name in local_attr_names:
        v = int(getattr(opts, name, 0) or 0)
        if v > lskip:
            lskip = v
    if lskip < 0:
        lskip = 0

    # Policy: global acts as a floor; locals can request skipping even more.
    return max(gskip, lskip)


def _effective_keep_first_sync_buckets_opts_only(opts, *local_attr_names: str) -> int:
    gkeep = int(getattr(opts, "keep_first_sync_buckets", 0) or 0)
    if gkeep < 0:
        gkeep = 0

    lkeep = 0
    for name in local_attr_names:
        v = int(getattr(opts, name, 0) or 0)
        if v < 0:
            v = 0
        if v == 0:
            continue
        lkeep = v if lkeep == 0 else min(lkeep, v)

    if gkeep == 0:
        return lkeep
    if lkeep == 0:
        return gkeep
    return min(gkeep, lkeep)


def _resolve_sli_select_bucket_idx(
    opts,
    *,
    nb: int,
    skip_first_sync_buckets: int,
    keep_first_sync_buckets: int,
    average_over_buckets: bool,
) -> int | None:
    bucket_selector = getattr(opts, "sli_select_bucket", None)
    if bucket_selector is None:
        return None
    if average_over_buckets:
        print(
            "[SLI] NOTE: --sli-select-bucket is ignored when "
            "--sli-use-training-mean is enabled."
        )
        return None
    return resolve_sync_bucket_selector(
        bucket_selector,
        nb=nb,
        skip_first_sync_buckets=skip_first_sync_buckets,
        keep_first_sync_buckets=keep_first_sync_buckets,
    )


def _tp_supports_sli_defined_subsets(tp: str) -> bool:
    return tp in (
        "rpid",
        "rpipd",
        "rpd",
        "rpd_exp_min_yok",
        "commag",
        "commag_exp_min_yok",
    )


# - - -

p = argparse.ArgumentParser(description="Analyze learning experiments.")
add_tracking_arguments(p)

p.add_argument(
    "-v",
    dest="video",
    default=None,
    metavar="N",
    help="video filename, directory name, or comma-separated list of names "
    + "(names can contain wildcards *, ?, and []); use | to separate "
    + "video groups (for rewards plots, etc.); use : to give fly number "
    + "range (overriding -f for the video)",
)
p.add_argument(
    "-f",
    dest="fly",
    default=None,
    metavar="N",
    help='fly numbers in case of HtL or large chamber (e.g., "0-19" or '
    + '"6-8,11-13"); use | for by-group fly numbers',
)
p.add_argument(
    "--gl",
    dest="groupLabels",
    default=None,
    metavar="N",
    type=decode_label_newlines,
    help=(
        "labels for video groups (bar-separated); in POSIX single-quoted labels, "
        "use \\n for an explicit line break and \\\\n to display a literal \\n"
    ),
)
p.add_argument(
    "--aem",
    dest="allowMismatch",
    action="store_true",
    help="allow experiment descriptor mismatch, which leads to error otherwise",
)
p.add_argument(
    "--ayc",
    dest="allowYC",
    action="store_true",
    help="allow yoked controls among fly numbers, which leads to error otherwise",
)

g = p.add_argument_group("specialized analysis")
g.add_argument(
    "--reward-pi-sync",
    choices=("reward", "midline", "control", "fixed"),
    default=None,
    help=(
        "Training calculated-reward counting start for PI, per-bucket reward rate, "
        "and rewards per distance. 'reward' (default) skips only the first actual "
        "reward, already excluded by the sync-bucket origin; 'midline' restores "
        "the previous rule (wait for a control-side crossing, or a control-circle "
        "entry without symmetric controls); 'control' waits for a control-circle "
        "entry; 'fixed' uses the sync-bucket origin. The same start applies to "
        "experimental and yoked flies. Post-training PI is unaffected."
    ),
)
g.add_argument(
    "--protocol-audit-report", action="store_true",
    help="emit structured training/control protocol records for auditing",
)
g.add_argument(
    "--rpd", action="store_true", help="analyze rewards by distance traveled"
)
g.add_argument(
    "--rpd-exp-only-plot",
    action="store_true",
    help=(
        "When plotting rewards per distance traveled, also write a companion "
        "plot showing only the experimental fly trace(s)."
    ),
)
g.add_argument(
    "--rpd-pooled-validity",
    choices=("window", "all-buckets"),
    default="window",
    help=(
        "Validity policy for pooled rewards-per-distance values used by correlation "
        "and RPD-total plots. 'window' (default) ignores per-bucket PI masks and "
        "applies --rpd-pooled-min-rewards once to the pooled window. "
        "'all-buckets' restores the former requirement that every selected bucket "
        "pass the paired per-bucket exclusion mask."
    ),
)
g.add_argument(
    "--rpd-pooled-min-rewards",
    type=int,
    default=0,
    metavar="N",
    help=(
        "Minimum calculated target rewards required across a pooled RPD window "
        "when --rpd-pooled-validity=window (default: 0, no reward-count filter). "
        "Zero rewards over valid positive distance produces zero RPD. "
        "Use 5 to reproduce the former pooled reward minimum."
    ),
)
g.add_argument(
    "--move",
    dest="move",
    action="store_true",
    help='analyze "move" experiments (not auto-recognized)',
)
g.add_argument(
    "--ol",
    dest="ol",
    action="store_true",
    help='analyze "open loop" experiments; not needed for on-off and '
    + "alternating side protocols",
)
g.add_argument(
    "--best-worst-sli",
    action="store_true",
    help=(
        "Plot the SLI (Spatial Learning Index) across the full experiment "
        "for SLI-selected learner subsets. By default, this uses the top and "
        "bottom 10%% of learners, selected based on their SLI score in the final "
        "sync bucket of training session 2, or the session specified by "
        "--best-worst-trn. Use --top-sli-fraction and/or --bottom-sli-fraction "
        "to customize the selected fractions. "
        "Use --sli-select-bucket to explicitly choose 'last' or another bucket."
    ),
)
g.add_argument(
    "--best-worst-extreme",
    type=str,
    choices=("top", "bottom", "both"),
    default="both",
    help=(
        "When using --best-worst-sli (and not --sli-set-op), choose which learner "
        "subset(s) to plot: 'top', 'bottom', or 'both' (default)."
    ),
)
g.add_argument(
    "--sli-use-training-mean",
    action="store_true",
    help=(
        "When selecting best/worst learners or building SLI set-op groups, "
        "compute SLI as the mean across all sync buckets in the specified "
        "training session instead of using a single sync bucket. "
        "By default, the SLI is taken from a single bucket "
        "(final sync bucket unless otherwise specified)."
    ),
)
g.add_argument(
    "--sli-min-valid-sync-buckets",
    type=int,
    default=3,
    metavar="N",
    help=(
        "Minimum number of finite, paired bucket-level SLIs required when "
        "calculating a mean SLI over multiple sync buckets (default: 3). "
        "Specialized workflows are migrated to this shared policy in stages."
    ),
)
g.add_argument(
    "--best-worst-trn",
    type=int,
    default=2,
    help=(
        "Specify which training session index to use when determining the top "
        "and bottom 10%% of learners for --best-worst-sli. The SLI is taken "
        "from the selected sync bucket of the specified training session "
        "(see --sli-select-bucket). Default is 2."
    ),
)
g.add_argument(
    "--best-worst-fraction",
    type=float,
    default=argparse.SUPPRESS,
    help="Fraction of flies to use for SLI cutoff when plotting best/worst learners."
    " Default: 0.1.",
)
g.add_argument(
    "--top-sli-fraction",
    type=float,
    default=argparse.SUPPRESS,
    help=(
        "Fraction of flies to include in the top-SLI group. "
        "Overrides --best-worst-fraction for the top group only."
    ),
)
g.add_argument(
    "--bottom-sli-fraction",
    type=float,
    default=argparse.SUPPRESS,
    help=(
        "Fraction of flies to include in the bottom-SLI group. "
        "Overrides --best-worst-fraction for the bottom group only."
    ),
)
g.add_argument(
    "--plot-rewards-xlabel",
    default=None,
    help="Optional x-axis label override for plots generated by plotRewards().",
)
g.add_argument(
    "--plot-rewards-ylabel",
    default=None,
    help="Optional y-axis label override for plots generated by plotRewards().",
)
add_reward_reference_line_arguments(g)
g.add_argument(
    "--sli-ylim-mode",
    choices=("dynamic", "fixed"),
    default=None,
    help=(
        "Y-axis policy for time-dependent SLI plots. Overrides SLI_YLIM_MODE "
        "from .analyze.local.env. Supplying either SLI limit flag implies fixed."
    ),
)
g.add_argument(
    "--sli-ylim-min",
    type=float,
    default=None,
    metavar="MIN",
    help=(
        "Fixed lower y-axis limit for time-dependent SLI plots. Overrides "
        "SLI_YLIM_MIN from .analyze.local.env."
    ),
)
g.add_argument(
    "--sli-ylim-max",
    type=float,
    default=None,
    metavar="MAX",
    help=(
        "Fixed upper y-axis limit for time-dependent SLI plots. Overrides "
        "SLI_YLIM_MAX from .analyze.local.env."
    ),
)
g.add_argument(
    "--sli-extremes-ylim-mode",
    choices=("dynamic", "fixed"),
    default=None,
    help=(
        "Y-axis policy for top/bottom SLI-selected time plots. Falls back to "
        "the general SLI policy when no selected-group override is configured."
    ),
)
g.add_argument(
    "--sli-extremes-ylim-min",
    type=float,
    default=None,
    metavar="MIN",
    help="Fixed lower y-axis limit for top/bottom SLI-selected time plots.",
)
g.add_argument(
    "--sli-extremes-ylim-max",
    type=float,
    default=None,
    metavar="MAX",
    help="Fixed upper y-axis limit for top/bottom SLI-selected time plots.",
)
g.add_argument(
    "--sli-pos",
    type=str,
    default=None,
    help=(
        "Positive SLI selection as 'TRN,BKT' (1-based indices). "
        "TRN is the training index, BKT is the sync bucket index. "
        "Example: '1,1' = T1, first bucket."
    ),
)

g.add_argument(
    "--sli-neg",
    type=str,
    default=None,
    help=(
        "Negative SLI selection as 'TRN,BKT' (1-based). "
        "If given, can be used for set operations with --sli-set-op."
    ),
)

g.add_argument(
    "--sli-set-op",
    type=str,
    choices=("pos", "neg", "pos_minus_neg", "neg_minus_pos", "intersect", "union"),
    default=None,
    help=(
        "Restrict SLI plots (rpid/rpipd) to a composite learner group "
        "built from positive/negative SLI selections. "
        "Uses --best-worst-fraction as the cutoff."
    ),
)
g.add_argument(
    "--corr-xlim",
    type=str,
    default=None,
    metavar="MIN,MAX",
    help=(
        "Set shared x-axis limits for correlation scatter plots as 'MIN,MAX'. "
        "Example: --corr-xlim 0,2.2"
    ),
)
g.add_argument(
    "--standard-plot-axis-size",
    type=str,
    default=None,
    metavar="WIDTH,HEIGHT",
    help=(
        "Physical data-axis size in inches for first-N reward diagnostics and "
        "cross-fly correlation plots (default: 4.5,3.375). The canvas may grow "
        "to accommodate labels, legends, and colorbars."
    ),
)
g.add_argument(
    "--corr-ylim",
    type=str,
    default=None,
    metavar="MIN,MAX",
    help=(
        "Set shared y-axis limits for correlation scatter plots as 'MIN,MAX'. "
        "Example: --corr-ylim 0,60"
    ),
)
g.add_argument(
    "--corr-export-npz-dir",
    type=str,
    default=None,
    help=(
        "Optional directory for exporting finite x/y data from each cross-fly "
        "correlation scatter plot as .npz files."
    ),
)
g.add_argument(
    "--corr-export-group-label",
    type=str,
    default=None,
    help=(
        "Optional group label stored in --corr-export-npz-dir scatter exports. "
        "If omitted, the first label from --gl is used when available."
    ),
)
g.add_argument(
    "--cross-experiment-sli-export",
    type=str,
    default=None,
    metavar="CSV",
    help=(
        "Write one keyed row per closed-loop exp+yoked pair containing final "
        "SLI at T2 sync bucket 5 and mean SLI over T2 sync buckets 2-5 for "
        "later matching to open-loop experiments. The mean uses paired buckets "
        "and --sli-min-valid-sync-buckets."
    ),
)
g.add_argument(
    "--cross-experiment-open-loop-export",
    type=str,
    default=None,
    metavar="CSV",
    help=(
        "Write one keyed row per physical fly containing the existing open-loop "
        "pre/on/off positional PI values for cross-experiment correlations."
    ),
)
g.add_argument(
    "--corr-window-metric-aggregation",
    choices=("pooled", "bucketwise"),
    default="pooled",
    help=(
        "Aggregate windowed non-SLI correlation metrics across the selected sync "
        "buckets by pooling their underlying observations (default). Use "
        "'bucketwise' to restore the legacy reductions: mean bucket RPD, mean "
        "bucket speed, and median of bucket medians for distance to reward. "
        "This option does not change SLI aggregation or axis labels."
    ),
)
g.add_argument(
    "--corr-sli-min-valid-sync-buckets",
    type=int,
    default=None,
    metavar="N",
    help=(
        "Minimum number of finite bucket-level SLIs required when a cross-fly "
        "correlation uses mean SLI over a sync-bucket window. If omitted, "
        "inherits --sli-min-valid-sync-buckets (default: 3)."
    ),
)
g.add_argument(
    "--corr-sli-vs-rpt-xlabel",
    type=str,
    default=None,
    help="Optional x-axis label override for the 'reward rate vs SLI' correlation plot family.",
)
g.add_argument(
    "--corr-sli-vs-rpt-ylabel",
    type=str,
    default=None,
    help="Optional y-axis label override for the 'reward rate vs SLI' correlation plot family.",
)
g.add_argument(
    "--corr-pre-reward-pi-vs-sli-xlabel",
    type=str,
    default=None,
    help="Optional x-axis label override for the 'Pre-period SLI and SLI' correlation plot family.",
)
g.add_argument(
    "--corr-pre-reward-pi-vs-sli-ylabel",
    type=str,
    default=None,
    help="Optional y-axis label override for the 'Pre-period SLI and SLI' correlation plot family.",
)
g.add_argument(
    "--corr-pre-floor-exploration-vs-sli-xlabel",
    type=str,
    default=None,
    help="Optional x-axis label override for the 'Pre-period exploration and SLI' correlation plot family.",
)
g.add_argument(
    "--corr-pre-floor-exploration-vs-sli-ylabel",
    type=str,
    default=None,
    help="Optional y-axis label override for the 'Pre-period exploration and SLI' correlation plot family.",
)
g.add_argument(
    "--corr-fast-vs-strong-xlabel",
    type=str,
    default=None,
    help="Optional x-axis label override for the fast-vs-strong learner scatter plot.",
)
g.add_argument(
    "--corr-fast-vs-strong-ylabel",
    type=str,
    default=None,
    help="Optional y-axis label override for the fast-vs-strong learner scatter plot.",
)
g.add_argument(
    "--corr-reward-rate-trn",
    type=int,
    default=None,
    help=(
        "Training session to use for the reward-rate axis in the "
        "'reward rate vs SLI' correlation plot. If omitted, "
        "inherits the SLI training/window."
    ),
)
g.add_argument(
    "--corr-reward-rate-skip-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Exclude the first K sync buckets when computing reward rate for the "
        "'reward rate vs SLI' correlation plot. If omitted, inherits "
        "the SLI window."
    ),
)
g.add_argument(
    "--corr-reward-rate-keep-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Cap reward-rate computation to the first K sync buckets (after skip) "
        "for the 'reward rate vs SLI' correlation plot. If omitted, "
        "inherits the SLI window."
    ),
)
g.add_argument(
    "--corr-reward-rate-use-training-mean",
    dest="corr_reward_rate_use_training_mean",
    action="store_const",
    const=True,
    default=None,
    help=(
        "Use the mean reward rate across the selected reward-rate window in the "
        "'reward rate vs SLI' correlation plot. If omitted, inherits the "
        "SLI reduction mode."
    ),
)
g.add_argument(
    "--corr-reward-rate-use-training-last",
    dest="corr_reward_rate_use_training_mean",
    action="store_const",
    const=False,
    default=None,
    help=(
        "Use the last valid reward-rate sync bucket within the selected reward-rate "
        "window in the 'reward rate vs SLI' correlation plot. If omitted, "
        "inherits the SLI reduction mode."
    ),
)
g.add_argument(
    "--corr-reward-rate-first-n-rewards",
    type=int,
    default=0,
    help=(
        "For the 'reward rate vs SLI' correlation plot, compute reward rate "
        "from the first N calculated rewards of the experimental fly within the "
        "selected reward-rate window, including the initial reward as a timing "
        "anchor when starting at SB1. By default use (N - 1) / first-to-Nth span. "
        "Use 0 to keep the existing sync-bucket-based reward-rate calculation."
    ),
)
g.add_argument(
    "--corr-reward-rate-max-time-to-nth-s",
    type=float,
    default=None,
    help=(
        "When --corr-reward-rate-first-n-rewards is used, keep only flies whose "
        "Nth calculated reward is reached within this many seconds from the start "
        "of the selected reward-rate window. Flies exceeding the cutoff are "
        "excluded from the reward-rate scatter."
    ),
)
g.add_argument(
    "--corr-reward-rate-first-n-time-basis",
    type=str,
    choices=("window_start", "first_to_nth"),
    default="first_to_nth",
    help=(
        "When --corr-reward-rate-first-n-rewards is used, compute reward rate either "
        "from selected-window start to the Nth calculated reward ('window_start') or "
        "from the first to the Nth calculated reward ('first_to_nth', default)."
    ),
)
g.add_argument(
    "--rdp",
    dest="rdp",
    type=float,
    metavar="F",
    nargs="?",
    const=3.0,
    default=0,
    help="analyze trajectories simplified using RDP with the given epsilon "
    + "(default: %(const)s)",
)
g.add_argument(
    "--skpFT",
    dest="skipFT",
    action="store_true",
    help="skip first training (for experiments with, e.g., prestimulation)",
)
g.add_argument(
    "--pct-time-circle-rad",
    dest="pctTimeCircleRad",
    type=float,
    help="measure the percentage of time the fly spends within a circle"
    " of the specified radius (in mm), concentric with the reward circle;"
    " interpolated positions are included.",
)
g.add_argument(
    "--pref-circle-slide",
    dest="prefCircleSlideRad",
    type=float,
    nargs="?",
    const=1.0,
    default=None,
    help=(
        "Measure %% time the fly spends in two circles: "
        "one concentric with the reward circle and one shifted 2 cm downward. "
        "Radius is given in cm (default 1 cm). Interpolated positions are "
        "included in the percentages."
    ),
)
g.add_argument(
    "--wall",
    nargs="?",
    help="detect when the fly makes contact with the wall. An optional value"
    " of two numbers enclosed in quotes and separated by a vertical divider,"
    " e.g., 'x1|x2', is used to set the distance from the wall at which"
    " contact events begin and end (defaults:"
    f" {CONTACT_BUFFER_OFFSETS['wall']['min']}mm and"
    f" {CONTACT_BUFFER_OFFSETS['wall']['max']}mm).",
    default=None,
    const=WALL_CONTACT_DEFAULT_THRESH_STR,
)

# ---- wall-contact caching ----
g.add_argument(
    "--wall-cache",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Cache wall-contact detection results on disk (next to the video) and "
        "reuse them on subsequent runs when code + parameters match. "
        "Use --no-wall-cache to disable."
    ),
)
g.add_argument(
    "--wall-cache-dir",
    type=str,
    default=None,
    help=(
        "Optional override for where wall-contact cache files are stored. "
        "If not set, defaults to <video_dir>/.nvsl_cache."
    ),
)
g.add_argument(
    "--wall-cache-refresh",
    action="store_true",
    help="Force recomputation of wall-contact results and overwrite any existing cache entry.",
)
g.add_argument(
    "--wall-cache-readonly",
    action="store_true",
    help="Use cache if available, but never write or update cache files.",
)
g.add_argument(
    "--wall_orientation",
    choices=("lr", "tb", "all", "agarose_adj"),
    default="all",
    help="choose a specific set of walls from which to calculate wall-"
    + "contact events - 'lr' for left-right, 'tb' for top-bottom, "
    + "'all' for all walls, and 'agarose_adj' for all walls with "
    " top and bottom shifted to align with the agarose border.",
)
g.add_argument(
    "--wall_eg", action="store_true", help="save example images of wall-contact events"
)
# ---- export for wall-contact-per-sync-bucket ----
g.add_argument(
    "--export-wall-contacts-per-sync-bkt-npz",
    type=str,
    default=None,
    help=(
        "Write NPZ export containing per-fly wall-contact event counts per sync bucket "
        "for a selected training (and mean per bucket)."
    ),
)
g.add_argument(
    "--export-wall-contacts-per-reward-interval-npz",
    type=str,
    default=None,
    help=(
        "Write NPZ export containing per-fly wall-contact event counts per inter-"
        "reward interval for a selected training."
    ),
)
g.add_argument(
    "--wall-contacts-trn",
    type=int,
    default=2,
    help=(
        "Which training index (1-based: 1=T1, 2=T2, ...) to export wall contact "
        "counts for. Default: 2."
    ),
)
# ---- import/plot for wall-contacts PMF per sync bucket ----
g.add_argument(
    "--wall-contacts-pmf-import-npz",
    action="append",
    default=None,
    help=(
        "Plot from cached NPZ exports (LABEL:PATH). "
        "Each NPZ must contain counts_per_bucket or counts_per_interval + role_idx."
    ),
)
g.add_argument(
    "--wall-contacts-pmf-import-out",
    type=str,
    default=None,
    help="Output image path (extension optional).",
)
g.add_argument(
    "--wall-contacts-pmf-role",
    type=str,
    default="exp",
    choices=("exp", "yok", "both"),
    help="Which role(s) to include from each cached NPZ (default: exp).",
)
g.add_argument(
    "--wall-contacts-pmf-bin-edges",
    type=_parse_float_csv_or_edge_groups_or_none,
    default=None,
    help=(
        "Optional custom bin edges for k (wall-contact counts). "
        "Example: '0,10,20,30,40,50,60' -> bins [0-9],[10-19],... "
        "If provided, overrides --wall-contacts-pmf-bin-width. "
        "If --wall-contacts-pmf-overflow is set, the last bin is 'last_edge+'."
    ),
)
g.add_argument(
    "--wall-contacts-pmf-kmax-pctl",
    type=float,
    default=99.0,
    help="Percentile (pooled across groups) to set k_max (default: 99).",
)
g.add_argument(
    "--wall-contacts-pmf-kmax-cap",
    type=int,
    default=30,
    help="Cap k_max to avoid extreme tails (default: 30)",
)
g.add_argument(
    "--wall-contacts-pmf-overflow",
    action="store_true",
    help="If set, last bin is 'k_max+' (counts >= k_max). Recommended.",
)
g.add_argument(
    "--wall-contacts-pmf-bin-width",
    type=int,
    default=1,
    help="Rebin k into ranges of this width (e.g. 5 => 0-4, 5-9, ...). Default: 1.",
)
g.add_argument(
    "--wall-contacts-pmf-stats",
    action="store_true",
    help="Calculate and display one-way ANOVA across groups for "
    "wall-contact PMF per sync bucket plots, with post-hoc pairwise tests.",
)
g.add_argument(
    "--wall-contacts-pmf-stats-alpha",
    type=float,
    default=0.05,
    help="Alpha to use for statistical tests in wall-contact PMF per sync bucket plots.",
)
g.add_argument(
    "--excl-wall-for-spd",
    action="store_true",
    help="Exclude frames where wall walking is detected when calculating speed statistics.",
)
g.add_argument(
    "--agarose",
    nargs="?",
    help="Detect when the fly makes contact with agarose."
    " An optional value of two numbers enclosed in quotes and separated by a"
    " vertical divider, e.g., 'x1|x2', is used to set the distance from the"
    " agarose boundary at which contact events begin and end (defaults:"
    f" {CONTACT_BUFFER_OFFSETS['agarose']['min']}mm and {CONTACT_BUFFER_OFFSETS['agarose']['max']}mm).",
    default=None,
    const=f"{CONTACT_BUFFER_OFFSETS['agarose']['min']}|{CONTACT_BUFFER_OFFSETS['agarose']['max']}",
)
g.add_argument(
    "--agarose-time-lost-frame-policy",
    choices=("corrected", "legacy", "interpolated-inclusive"),
    default="interpolated-inclusive",
    help=(
        "How lost/interpolated frames contribute to percent-time-on-agarose "
        "summaries. 'interpolated-inclusive' includes usable interpolated "
        "classifications in both the numerator and denominator, while excluding "
        "frames that remain unclassifiable (default). "
        "'corrected' excludes them from both numerator and denominator. "
        "'legacy' reproduces the pre-4712b27 behavior by allowing "
        "interpolated contact classifications into the numerator while still "
        "excluding those frames from the denominator. The other policies are "
        "intended for sensitivity analyses."
    ),
)
g.add_argument(
    "--boundary-contact",
    dest="boundary",
    nargs="?",
    help="[HTL chamber only] detect when the fly makes contact with a boundary"
    " at a specified distance from the top/bottom walls. Defaults to using the"
    " two midlines (4mm from the center in either direction). Optional argument"
    " can consist either of just the distance, or, additionally, the distances"
    " from the boundary at which contact events begin and end (defaults: "
    f"{CONTACT_BUFFER_OFFSETS['boundary']['min']}mm and {CONTACT_BUFFER_OFFSETS['boundary']['max']}mm",
    default=None,
    const=f"{MIDLINE_BOUNDARY_DIST}|"
    f"{CONTACT_BUFFER_OFFSETS['boundary']['min']}|{CONTACT_BUFFER_OFFSETS['boundary']['max']}",
)
g.add_argument(
    "--wall-debug",
    action="store_true",
    help="[HTL chamber only] run assertions to confirm that fly is completely within floor bounds at"
    " the end of every wall-contact event.",
)
g.add_argument(
    "--btw-rwd-plots",
    action="store_true",
    help=(
        "Generate between-reward trajectory plots for each fly, randomly "
        "sampling one or more between-reward segments within a specified "
        "training sync bucket and arranging them as subplots."
    ),
)
g.add_argument(
    "--btw-rwd-mode",
    type=str,
    choices=(
        "bucket_random",
        "first_n_training",
        "last_n_training",
        "first_last_n_training",
    ),
    default="bucket_random",
    help=(
        "Selection mode for --btw-rwd-plots. 'bucket_random' preserves the current "
        "behavior of sampling intervals from one sync bucket. 'first_n_training' "
        "plots the first N between-reward segments within the selected training for "
        "the experimental fly; 'last_n_training' plots the last N; "
        "'first_last_n_training' writes separate first-N and last-N abstract plots. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--reward-raster",
    action="store_true",
    help=(
        "Plot a raster of optogenetic reward (LED pulse) times for a random subset "
        "of experimental flies, with one row per fly and time on the x-axis."
    ),
)
g.add_argument(
    "--reward-raster-nflies",
    type=int,
    default=0,
    help=(
        "Maximum number of flies (videos) to include in the raster. "
        "0 means include all flies in the selected subset. Default: %(default)s."
    ),
)
g.add_argument(
    "--reward-raster-seed",
    type=int,
    default=None,
    help="Random seed for selecting flies for the raster (optional).",
)
g.add_argument(
    "--reward-raster-per-training",
    action="store_true",
    help=(
        "If set, create one subplot per training (time zero at each training start). "
        "If not set, plot the full experiment timeline and mark training boundaries."
    ),
)
g.add_argument(
    "--reward-raster-marker-size",
    type=float,
    default=6.0,
    help="Marker size for rewards in the raster plot. Default: %(default)s.",
)
g.add_argument(
    "--reward-raster-trainings",
    type=parse_training_selector,
    default=None,
    help=(
        'Subset of trainings to include in the reward raster (1-based). '
        'Examples: "1", "1,3", "2-4", "1,3-5". '
        "Within each selected training, the included sync buckets are further "
        "restricted by the global --skip-first-sync-buckets / --keep-first-sync-buckets window."
    ),
)
g.add_argument(
    "--reward-raster-first-n-rewards",
    type=int,
    default=0,
    help=(
        "If > 0, keep only the first N actual rewards per fly within the selected "
        "analysis window. 0 means keep all rewards in the window."
    ),
)
g.add_argument(
    "--reward-raster-sli-group",
    type=str,
    choices=("top", "bottom"),
    default=None,
    help=(
        "Restrict reward rasters to a selected SLI subset: 'top' or 'bottom'. "
        "Uses the SLI selection configured by --best-worst-sli together with "
        "--best-worst-fraction and/or the side-specific flags "
        "--top-sli-fraction and --bottom-sli-fraction."
    ),
)
g.add_argument(
    "--reward-raster-sort",
    type=str,
    choices=("none", "total_rewards", "time_to_first_reward", "sli"),
    default="none",
    help=(
        "Optional row ordering for the reward raster. "
        "'total_rewards' sorts descending by reward count in the selected window; "
        "'time_to_first_reward' sorts ascending by the first reward time in the selected window; "
        "'sli' sorts descending by SLI."
    ),
)
g.add_argument(
    "--reward-raster-out",
    type=str,
    default="imgs/reward_raster.png",
    help="Output path for the reward raster image.",
)
g.add_argument(
    "--first-n-reward-diagnostics",
    action="store_true",
    help=(
        "Export per-fly diagnostics anchored to the frame/time of each fly's "
        "nth actual reward within the selected window, with an optional scatter plot."
    ),
)
g.add_argument(
    "--first-n-reward-diagnostics-n",
    type=int,
    default=10,
    help=(
        "Nth actual reward used to define the per-fly diagnostic cutoff within the "
        "selected analysis window. Default: %(default)s."
    ),
)
g.add_argument(
    "--first-n-reward-diagnostics-trainings",
    type=parse_training_selector,
    default=None,
    help=(
        'Subset of trainings to include in the first-n reward diagnostics (1-based). '
        'Examples: "1", "1,3", "2-4". Within each selected training, the included '
        "sync buckets are further restricted by the global "
        "--skip-first-sync-buckets / --keep-first-sync-buckets window."
    ),
)
g.add_argument(
    "--first-n-reward-diagnostics-sli-group",
    type=str,
    choices=("all", "top", "bottom"),
    default="all",
    help=(
        "Subset to use for first-n reward diagnostics: all flies, top-SLI flies, "
        "or bottom-SLI flies. Top/bottom use the same SLI selection configured by "
        "--best-worst-sli together with --best-worst-fraction and/or the side-"
        "specific flags --top-sli-fraction and --bottom-sli-fraction."
    ),
)
g.add_argument(
    "--first-n-reward-diagnostics-csv",
    type=str,
    default=FIRST_N_REWARD_DIAGNOSTICS_CSV_FILE,
    help="Output CSV path for first-n reward diagnostics.",
)
g.add_argument(
    "--first-n-reward-diagnostics-npz",
    type=str,
    default=None,
    help="Optional NPZ output path for first-n reward diagnostics.",
)
g.add_argument(
    "--first-n-reward-diagnostics-plot-out",
    type=str,
    default=FIRST_N_REWARD_DIAGNOSTICS_PLOT_FILE,
    help="Output image path for the first-n reward diagnostics scatter plot.",
)
g.add_argument(
    "--first-n-reward-diagnostics-xlabel",
    type=str,
    default=None,
    help="Optional x-axis label override for the first-n reward diagnostics scatter plot.",
)
g.add_argument(
    "--first-n-reward-diagnostics-ylabel",
    type=str,
    default=None,
    help="Optional y-axis label override for the first-n reward diagnostics scatter plot.",
)
g.add_argument(
    "--first-n-reward-diagnostics-pi-threshold",
    type=int,
    default=10,
    help=(
        "Minimum total actual/control circle entries required before reward PI is "
        "reported at the nth-reward cutoff. Default: %(default)s."
    ),
)
g.add_argument(
    "--first-n-reward-diagnostics-max-span-s",
    type=float,
    default=None,
    help=(
        "Optional final filter: keep only flies whose first-N reward span "
        "(nth minus first actual reward time, within the selected window) is at most "
        "this many seconds."
    ),
)
g.add_argument(
    "--first-n-reward-diagnostics-max-time-to-nth-s",
    type=float,
    default=None,
    help=(
        "Optional final filter: keep only flies whose nth actual reward occurs within "
        "this many seconds from the start of the selected analysis window."
    ),
)
g.add_argument(
    "--first-n-reward-diagnostics-reward-event-type",
    type=str,
    choices=("actual", "calc"),
    default="actual",
    help=(
        "Reward event type used for the first-n reward diagnostics timing metrics. "
        "'actual' preserves historical behavior; 'calc' aligns these timing metrics "
        "with calculated rewards used elsewhere."
    ),
)
g.add_argument(
    "--first-n-reward-diagnostics-x-by",
    type=str,
    choices=(
        "sli",
        "cutoff_frame",
        "cutoff_training",
        "cutoff_time_since_selected_window_start_s",
        "cutoff_time_since_cutoff_training_start_s",
        "time_to_first_actual_reward_s",
        "time_to_nth_actual_reward_s",
        "first_n_reward_span_s",
        "actual_reward_count_by_cutoff",
        "control_reward_count_by_cutoff",
        "actual_circle_entry_count_by_cutoff",
        "control_circle_entry_count_by_cutoff",
        "reward_pi_by_cutoff",
        "actual_entry_minus_reward_count_by_cutoff",
        "control_entry_minus_reward_count_by_cutoff",
        "control_to_actual_entry_ratio_by_cutoff",
        "control_to_actual_reward_ratio_by_cutoff",
        "actual_reward_count_in_selected_window",
        "reward_event_type",
        "selected_reward_count_in_selected_window",
        "time_to_first_selected_reward_s",
        "time_to_nth_selected_reward_s",
        "first_n_selected_reward_span_s",
        "selected_reward_rate_to_nth_per_min",
        "first_n_selected_reward_distance_traveled_mm",
        "selected_reward_rate_to_nth_per_m",
    ),
    default="first_n_reward_span_s",
    help="Metric used for the x-axis of the first-n reward diagnostics scatter plot.",
)
g.add_argument(
    "--first-n-reward-diagnostics-y-by",
    type=str,
    choices=(
        "sli",
        "cutoff_frame",
        "cutoff_training",
        "cutoff_time_since_selected_window_start_s",
        "cutoff_time_since_cutoff_training_start_s",
        "time_to_first_actual_reward_s",
        "time_to_nth_actual_reward_s",
        "first_n_reward_span_s",
        "actual_reward_count_by_cutoff",
        "control_reward_count_by_cutoff",
        "actual_circle_entry_count_by_cutoff",
        "control_circle_entry_count_by_cutoff",
        "reward_pi_by_cutoff",
        "actual_entry_minus_reward_count_by_cutoff",
        "control_entry_minus_reward_count_by_cutoff",
        "control_to_actual_entry_ratio_by_cutoff",
        "control_to_actual_reward_ratio_by_cutoff",
        "actual_reward_count_in_selected_window",
        "reward_event_type",
        "selected_reward_count_in_selected_window",
        "time_to_first_selected_reward_s",
        "time_to_nth_selected_reward_s",
        "first_n_selected_reward_span_s",
        "selected_reward_rate_to_nth_per_min",
        "first_n_selected_reward_distance_traveled_mm",
        "selected_reward_rate_to_nth_per_m",
    ),
    default="sli",
    help="Metric used for the y-axis of the first-n reward diagnostics scatter plot.",
)
g.add_argument(
    "--first-n-reward-diagnostics-color-by",
    type=lambda s: _parse_optional_choice(
        s,
        allowed=(
            "sli",
            "cutoff_frame",
            "cutoff_training",
            "cutoff_time_since_selected_window_start_s",
            "cutoff_time_since_cutoff_training_start_s",
            "time_to_first_actual_reward_s",
            "time_to_nth_actual_reward_s",
            "first_n_reward_span_s",
            "control_circle_entry_count_by_cutoff",
            "control_reward_count_by_cutoff",
            "actual_circle_entry_count_by_cutoff",
            "actual_reward_count_by_cutoff",
            "reward_pi_by_cutoff",
            "actual_entry_minus_reward_count_by_cutoff",
            "control_entry_minus_reward_count_by_cutoff",
            "control_to_actual_entry_ratio_by_cutoff",
            "control_to_actual_reward_ratio_by_cutoff",
            "actual_reward_count_in_selected_window",
            "selected_reward_count_in_selected_window",
            "time_to_first_selected_reward_s",
            "time_to_nth_selected_reward_s",
            "first_n_selected_reward_span_s",
            "selected_reward_rate_to_nth_per_min",
            "first_n_selected_reward_distance_traveled_mm",
            "selected_reward_rate_to_nth_per_m",
        ),
        flag_name="--first-n-reward-diagnostics-color-by",
    ),
    default="control_circle_entry_count_by_cutoff",
    help=(
        "Metric used to color the first-n reward diagnostics scatter plot. "
        "Use 'none' or 'null' to disable the color bar and draw a plain scatter."
    ),
)
g.add_argument(
    "--first-n-reward-diagnostics-label-low-sli-outliers",
    type=int,
    default=0,
    help=(
        "If > 0, label this many most negative SLI-vs-span outliers in the "
        "first-n reward diagnostics scatter plot."
    ),
)
g.add_argument(
    "--first-n-reward-sli-comparison",
    action="store_true",
    help=(
        "Compare first-n reward timing between bottom- and top-SLI learner groups "
        "using a swarm plot overlaid on a box plot, plus a Welch t-test annotation."
    ),
)
g.add_argument(
    "--first-n-reward-sli-comparison-n",
    type=int,
    default=10,
    help=(
        "Nth actual reward used for the SLI-group comparison. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--first-n-reward-sli-comparison-trainings",
    type=parse_training_selector,
    default=None,
    help=(
        'Subset of trainings to include in the first-n SLI comparison (1-based). '
        'Examples: "1", "1,3", "2-4". Within each selected training, the included '
        "sync buckets are further restricted by the global "
        "--skip-first-sync-buckets / --keep-first-sync-buckets window."
    ),
)
g.add_argument(
    "--first-n-reward-sli-comparison-metric",
    type=str,
    choices=(
        "time_to_first_actual_reward_s",
        "time_to_nth_actual_reward_s",
        "first_n_reward_span_s",
        "time_to_first_selected_reward_s",
        "time_to_nth_selected_reward_s",
        "first_n_selected_reward_span_s",
        "cutoff_time_since_selected_window_start_s",
        "cutoff_time_since_cutoff_training_start_s",
        "reward_pi_by_cutoff",
        "actual_reward_count_by_cutoff",
        "control_reward_count_by_cutoff",
        "actual_circle_entry_count_by_cutoff",
        "control_circle_entry_count_by_cutoff",
        "actual_reward_count_in_selected_window",
        "sli",
    ),
    default="time_to_nth_actual_reward_s",
    help=(
        "Per-fly metric to compare between bottom- and top-SLI groups. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--first-n-reward-sli-comparison-reward-event-type",
    type=str,
    choices=("actual", "calc"),
    default="actual",
    help=(
        "Reward event type used when building first-n reward SLI-group comparison "
        "metrics. 'actual' preserves historical behavior; 'calc' aligns with "
        "calculated rewards."
    ),
)
g.add_argument(
    "--first-n-reward-sli-comparison-pi-threshold",
    type=int,
    default=10,
    help=(
        "Minimum total actual/control circle entries required before reward PI is "
        "reported at the nth-reward cutoff. Default: %(default)s."
    ),
)
g.add_argument(
    "--first-n-reward-sli-comparison-max-span-s",
    type=float,
    default=None,
    help=(
        "Optional final filter: keep only flies whose first-N reward span "
        "(nth minus first actual reward time, within the selected window) is at most "
        "this many seconds."
    ),
)
g.add_argument(
    "--first-n-reward-sli-comparison-max-time-to-nth-s",
    type=float,
    default=None,
    help=(
        "Optional final filter: keep only flies whose nth actual reward occurs within "
        "this many seconds from the start of the selected analysis window."
    ),
)
g.add_argument(
    "--first-n-reward-sli-comparison-csv",
    type=str,
    default=FIRST_N_REWARD_SLI_COMPARISON_CSV_FILE,
    help="Output CSV path for the first-n SLI comparison rows.",
)
g.add_argument(
    "--first-n-reward-sli-comparison-plot-out",
    type=str,
    default=FIRST_N_REWARD_SLI_COMPARISON_PLOT_FILE,
    help="Output image path for the first-n SLI comparison plot.",
)
g.add_argument(
    "--reward-lv",
    action="store_true",
    help="Compute per-sync-bucket local variation (LV) of reward timing "
    "(LV≈1: Poisson-like; >1: more clustered). Stores results in va.syncRewardLV.",
)
g.add_argument(
    "--btw-rwd-trn",
    type=int,
    help="1-based training index for between-reward trajectory plots.",
)
g.add_argument(
    "--btw-rwd-bkt",
    type=int,
    help=(
        "1-based sync bucket index within the specified training. Required for "
        "--btw-rwd-mode=bucket_random."
    ),
)
g.add_argument(
    "--btw-rwd-num",
    type=int,
    default=1,
    help=(
        "Number of between-reward trajectory examples to plot per fly "
        "for the selected mode. In first/last training modes, this is the "
        "number of between-reward segments to overlay."
    ),
)
g.add_argument(
    "--btw-rwd-schematic",
    type=str,
    choices=(
        "none",
        "maxdist",
        "maxdist_synth",
        "commag_synth",
        "commag_synth_vector_mean",
        "commag_synth_mean_magnitude",
        "return_leg_dist",
        "return_leg_dist_synth",
        "turnback_ratio_synth",
        "agarose_avoidance_ratio_synth",
    ),
    default="none",
    help=(
        "Optional metric-annotation overlay for --btw-rwd-plots. "
        "'maxdist' marks the farthest point from the reward center and draws "
        "the Dmax radius using a real trajectory; 'maxdist_synth' draws a "
        "synthetic explanatory trajectory with a symbolic Dmax label; "
        "'commag_synth' draws a synthetic explanatory schematic for mean "
        "per-between-reward-segment COM magnitude aggregation; "
        "'commag_synth_vector_mean' explicitly shows the historical "
        "component-wise vector-mean aggregation; "
        "'commag_synth_mean_magnitude' explicitly shows the mean of "
        "per-segment COM magnitudes aggregation; "
        "'return_leg_dist' highlights the trajectory segment after dMax on a "
        "real between-reward path; 'return_leg_dist_synth' draws a synthetic "
        "explanatory return-leg example; 'turnback_ratio_synth' draws a "
        "synthetic dual-circle turnback-ratio schematic using the current "
        "turnback radius parameters; 'agarose_avoidance_ratio_synth' draws a "
        "synthetic dual-circle agarose-avoidance schematic using the current "
        "agarose outer-circle padding. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--btw-rwd-seed",
    type=int,
    default=None,
    help=(
        "Random seed for between-reward trajectory selection (optional). "
        "If omitted, a random interval is chosen each run."
    ),
)
g.add_argument(
    "--btw-rwd-max-dist-mm",
    type=float,
    default=None,
    help=(
        "If set, only sample between-reward segments whose total distance traveled "
        "is <= this threshold (in mm). Distance is computed over the reward-to-reward "
        "interval itself (excluding any plot padding)."
    ),
)
g.add_argument(
    "--btw-rwd-short-strict",
    action="store_true",
    help=(
        "If --btw-rwd-max-dist-mm yields no candidates, do NOT fall back to the full "
        "pool; instead skip plotting for that fly/bucket."
    ),
)

g.add_argument(
    "--btw-rwd-zoom",
    action="store_true",
    help=(
        "If set, zoom axes around the reward circle instead of showing the full floor."
    ),
)
g.add_argument(
    "--btw-rwd-zoom-radius-mm",
    type=float,
    default=None,
    help=(
        "Zoom window radius in mm around reward circle center. If omitted, a default "
        "is derived from the reward radius (see --btw-rwd-zoom-radius-mult)."
    ),
)
g.add_argument(
    "--btw-rwd-zoom-radius-mult",
    type=float,
    default=3.0,
    help=(
        "If --btw-rwd-zoom-radius-mm is not set, zoom window radius is "
        "(reward_radius * this multiplier). Default: %(default)s."
    ),
)
g.add_argument(
    "--btw-rwd-hist-suptitle",
    action="store_true",
    help="Show the figure suptitle for between-reward histograms (distance + COM magnitude). "
    "By default, these plots omit the suptitle for cleaner panels.",
)
g.add_argument(
    "--btw-rwd-dist-hist",
    action="store_true",
    help=(
        "Plot histograms of distances traveled between consecutive rewards, "
        "pooled across experimental flies and separated by training."
    ),
)
g.add_argument(
    "--btw-rwd-dist-export-hist",
    type=str,
    default=None,
    help=(
        "Export binned histogram data (counts + bin edges) for between-reward distances "
        "as a compressed .npz file. Intended for later overlay plotting across groups."
    ),
)
g.add_argument(
    "--btw-rwd-dist-nbins",
    type=int,
    default=30,
    help=(
        "Number of bins to use in the between-reward distance histograms. Default: 30."
    ),
)
g.add_argument(
    "--btw-rwd-dist-bin-edges",
    type=str,
    default=None,
    help=(
        "Explicit comma-separated bin edges for between-reward distance histograms "
        '(e.g. "0,1,2,3,5,8,12,20,30,50"). '
        "If provided, overrides --btw-rwd-dist-nbins/--btw-rwd-dist-max for bin construction."
    ),
)
g.add_argument(
    "--btw-rwd-dist-max",
    type=float,
    default=None,
    help=(
        "Maximum distance (mm) to include in the between-reward distance "
        "histograms. Distances beyond this value are discarded for plotting. "
        "By default, the full range is shown."
    ),
)
g.add_argument(
    "--btw-rwd-dist-normalize",
    action="store_true",
    help=(
        "Normalize between-reward distance histograms so the y-axis shows "
        "the proportion of segments per bin instead of raw counts."
    ),
)
g.add_argument(
    "--btw-rwd-dist-pool-trainings",
    action="store_true",
    help=(
        "Pool between-reward distances across all trainings into a single "
        "histogram instead of plotting one panel per training."
    ),
)
g.add_argument(
    "--btw-rwd-dist-trainings",
    type=parse_training_selector,
    default=None,
    help='Subset of trainings to plot (1-based). Examples: "1", "1,3", "2-4", "1,3-5". Ignored if --btw-rwd-dist-pool-trainings is set.',
)
g.add_argument(
    "--btw-rwd-dist-top-sli",
    action="store_true",
    help=(
        "When plotting between-reward distance histograms, restrict to flies "
        "in the top SLI fraction (see --best-worst-sli, --best-worst-fraction, "
        "and --best-worst-trn). By default, all flies are included."
    ),
)
g.add_argument(
    "--btw-rwd-dist-sli-group",
    type=str,
    choices=("top", "bottom"),
    default=None,
    help=(
        "Restrict between-reward distance histograms/export to a selected "
        "SLI subset: 'top' or 'bottom'. Uses the SLI selection configured by "
        "--best-worst-sli together with --best-worst-fraction and/or the side-specific "
        "flags --top-sli-fraction and --bottom-sli-fraction."
    ),
)
g.add_argument(
    "--btw-rwd-dist-ymax",
    type=float,
    default=None,
    help=(
        "Set a fixed maximum for the y-axis in between-reward distance "
        "histograms. By default, matplotlib chooses the y-axis scale."
    ),
)
g.add_argument(
    "--btw-rwd-dist-exclude-wall-contact",
    action="store_true",
    help=(
        "Exclude between-reward segments that overlap any wall-contact region "
        "(segment-wise exclusion) before computing distance histograms."
    ),
)
g.add_argument(
    "--btw-rwd-dist-per-fly",
    action="store_true",
    help=(
        "Compute between-reward distance histograms per fly first, then average "
        "across flies (prevents overweighting flies/videos with many segments)."
    ),
)
g.add_argument(
    "--btw-rwd-dist-min-segs-per-fly",
    type=int,
    default=10,
    help=(
        "When using --btw-rwd-dist-per-fly, exclude any fly/unit with fewer than "
        "this many between-reward segments in the selected window (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-dist-ci",
    action="store_true",
    help=(
        "When using --btw-rwd-dist-per-fly, draw per-bin confidence intervals "
        "across flies."
    ),
)
g.add_argument(
    "--btw-rwd-dist-ci-conf",
    type=float,
    default=0.95,
    help=(
        "Confidence level for --btw-rwd-dist-ci (default: %(default)s). "
        "Only used with --btw-rwd-dist-per-fly."
    ),
)
g.add_argument(
    "--btw-rwd-maxdist-hist",
    action="store_true",
    help=(
        "Plot per-fly histograms of the maximum distance from the reward-circle "
        "center reached by between-reward trajectories."
    ),
)
g.add_argument(
    "--btw-rwd-maxdist-export-hist",
    type=str,
    default=None,
    help=(
        "Export the per-fly between-reward maximum-distance histogram bundle "
        "as a compressed .npz file."
    ),
)
g.add_argument(
    "--btw-rwd-maxdist-bin-edges",
    type=str,
    default=None,
    help=(
        "Comma-separated maximum-distance bin edges in mm. "
        "Default: 0,2,4,6,8,10,12,14,16."
    ),
)
g.add_argument(
    "--btw-rwd-maxdist-trainings",
    type=parse_training_selector,
    default=None,
    help=(
        "Subset of trainings to plot (1-based), for example '2' or '1,3'."
    ),
)
g.add_argument(
    "--btw-rwd-maxdist-pool-trainings",
    action="store_true",
    help=(
        "Pool all trainings into one per-fly histogram. "
        "--btw-rwd-maxdist-trainings is ignored in this mode."
    ),
)
g.add_argument(
    "--btw-rwd-maxdist-ymax",
    type=float,
    default=None,
    help="Optional fixed y-axis maximum for the maximum-distance histogram.",
)
g.add_argument(
    "--btw-rwd-norm-dist-hist",
    action="store_true",
    help=(
        "Plot histograms of between-reward distances after normalizing segment lengths "
        "within each fly, then averaging the per-fly histograms across flies."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-export-hist",
    type=str,
    default=None,
    help=(
        "Export binned histogram data for per-fly-normalized between-reward distances "
        "as a compressed .npz file for later overlay plotting across groups."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-norm-by",
    type=str,
    choices=("mean", "median"),
    default="mean",
    help=(
        "Per-fly normalization denominator for between-reward normalized-distance histograms "
        "(default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-transform",
    type=str,
    choices=("none", "log10"),
    default="none",
    help=(
        "Optional transform applied after per-fly normalization. "
        "'log10' plots log10(normalized distance traveled)."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-nbins",
    type=int,
    default=30,
    help=(
        "Number of bins to use in the between-reward normalized-distance histograms. "
        "Default: 30."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-bin-edges",
    type=str,
    default=None,
    help=(
        "Explicit comma-separated bin edges for between-reward normalized-distance histograms. "
        "Useful especially with --btw-rwd-norm-dist-transform log10 when negative x values are expected."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-min",
    type=float,
    default=None,
    help=(
        "Minimum x value to include in between-reward normalized-distance histograms. "
        "Mainly useful with --btw-rwd-norm-dist-transform log10."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-max",
    type=float,
    default=None,
    help=(
        "Maximum x value to include in between-reward normalized-distance histograms. "
        "Values beyond this bound are discarded for plotting/export."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-pool-trainings",
    action="store_true",
    help=(
        "Pool per-fly-normalized between-reward distances across all trainings into a single "
        "histogram instead of plotting one panel per training."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-trainings",
    type=parse_training_selector,
    default=None,
    help='Subset of trainings to plot (1-based). Examples: "1", "1,3", "2-4", "1,3-5". Ignored if --btw-rwd-norm-dist-pool-trainings is set.',
)
g.add_argument(
    "--btw-rwd-norm-dist-min-segs-per-fly",
    type=int,
    default=10,
    help=(
        "Exclude any fly/unit with fewer than this many normalized between-reward segments "
        "in the selected window (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-ci-conf",
    type=float,
    default=0.95,
    help=(
        "Confidence level for per-bin confidence intervals across flies "
        "in --btw-rwd-norm-dist-hist (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-ymax",
    type=float,
    default=None,
    help=(
        "Set a fixed maximum for the y-axis in between-reward normalized-distance "
        "histograms."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-exclude-wall-contact",
    action="store_true",
    help=(
        "Exclude between-reward segments that overlap any wall-contact region before "
        "building the normalized-distance histograms."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-exclude-nonwalking-frames",
    action="store_true",
    help=(
        "Within each between-reward segment, exclude non-walking frames before computing "
        "distance traveled for the normalized-distance histograms."
    ),
)
g.add_argument(
    "--btw-rwd-norm-dist-min-walk-frames",
    type=int,
    default=2,
    help=(
        "When --btw-rwd-norm-dist-exclude-nonwalking-frames is set, require at least this many "
        "walking frames in a segment to keep it (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-hist",
    action="store_true",
    help=(
        "Plot histograms of between-reward tortuosity-like segment metrics, "
        "separated by training."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-export-hist",
    type=str,
    default=None,
    help=(
        "Export binned histogram data (counts + bin edges) for between-reward "
        "tortuosity as a compressed .npz file for later overlay plotting."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-mode",
    type=str,
    choices=(
        "path_over_max_radius",
        "path_over_displacement",
        "straightness",
        "excess_path",
    ),
    default="path_over_max_radius",
    help=(
        "Definition of the between-reward tortuosity metric. "
        "'path_over_max_radius' matches the loop/trip tortuosity definition from "
        "Goldschmidt et al.: path length divided by maximum radial distance from "
        "the reward center. 'path_over_displacement', 'straightness', and "
        "'excess_path' are chord-based comparison metrics."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-transform",
    type=str,
    choices=("none", "log10"),
    default="none",
    help=(
        "Optional transform applied after computing the tortuosity metric. "
        "'log10' is useful for long-tailed tortuosity distributions."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-nbins",
    type=int,
    default=30,
    help="Number of bins for between-reward tortuosity histograms (default: 30).",
)
g.add_argument(
    "--btw-rwd-tortuosity-bin-edges",
    type=str,
    default=None,
    help=(
        "Explicit comma-separated bin edges for between-reward tortuosity histograms. "
        "Useful especially with --btw-rwd-tortuosity-transform log10."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-min",
    type=float,
    default=None,
    help="Minimum x value to include in between-reward tortuosity histograms.",
)
g.add_argument(
    "--btw-rwd-tortuosity-max",
    type=float,
    default=None,
    help=(
        "Maximum x value to include in between-reward tortuosity histograms. "
        "Values beyond this bound are discarded for plotting/export."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-pool-trainings",
    action="store_true",
    help=(
        "Pool between-reward tortuosity values across all trainings into a single "
        "histogram instead of plotting one panel per training."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-trainings",
    type=parse_training_selector,
    default=None,
    help='Subset of trainings to plot (1-based). Examples: "1", "1,3", "2-4", "1,3-5". Ignored if --btw-rwd-tortuosity-pool-trainings is set.',
)
g.add_argument(
    "--btw-rwd-tortuosity-per-fly",
    action="store_true",
    help=(
        "Compute between-reward tortuosity histograms per fly first, then average "
        "across flies."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-min-segs-per-fly",
    type=int,
    default=10,
    help=(
        "When using --btw-rwd-tortuosity-per-fly, exclude any fly/unit with fewer "
        "than this many kept segments (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-ci",
    action="store_true",
    help=(
        "When using --btw-rwd-tortuosity-per-fly, draw per-bin confidence intervals "
        "across flies."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-ci-conf",
    type=float,
    default=0.95,
    help=(
        "Confidence level for --btw-rwd-tortuosity-ci (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-ymax",
    type=float,
    default=None,
    help="Set a fixed maximum for the y-axis in between-reward tortuosity histograms.",
)
g.add_argument(
    "--btw-rwd-tortuosity-exclude-wall-contact",
    action="store_true",
    help=(
        "Exclude between-reward segments that overlap any wall-contact region before "
        "computing the tortuosity metric."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-exclude-nonwalking-frames",
    action="store_true",
    help=(
        "Within each between-reward segment, exclude non-walking frames before "
        "computing path length and net displacement."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-min-walk-frames",
    type=int,
    default=2,
    help=(
        "When --btw-rwd-tortuosity-exclude-nonwalking-frames is set, require at least "
        "this many walking frames in a segment to keep it (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-exclude-reward-endpoints",
    action="store_true",
    help=(
        "Exclude both reward endpoint frames when computing between-reward tortuosity, "
        "i.e. use frames strictly between consecutive rewards."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-min-radius-mm",
    type=float,
    default=0.0,
    help=(
        "Minimum maximum radial distance from the reward center required for a segment "
        "to contribute to the paper-style tortuosity histogram. Segments below this "
        "threshold are dropped."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-min-displacement-mm",
    type=float,
    default=0.0,
    help=(
        "Minimum kept-frame net displacement required for chord-based tortuosity "
        "comparison modes. Ignored by the default path_over_max_radius mode."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm",
    action="store_true",
    help=(
        "Compute one mean between-reward tortuosity value per fly and plot those "
        "per-fly means as training-wise swarm plots."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-export",
    type=str,
    default=None,
    help=(
        "Export per-fly mean tortuosity values (one scalar per fly per training) "
        "as a compressed .npz for side-by-side group swarm plotting."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-trainings",
    type=parse_training_selector,
    default=None,
    help='Subset of trainings to include (1-based). Examples: "1", "1,3", "2-4".',
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-scope",
    type=str,
    choices=("full", "return_leg"),
    default="full",
    help=(
        "Segment window for per-fly mean tortuosity. 'full' uses the entire "
        "between-reward segment; 'return_leg' starts at the max-distance frame "
        "and ends at reward re-entry."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-mode",
    type=str,
    choices=(
        "path_over_max_radius",
        "path_over_displacement",
        "straightness",
        "excess_path",
    ),
    default="path_over_max_radius",
    help="Tortuosity definition used for the per-fly mean swarm plot.",
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-min-segments-per-fly",
    type=int,
    default=1,
    help=(
        "Minimum number of valid between-reward segments required for a fly to "
        "contribute a mean tortuosity value (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-exclude-wall-contact",
    action="store_true",
    help="Exclude between-reward segments that overlap wall-contact regions.",
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-exclude-nonwalking-frames",
    action="store_true",
    help="Exclude non-walking frames before computing each segment's tortuosity.",
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-min-walk-frames",
    type=int,
    default=2,
    help="Minimum walking frames required per segment (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-exclude-reward-endpoints",
    action="store_true",
    help="Use frames strictly between consecutive rewards for each segment metric.",
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-min-radius-mm",
    type=float,
    default=0.0,
    help=(
        "Minimum maximum radial distance from the reward center required for "
        "path_over_max_radius tortuosity."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-min-displacement-mm",
    type=float,
    default=0.0,
    help="Minimum net displacement required for chord-based tortuosity modes.",
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-ymax",
    type=float,
    default=None,
    help="Set a fixed maximum for the y-axis in per-fly tortuosity swarm plots.",
)
g.add_argument(
    "--btw-rwd-tortuosity-mean-swarm-suptitle",
    action="store_true",
    help="Show a title on the single-group per-fly tortuosity swarm plot.",
)
g.add_argument(
    "--btw-rwd-tortuosity-wall-scatter-export",
    type=str,
    default=None,
    help=(
        "Export segment-level wall-contact percentage and tortuosity values as "
        "a compressed .npz for scatter/hexbin plotting."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-wall-scatter-training",
    type=int,
    default=1,
    help="Training to export for tortuosity-vs-wall-contact scatter data (1-based).",
)
g.add_argument(
    "--btw-rwd-tortuosity-wall-scatter-scope",
    type=str,
    choices=("full", "return_leg"),
    default="full",
    help=(
        "Segment window for tortuosity-vs-wall-contact export. 'full' uses the "
        "entire between-reward segment; 'return_leg' starts at the max-distance frame."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-wall-scatter-mode",
    type=str,
    choices=(
        "path_over_max_radius",
        "path_over_displacement",
        "straightness",
        "excess_path",
    ),
    default="path_over_max_radius",
    help="Tortuosity definition used for wall-contact scatter export.",
)
g.add_argument(
    "--btw-rwd-tortuosity-wall-scatter-exclude-nonwalking-frames",
    action="store_true",
    help=(
        "Exclude non-walking frames before computing segment tortuosity and "
        "wall-contact percentage."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-wall-scatter-min-walk-frames",
    type=int,
    default=2,
    help="Minimum walking frames required per segment (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-tortuosity-wall-scatter-exclude-reward-endpoints",
    action="store_true",
    help="Use frames strictly between consecutive rewards for each segment metric.",
)
g.add_argument(
    "--btw-rwd-tortuosity-wall-scatter-min-radius-mm",
    type=float,
    default=0.0,
    help="Minimum max radial distance required for path_over_max_radius tortuosity.",
)
g.add_argument(
    "--btw-rwd-tortuosity-wall-scatter-min-displacement-mm",
    type=float,
    default=0.0,
    help="Minimum net displacement required for chord-based tortuosity modes.",
)
g.add_argument(
    "--btw-rwd-tortuosity-box",
    action="store_true",
    help=(
        "Export and/or plot raw-domain tortuosity values binned by each segment's "
        "maximum radial distance from the reward center, for box-and-whisker plots."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-export",
    type=str,
    default=None,
    help=(
        "Export tortuosity-by-max-distance boxplot data as a compressed .npz bundle."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-trainings",
    type=parse_training_selector,
    default=None,
    help=(
        "Training to export for tortuosity boxplot bundles (1-based). "
        "Use one training per export, e.g. '1' or '2'. Defaults to training 1."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-bin-edges",
    type=str,
    default=None,
    help=(
        "Explicit comma-separated max-distance bin edges in mm for tortuosity boxplots, "
        'e.g. "3,6,9,12,15,20,30,40,50".'
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-bin-width-mm",
    type=float,
    default=3.0,
    help=(
        "Max-distance bin width in mm for tortuosity boxplots when explicit edges "
        "are not provided (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-min-mm",
    type=float,
    default=3.0,
    help="Minimum max-distance bin edge for tortuosity boxplots (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-max-mm",
    type=float,
    default=50.0,
    help="Maximum max-distance bin edge for tortuosity boxplots (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-min-radius-mm",
    type=float,
    default=0.0,
    help=(
        "Minimum maximum radial distance from the reward center required for a segment "
        "to enter the tortuosity boxplot bundle."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-min-segments-per-bin",
    type=int,
    default=1,
    help=(
        "Minimum number of segments required for a max-distance bin to be retained "
        "in the boxplot bundle (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-unit-stat",
    type=str,
    choices=("median", "mean"),
    default="median",
    help=(
        "Per-fly summary statistic used within each max-distance bin before drawing "
        "boxplots across flies (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-segment-level",
    action="store_true",
    help=(
        "Use raw segment-level tortuosity values in each box instead of summarizing "
        "within fly first. Useful for diagnostics; per-fly summaries are the default."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-exclude-wall-contact",
    action="store_true",
    help="Exclude between-reward segments that overlap wall-contact regions.",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-exclude-nonwalking-frames",
    action="store_true",
    help="Exclude non-walking frames before computing path length and max radius.",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-min-walk-frames",
    type=int,
    default=2,
    help="Minimum walking frames required per segment (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-exclude-reward-endpoints",
    action="store_true",
    help="Use frames strictly between consecutive rewards for the boxplot metric.",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-ymax",
    type=float,
    default=None,
    help="Optional y-axis maximum when plotting a single boxplot bundle from analyze.py.",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-showfliers",
    action="store_true",
    help="Draw outlier points when plotting a single boxplot bundle from analyze.py.",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-no-plot",
    action="store_true",
    help="When --btw-rwd-tortuosity-box is set, export only and skip the single-group plot.",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-segments-tsv",
    type=str,
    default=None,
    help=(
        "Optional TSV of sampled between-reward segments per max-distance bin "
        "(top, median-like, and random tortuosity examples)."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-segments-plot-dir",
    type=str,
    default=None,
    help=(
        "Optional directory for sampled between-reward trajectory images annotated "
        "with path length, max radius, and tortuosity."
    ),
)
g.add_argument(
    "--btw-rwd-tortuosity-box-segments-top-k",
    type=int,
    default=3,
    help="Number of highest-tortuosity segments to sample per bin (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-segments-median-k",
    type=int,
    default=3,
    help="Number of median-like tortuosity segments to sample per bin (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-segments-random-k",
    type=int,
    default=3,
    help="Number of random tortuosity segments to sample per bin (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-segments-seed",
    type=int,
    default=0,
    help="Random seed for sampled tortuosity segments (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-segments-plot-zoom",
    action="store_true",
    help="Zoom sampled segment images around the reward circle.",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-segments-plot-zoom-radius-mm",
    type=float,
    default=None,
    help="Optional zoom radius in mm for sampled segment images.",
)
g.add_argument(
    "--btw-rwd-tortuosity-box-segments-plot-pad",
    type=int,
    default=5,
    help="Frame padding around sampled segment intervals (default: %(default)s).",
)
g.add_argument(
    "--reward-count-hist",
    action="store_true",
    help=(
        "Plot histograms of total reward counts per fly, separated by training. "
        "Counts are computed within the included sync-bucket window."
    ),
)
g.add_argument(
    "--reward-count-export-hist",
    type=str,
    default=None,
    help=(
        "Export binned histogram data (counts + bin edges) for reward counts "
        "as a compressed .npz for later overlay plotting across groups."
    ),
)
g.add_argument(
    "--reward-count-nbins",
    type=int,
    default=25,
    help="Number of bins for reward-count histograms (default: 25).",
)
g.add_argument(
    "--reward-count-bin-edges",
    type=str,
    default=None,
    help=(
        "Explicit comma-separated bin edges for reward-count histograms. "
        "Tip for integer counts: use half-integer edges like '-0.5,0.5,1.5,...'. "
        "If provided, overrides --reward-count-nbins/--reward-count-max."
    ),
)
g.add_argument(
    "--reward-count-max",
    type=float,
    default=None,
    help=(
        "Maximum reward count to include in the reward-count histograms. "
        "Values beyond this are discarded for plotting. By default, the full range is shown."
    ),
)
g.add_argument(
    "--reward-count-per-fly",
    action="store_true",
    help=(
        "Export reward-count histograms in per-fly format (one unit per fly). "
        "Required for overlay plotting with --stats and per-bin CI."
    ),
)
g.add_argument(
    "--reward-count-normalize",
    action="store_true",
    help="Normalize reward-count histograms so the y-axis shows proportion of flies per bin.",
)
g.add_argument(
    "--reward-count-pool-trainings",
    action="store_true",
    help="Pool reward counts across trainings into a single histogram instead of one panel per training.",
)
g.add_argument(
    "--reward-count-trainings",
    type=parse_training_selector,
    default=None,
    help='Subset of trainings to plot (1-based). Examples: "1", "1,3", "2-4", "1,3-5". Ignored if --reward-count-pool-trainings is set.',
)
g.add_argument(
    "--reward-count-top-sli",
    action="store_true",
    help=(
        "Restrict reward-count histograms to flies in the top SLI fraction "
        "(see --best-worst-sli, --best-worst-fraction, and --best-worst-trn)."
    ),
)
g.add_argument(
    "--reward-count-sli-group",
    type=str,
    choices=("top", "bottom"),
    default=None,
    help=(
        "Restrict reward-count histograms/export to a selected SLI subset: "
        "'top' or 'bottom'. Uses the SLI selection configured by "
        "--best-worst-sli together with --best-worst-fraction and/or the side-specific "
        "flags --top-sli-fraction and --bottom-sli-fraction."
    ),
)
g.add_argument(
    "--reward-count-ymax",
    type=float,
    default=None,
    help="Set a fixed maximum for the y-axis in reward-count histograms.",
)
g.add_argument(
    "--reward-count-total-bars",
    action="store_true",
    help=(
        "Plot bar charts of mean total reward counts per fly, separated by training "
        "(within the included sync-bucket window)."
    ),
)
g.add_argument(
    "--reward-count-total-export",
    type=str,
    default=None,
    help=(
        "Export per-fly total reward counts (one scalar per fly per training) "
        "as a compressed .npz for later overlay plotting + t-tests across groups."
    ),
)
g.add_argument(
    "--reward-count-total-pool-trainings",
    action="store_true",
    help="Pool reward counts across trainings into a single bar instead of one bar per training.",
)
g.add_argument(
    "--reward-count-total-trainings",
    type=parse_training_selector,
    default=None,
    help='Subset of trainings to include (1-based). Examples: "1", "1,3", "2-4". Ignored if pooled.',
)
g.add_argument(
    "--reward-count-total-top-sli",
    action="store_true",
    help=(
        "Restrict reward-count totals to flies in the top SLI fraction "
        "(see --best-worst-sli, --best-worst-fraction, and --best-worst-trn)."
    ),
)
g.add_argument(
    "--reward-count-total-sli-group",
    type=str,
    choices=("top", "bottom"),
    default=None,
    help=(
        "Restrict reward-count totals/export to a selected SLI subset: "
        "'top' or 'bottom'. Uses the SLI selection configured by "
        "--best-worst-sli together with --best-worst-fraction and/or the side-specific "
        "flags --top-sli-fraction and --bottom-sli-fraction."
    ),
)
g.add_argument(
    "--reward-count-total-ci",
    action="store_true",
    help="If set, compute a mean CI across flies (stored in export; optionally shown on plot).",
)
g.add_argument(
    "--reward-count-total-ci-conf",
    type=float,
    default=0.95,
    help="Confidence level for mean CI across flies (default: 0.95).",
)
g.add_argument(
    "--reward-count-total-ymax",
    type=float,
    default=None,
    help="Set a fixed maximum for the y-axis in reward-count total bar charts.",
)
g.add_argument(
    "--reward-count-total-show-points",
    action="store_true",
    help="Overlay per-fly points on the bars (useful sanity check; not required for export).",
)
g.add_argument(
    "--rpd-total-bars",
    action="store_true",
    help=(
        "Plot rewards per distance traveled as one pooled-window scalar per "
        "experimental fly/training."
    ),
)
g.add_argument(
    "--rpd-total-export",
    type=str,
    default=None,
    help=(
        "Export pooled-window rewards per distance traveled "
        "(one scalar per experimental fly per training) as a compressed .npz "
        "for overlay plotting + stats."
    ),
)
g.add_argument(
    "--rpd-total-trainings",
    type=parse_training_selector,
    default=(2,),
    help=(
        'Subset of trainings to include (1-based). Examples: "1", "1,3", '
        '"2-4". Default: 2.'
    ),
)
g.add_argument(
    "--rpd-total-skip-first-sync-buckets",
    type=int,
    default=1,
    help=(
        "Skip the first N sync buckets within each training before pooling "
        "rewards and distance (default: 1, yielding sync bucket 2 as the start)."
    ),
)
g.add_argument(
    "--rpd-total-keep-first-sync-buckets",
    type=int,
    default=4,
    help=(
        "Keep only the first N sync buckets after skipping. Default: 4, so with "
        "the default skip this pools sync buckets 2-5."
    ),
)
g.add_argument(
    "--rpd-total-sli-group",
    type=str,
    choices=("top", "bottom"),
    default=None,
    help=(
        "Restrict pooled-window rewards-per-distance export/plot to a selected "
        "SLI subset: 'top' or 'bottom'. Uses the SLI selection configured by "
        "--best-worst-sli with --top-sli-fraction/--bottom-sli-fraction."
    ),
)
g.add_argument(
    "--rpd-total-value-mode",
    type=str,
    choices=("exp", "exp_minus_yok"),
    default="exp",
    help=(
        "Choose the pooled-window RPD scalar to export/plot: experimental fly "
        "only ('exp') or experimental minus yoked-control fly ('exp_minus_yok')."
    ),
)
g.add_argument(
    "--rpd-total-ci",
    action="store_true",
    help="If set, compute a mean CI across flies (stored in export; optionally shown on plot).",
)
g.add_argument(
    "--rpd-total-ci-conf",
    type=float,
    default=0.95,
    help="Confidence level for mean CI across flies (default: 0.95).",
)
g.add_argument(
    "--rpd-total-ymax",
    type=float,
    default=None,
    help="Set a fixed maximum for the y-axis in pooled-window RPD bar charts.",
)
g.add_argument(
    "--rpd-total-show-points",
    action="store_true",
    help="Overlay per-fly points on the bars (useful sanity check; not required for export).",
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-bars",
    action="store_true",
    help=(
        "Plot bar charts of mean wall-contact event counts per between-reward interval, "
        "aggregated to one mean value per fly and separated by training."
    ),
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-export",
    type=str,
    default=None,
    help=(
        "Export per-fly mean wall-contact counts per reward interval "
        "(one scalar per fly per training) as a compressed .npz for later overlay plotting + stats."
    ),
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-episodes-csv",
    type=str,
    default=None,
    help=(
        "Write one provenance row per between-reward interval in the selected "
        "training/sync-bucket window, including wall-contact status and the "
        "per-fly pooled contactless fraction."
    ),
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-pool-trainings",
    action="store_true",
    help="Pool wall-contact interval means across trainings into a single bar instead of one bar per training.",
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-trainings",
    type=parse_training_selector,
    default=None,
    help='Subset of trainings to include (1-based). Examples: "1", "1,3", "2-4". Ignored if pooled.',
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-metric",
    choices=(
        "mean_contacts",
        "contactless_fraction",
        "wall_contact_trajectory_length",
    ),
    default="mean_contacts",
    help=(
        "Per-fly metric to compute across pooled between-reward intervals in the "
        "selected training/sync-bucket window. 'mean_contacts' reports the mean "
        "wall-contact event count; 'contactless_fraction' reports the fraction "
        "of intervals containing no wall-contact event; "
        "'wall_contact_trajectory_length' reports mean full trajectory length in "
        "mm for intervals containing wall contact. Default: %(default)s."
    ),
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-top-sli",
    action="store_true",
    help=(
        "Restrict wall-contact interval means to flies in the top SLI fraction "
        "(see --best-worst-sli, --best-worst-fraction, and --best-worst-trn)."
    ),
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-sli-group",
    type=str,
    choices=("top", "bottom"),
    default=None,
    help=(
        "Restrict wall-contact interval means/export to a selected SLI subset: "
        "'top' or 'bottom'. Uses the SLI selection configured by "
        "--best-worst-sli together with --best-worst-fraction and/or the side-specific "
        "flags --top-sli-fraction and --bottom-sli-fraction."
    ),
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-ci",
    action="store_true",
    help="If set, compute a mean CI across flies (stored in export; optionally shown on plot).",
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-ci-conf",
    type=float,
    default=0.95,
    help="Confidence level for mean CI across flies (default: 0.95).",
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-ymax",
    type=float,
    default=None,
    help="Set a fixed maximum for the y-axis in wall-contact interval total bar charts.",
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-show-points",
    action="store_true",
    help="Overlay per-fly points on the bars (useful sanity check; not required for export).",
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-import-npz",
    action="append",
    default=None,
    help=(
        "Load cached scalar-bar NPZ export(s) instead of computing from raw data, "
        "and plot a grouped overlay. Repeatable. Format: LABEL:PATH."
    ),
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-import-out",
    type=str,
    default=None,
    help=(
        "Output image path when using "
        "--wall-contacts-per-reward-interval-total-import-npz. "
        "Default: same as the normal plot output file."
    ),
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-stats",
    action="store_true",
    help=(
        "Calculate and display one-way ANOVA across groups for cached "
        "wall-contact scalar-bar overlays, with post-hoc pairwise tests."
    ),
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-stats-paired",
    action="store_true",
    help=(
        "Use paired tests for cached wall-contact scalar-bar overlays when "
        "unit IDs overlap across groups."
    ),
)
g.add_argument(
    "--wall-contacts-per-reward-interval-total-stats-alpha",
    type=float,
    default=0.05,
    help="Alpha to use for statistical tests in cached wall-contact scalar-bar overlays.",
)
# -------------------------------------------------------------------------
# Mean return-leg (tail) distance traveled between rewards (scalar bars)
# -------------------------------------------------------------------------
g.add_argument(
    "--btw-rwd-return-leg-dist",
    action="store_true",
    help=(
        "Compute/plot mean return-leg (max→end, aka tail) distance traveled between rewards "
        "as per-training scalar bars (within the included sync-bucket window)."
    ),
)
g.add_argument(
    "--btw-rwd-return-leg-dist-export",
    type=str,
    default=None,
    help=(
        "Export per-fly mean return-leg distance traveled between rewards "
        "(one scalar per fly per training) as a compressed .npz for overlay plotting + stats."
    ),
)
g.add_argument(
    "--btw-rwd-return-leg-dist-pool-trainings",
    action="store_true",
    help="Pool return-leg distances across trainings into a single bar instead of one bar per training.",
)
g.add_argument(
    "--btw-rwd-return-leg-dist-trainings",
    type=parse_training_selector,
    default=None,
    help='Subset of trainings to include (1-based). Examples: "1", "1,3", "2-4". Ignored if pooled.',
)
g.add_argument(
    "--btw-rwd-return-leg-dist-top-sli",
    action="store_true",
    help=(
        "Restrict return-leg distance metric to flies in the top SLI fraction "
        "(see --best-worst-sli, --best-worst-fraction, and --best-worst-trn)."
    ),
)


# --- sync-bucket windowing (mirrors other modules) ---
g.add_argument(
    "--btw-rwd-return-leg-dist-skip-first-sync-buckets",
    type=int,
    default=0,
    help="Skip the first N sync buckets within each training before computing return-leg distances (default: 0).",
)
g.add_argument(
    "--btw-rwd-return-leg-dist-keep-first-sync-buckets",
    type=int,
    default=0,
    help=(
        "Keep only the first N sync buckets within each training (after any skips). "
        "0 means keep all remaining buckets (default: 0)."
    ),
)

# --- frame inclusion options (mapped to shared generic names via sentinel block) ---
g.add_argument(
    "--btw-rwd-return-leg-dist-exclude-nonwalking-frames",
    action="store_true",
    help=(
        "Exclude non-walking frames when computing distance traveled within each between-reward segment. "
        "Uses the standard non-walk mask infrastructure."
    ),
)
g.add_argument(
    "--btw-rwd-return-leg-dist-min-walk-frames",
    type=int,
    default=2,
    help=(
        "Minimum number of walking frames required to keep a segment's distance estimate "
        "(after excluding non-walking frames). Default: 2."
    ),
)

# --- plot/export cosmetics (scalar bars base) ---
g.add_argument(
    "--btw-rwd-return-leg-dist-ci",
    action="store_true",
    help="If set, compute a mean CI across flies (stored in export; optionally shown on plot).",
)
g.add_argument(
    "--btw-rwd-return-leg-dist-ci-conf",
    type=float,
    default=0.95,
    help="Confidence level for mean CI across flies (default: 0.95).",
)
g.add_argument(
    "--btw-rwd-return-leg-dist-ymax",
    type=float,
    default=None,
    help="Set a fixed maximum for the y-axis in return-leg distance scalar bar charts.",
)
g.add_argument(
    "--btw-rwd-return-leg-dist-show-points",
    action="store_true",
    help="Overlay per-fly points on the bars (useful sanity check; not required for export).",
)

g.add_argument(
    "--btw-rwd-hexbin",
    action="store_true",
    help="Plot between-reward density: max distance from reward vs total/return path length.",
)
g.add_argument(
    "--btw-rwd-hexbin-training", type=int, default=1, help="Training to plot (1-based)."
)
g.add_argument(
    "--btw-rwd-hexbin-x-mode", choices=["Ltotal", "Lreturn"], default="Ltotal"
)
g.add_argument(
    "--btw-rwd-hexbin-out", default=None, help="Output image path (png by default)."
)
g.add_argument("--btw-rwd-hexbin-npz", default=None, help="Optional output .npz path.")

g.add_argument("--btw-rwd-hexbin-gridside", type=int, default=45)
g.add_argument("--btw-rwd-hexbin-mincnt", type=int, default=1)

g.add_argument(
    "--btw-rwd-hexbin-no-log1p-x",
    dest="btw_rwd_hexbin_log1p_x",
    action="store_false",
    default=True,
)
g.add_argument(
    "--btw-rwd-hexbin-log1p-y",
    dest="btw_rwd_hexbin_log1p_y",
    action="store_true",
    default=False,
)

g.add_argument(
    "--btw-rwd-hexbin-no-reward-exclusion-mask",
    dest="btw_rwd_hexbin_use_reward_exclusion_mask",
    action="store_false",
    default=True,
)

g.add_argument(
    "--btw-rwd-hexbin-drop-per-unit",
    dest="btw_rwd_hexbin_keep_per_unit",
    action="store_false",
    default=True,
)
g.add_argument(
    "--btw-rwd-hexbin-no-normalize-per-fly",
    dest="btw_rwd_hexbin_normalize_per_fly",
    action="store_false",
    default=True,
)
g.add_argument(
    "--btw-rwd-hexbin-cbar-max",
    type=float,
    default=None,
    help="Optional max for colorbar scale (mean per-fly density). If set, fixes the scale across plots.",
)

# Optional text overrides
g.add_argument("--btw-rwd-hexbin-title", default=None)
g.add_argument("--btw-rwd-hexbin-xlabel", default=None)
g.add_argument("--btw-rwd-hexbin-ylabel", default=None)

g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav",
    action="store_true",
    help=(
        "Plot distance-traveled-binned mean max distance from reward (Dmax) "
        "for between-reward segments."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-trn",
    type=int,
    default=2,
    help="Training to analyze (1-based; default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-x-mode",
    choices=["Ltotal", "Lreturn"],
    default="Ltotal",
    help="X-axis metric for binning (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-xbin",
    type=float,
    default=50.0,
    help="X-bin width in mm (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-xbin-log",
    type=float,
    default=1.0,
    help=(
        "X-bin width in log1p-space (default: %(default)s). "
        "Only used when --btw-rwd-conditioned-dmax-vs-disttrav-log1p-x is set."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-xmin",
    type=float,
    default=0.0,
    help="Min x for bins in mm (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-xmax",
    type=float,
    default=1600.0,
    help="Max x for bins in mm (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-ycap-mm",
    type=float,
    default=None,
    help=(
        "Optional cap on Dmax in linear mm. If set, points with Dmax above this "
        "are dropped before binning (for HTL, 33 is a good setting)."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-log1p-x",
    dest="btw_rwd_conditioned_dmax_vs_disttrav_log1p_x",
    action="store_true",
    default=False,
    help="Use log1p transform for x before binning/plotting.",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-log1p-y",
    dest="btw_rwd_conditioned_dmax_vs_disttrav_log1p_y",
    action="store_true",
    default=False,
    help="Use log1p tranform for y (Dmax) before binning/plotting.",
)

g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-ci-conf",
    type=float,
    default=0.95,
    help="Confidence level for per-bin CI (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-ymax",
    type=float,
    default=None,
    help="Optional plot y-axis max (in plot-space units).",
)

g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-use-reward-exclusion-mask",
    dest="btw_rwd_conditioned_dmax_vs_disttrav_use_reward_exclusion_mask",
    action="store_true",
    default=False,
    help="Exclude frames inside the reward circle when computing segment metrics.",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-exclude-wall-contact",
    action="store_true",
    default=False,
    help="Exclude segments that include wall contact.",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-exclude-nonwalking-frames",
    action="store_true",
    default=False,
    help="Exclude frames below walking speed threshold (affects segment metrics).",
)

g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-min-walk-frames",
    type=int,
    default=2,
    help="Minimum number of walking frames required for a segment to be included.",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-min-meddist-mm",
    type=float,
    default=0.0,
    help="Optional per-segment minimum median distance-from-reward (mm).",
)

g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-export-npz",
    default=None,
    help="Optional output .npz path (cached result).",
)

# Optional overlay import (repeatable)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-import-npz",
    action="append",
    default=None,
    help="Repeatable: LABEL:PATH to cached NPZ results to overlay (skips computation).",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-stats",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Annotate per-bin independent-group comparisons using Welch/Games-Howell "
        "(default: enabled)."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-stats-alpha",
    type=float,
    default=0.05,
    help="Alpha for --btw-rwd-conditioned-dmax-vs-disttrav-stats (default: %(default)s).",
)
g.add_argument(
    "--btw-rwd-conditioned-dmax-vs-disttrav-import-out",
    default=None,
    help="Output image for overlay plot from imported NPZs.",
)

g.add_argument(
    "--btw-rwd-com-mag-hist",
    action="store_true",
    help=(
        "Plot histograms of per-between-reward-segment COM magnitude (mm), "
        "pooled across experimental flies and separated by training."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-per-fly",
    action="store_true",
    help=(
        "Compute between-reward COM-magnitude histograms per fly first, then average "
        "across flies (prevents overweighting flies/videos with many segments)."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-min-segs-per-fly",
    type=int,
    default=10,
    help=(
        "When using --btw-rwd-com-mag-per-fly, exclude any fly/unit with fewer than "
        "this many between-reward COM segments in the selected window (default: %(default)s)."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-ci",
    action="store_true",
    help=(
        "When using --btw-rwd-com-mag-per-fly, draw per-bin confidence intervals "
        "across flies."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-ci-conf",
    type=float,
    default=0.95,
    help=(
        "Confidence level for --btw-rwd-com-mag-ci (default: %(default)s). "
        "Only used with --btw-rwd-com-mag-per-fly."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-export-hist",
    type=str,
    default=None,
    help=(
        "Export binned histogram data (counts + bin edges) for between-reward COM magnitudes "
        "as a compressed .npz file. Intended for later overlay plotting across groups."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-nbins",
    type=int,
    default=30,
    help=(
        "Number of bins to use in the between-reward COM-magnitude histograms. "
        "Default: 30."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-bin-edges",
    type=str,
    default=None,
    help=(
        "Explicit comma-separated bin edges for between-reward COM-magnitude histograms "
        '(e.g., "0,1,2,3,5,8,12,20,30,50"). '
        "If provided, overrides --btw-rwd-com-mag-nbins/--btw-rwd-com-mag-max for bin construction."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-max",
    type=float,
    default=None,
    help=(
        "Maximum COM magnitude (mm) to include in the between-reward COM-magnitude "
        "histograms. Values beyond this are discarded for plotting. "
        "By default, the full range is shown."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-normalize",
    action="store_true",
    help=(
        "Normalize between-reward COM-magnitude histograms so the y-axis shows "
        "the proportion of segments per bin instead of raw counts."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-pool-trainings",
    action="store_true",
    help=(
        "Pool between-reward COM magnitudes across all trainings into a single "
        "histogram instead of plotting one panel per training."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-trainings",
    type=parse_training_selector,
    default=None,
    help='Subset of trainings to plot (1-based). Examples: "1", "1,3", "2-4", "1,3-5". Ignored if --btw-rwd-com-mag-pool-trainings is set.',
)
g.add_argument(
    "--btw-rwd-com-mag-top-sli",
    action="store_true",
    help=(
        "When plotting between-reward COM-magnitude histograms, restrict to flies "
        "in the top SLI fraction (see --best-worst-sli, --best-worst-fraction, "
        "and --best-worst-trn). By default, all flies are included."
    ),
)
g.add_argument(
    "--btw-rwd-com-mag-ymax",
    type=float,
    default=None,
    help=(
        "Set a fixed maximum for the y-axis in between-reward COM-magnitude "
        "histograms. By default, matplotlib chooses the y-axis scale."
    ),
)
g.add_argument(
    "--btw-rwd-com-exclude-reward-endpoints",
    action="store_true",
    help=(
        "When computing per-between-reward-segment COM (and segment distance stats), "
        "exclude both reward endpoint frames, using frames strictly between rewards "
        "(i.e., use [on[i]+1 : on[i+1]-1) instead of [on[i] : on[i+1])). "
        "This enforces symmetric endpoint handling and avoids overweighting reward-proximal frames."
    ),
)
g.add_argument(
    "--btw-rwd-shortest-tail",
    action="store_true",
    help=(
        "Compute a per-training 'best-case' between-reward efficiency metric: "
        "for each fly and training, take the shortest-tail of between-reward "
        "segment lengths (default: shortest 5%% with k>=3), average within that tail, "
        "then aggregate across flies. Stores results on each VideoAnalysis instance."
    ),
)
g.add_argument(
    "--btw-rwd-shortest-tail-q",
    type=float,
    default=0.05,
    help=(
        "Tail fraction for --btw-rwd-shortest-tail. For each fly/training, compute the "
        "mean of the shortest max(k_floor, ceil(q*n)) between-reward segments. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--btw-rwd-shortest-tail-n-min",
    type=int,
    default=15,
    help=(
        "Minimum number of between-reward segments required per fly/training to compute "
        "the shortest-tail mean. If fewer, that fly/training contributes NaN. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--btw-rwd-shortest-tail-k-floor",
    type=int,
    default=3,
    help=(
        "Minimum number of segments included in the shortest-tail mean, even if q*n is smaller. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--btw-rwd-shortest-tail-trainings",
    type=parse_training_selector,
    default=None,
    help=(
        "Subset of trainings to compute for --btw-rwd-shortest-tail (1-based). "
        'Examples: "1", "1,3", "2-4", "1,3-5". Default: all trainings.'
    ),
)
g.add_argument(
    "--btw-rwd-shortest-tail-export-npz",
    type=str,
    default=None,
    help=(
        "Export per-training shortest-tail between-reward distance summaries as a compressed .npz "
        "file for later overlay plotting across groups."
    ),
)
g.add_argument(
    "--btw-rwd-shortest-tail-export-debug",
    action="store_true",
    help="Verbose debug prints for --btw-rwd-shortest-tail-export-npz.",
)

# ---- Shortest-tail explainability export (example interval plots) -------------

g.add_argument(
    "--btw-rwd-shortest-tail-examples",
    action="store_true",
    help=(
        "If set, export example between-reward intervals that *contributed* to the "
        "--btw-rwd-shortest-tail metric, using EventChainPlotter.plot_between_reward_interval. "
        "Requires --btw-rwd-shortest-tail (so examples exist to export)."
    ),
)

g.add_argument(
    "--btw-rwd-shortest-tail-examples-trainings",
    type=parse_training_selector,
    default=None,
    help=(
        "Subset of trainings to export example interval plots for (1-based). "
        'Examples: "1", "1,3", "2-4", "1,3-5". Default: all trainings computed.'
    ),
)

g.add_argument(
    "--btw-rwd-shortest-tail-examples-flies",
    type=int,
    action="append",
    default=None,
    help=(
        "Repeatable. Export examples for these fly ids (exact fly indices used by VideoAnalysis). "
        "If omitted, a subset is auto-selected per training (see --btw-rwd-shortest-tail-examples-topk "
        "and --btw-rwd-shortest-tail-examples-pick)."
    ),
)

g.add_argument(
    "--btw-rwd-shortest-tail-examples-topk",
    type=int,
    default=6,
    help=(
        "If --btw-rwd-shortest-tail-examples-flies is not provided, export examples for up to "
        "this many auto-selected flies per training. Default: %(default)s."
    ),
)

g.add_argument(
    "--btw-rwd-shortest-tail-examples-num",
    type=int,
    default=6,
    help=(
        "Number of shortest-tail intervals to plot per fly (per training). "
        "Default: %(default)s."
    ),
)

g.add_argument(
    "--btw-rwd-shortest-tail-examples-pad",
    type=int,
    default=5,
    help=(
        "Frame padding on each side of a selected between-reward interval when plotting examples. "
        "Default: %(default)s."
    ),
)

g.add_argument(
    "--btw-rwd-shortest-tail-examples-zoom",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Whether to zoom example plots around the reward circle. "
        "Default: %(default)s. Use --no-btw-rwd-shortest-tail-examples-zoom to disable."
    ),
)

g.add_argument(
    "--btw-rwd-shortest-tail-examples-zoom-radius-mm",
    type=float,
    default=None,
    help=(
        "If provided, zoom window radius (mm) for example plots. If omitted, the plotting "
        "method uses its default zoom radius multiplier on the reward radius."
    ),
)

g.add_argument(
    "--btw-rwd-shortest-tail-examples-outdir",
    type=str,
    default=None,
    help=(
        "Output directory for exported example interval plots. If omitted, defaults to "
        "'imgs/between_rewards/shortest_tail_examples/'."
    ),
)

g.add_argument(
    "--btw-rwd-shortest-tail-examples-pick",
    type=str,
    choices=("largest_delta", "random"),
    default="largest_delta",
    help=(
        "Auto-selection strategy for example export when --btw-rwd-shortest-tail-examples-flies "
        "is not provided. 'largest_delta' picks flies with largest deviation from the training mean; "
        "'random' picks a random subset (seeded). Default: %(default)s."
    ),
)


g.add_argument(
    "--btw-rwd-conditioned-com",
    action="store_true",
    help=(
        "Plot between-reward COM magnitude as a function of "
        "distance-from-reward (binned by per-segment median or max distance)."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-trn",
    type=int,
    default=2,
    help=(
        "Which training to analyze for --btw-rwd-conditioned-com (1-based). "
        "Default: %(default)s (Training 2)."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-skip-first-sync-buckets",
    type=int,
    default=0,
    help=(
        "Exclude the first K sync buckets of the selected training from the distance-binned COM analysis. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-use-reward-exclusion-mask",
    action="store_true",
    help=(
        "Use VideoAnalysis.reward_exclusion_mask to mark some sync buckets incomplete in the distance-binned COM analysis. "
        "If not set, all included buckets are treated as complete."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-cond",
    choices=("median", "max"),
    default="median",
    help=(
        "Distance statistic for distance-from-reward binning. "
        "'median' uses per-segment median distance; 'max' uses per-segment max distance. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-xbin",
    type=float,
    default=2.0,
    help="Bin width (mm) for distance-from-reward binning axis. Default: %(default)s.",
)
g.add_argument(
    "--btw-rwd-conditioned-com-xmin",
    type=float,
    default=0.0,
    help="Minimum x (mm) for distance bins. Default: %(default)s.",
)
g.add_argument(
    "--btw-rwd-conditioned-com-xmax",
    type=float,
    default=33.0,
    help="Maximum x (mm) for distance bins. Default: %(default)s.",
)
g.add_argument(
    "--btw-rwd-conditioned-com-overlay-title",
    action="store_true",
    help="Overlay plots only: include a title at the top of the plot (off by default).",
)
g.add_argument(
    "--btw-rwd-conditioned-com-overlay-bin-spacing",
    type=float,
    default=1.12,
    help=(
        "Overlay plots only: multiply spacing between distance bins by this factor. "
        "1.0 = unchanged; >1 increases whitespace between bin groups."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-overlay-max-width-scale",
    type=float,
    default=2.5,
    help=(
        "Overlay plots only: clamp the automatic figure-width scaling applied when "
        "--btw-rwd-conditioned-com-overlay-bin-spacing > 1. "
        "This prevents extremely wide figures if bin spacing is set very large."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-ci-conf",
    type=float,
    default=0.95,
    help="Confidence level for distance-binned COM error bars. Default: %(default)s.",
)
g.add_argument(
    "--btw-rwd-conditioned-com-ymax",
    type=float,
    default=None,
    help="Optional fixed y-axis max for distance-binned COM plot.",
)
g.add_argument(
    "--btw-rwd-conditioned-com-top-sli",
    action="store_true",
    help=(
        "Restrict distance-binned COM analysis to flies in the top SLI fraction "
        "(see --best-worst-sli, --best-worst-fraction, --best-worst-trn)."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-stats",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Calculate and display Welch/Games-Howell comparisons across groups for "
        "distance-binned COM plots (default: enabled)."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-stats-alpha",
    type=float,
    default=0.05,
    help="Alpha to use for statistical tests in distance-binned COM plots.",
)
g.add_argument(
    "--btw-rwd-conditioned-com-exclude-nonwalking-frames",
    action="store_true",
    help=(
        "Framewise exclusion: within each between-reward segment, exclude frames where "
        "Trajectory.walking is False before computing segment COM magnitude and distance stats."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-min-walk-frames",
    type=int,
    default=2,
    help=(
        "When --btw-rwd-conditioned-com-exclude-nonwalking-frames is set, require at least "
        "this many walking frames in a segment after masking; otherwise drop the segment. "
        "Default: %(default)s."
    ),
)

# ---- caching/export for distance-binned COM ----
g.add_argument(
    "--btw-rwd-conditioned-com-export-npz",
    type=str,
    default=None,
    help=(
        "Save a cached NPZ of the distance-binned between-reward COM result. "
        "This only applies when computing from raw data (i.e., without --btw-rwd-conditioned-com-import-npz)."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-import-npz",
    type=str,
    action="append",
    default=None,
    help=(
        "Load cached NPZ result(s) instead of computing from raw data, and plot an overlay. "
        "Repeatable. Format: LABEL:PATH (e.g., 'regular_flat:out/regular_flat.npz')."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-import-out",
    type=str,
    default=None,
    help=(
        "Output image path when using --btw-rwd-conditioned-com-import-npz. "
        "Default: same as the normal plot output file."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-walk-stats-out",
    type=str,
    default=None,
    help=(
        "Optional TSV debug export: per-distance-bin walking proportion (mean over flies, with CI), "
        "computed from Trajectory.walking over each between-reward segment's frames."
    ),
)

# ---- debug exports: identify top fly-units + top segments per bin ----
g.add_argument(
    "--btw-rwd-conditioned-com-top-fly-units-out",
    type=str,
    default=None,
    help=(
        "Optional TSV debug export: for each distance bin, list the fly-units with the "
        "largest per-fly mean COM magnitudes contributing to that bin. "
        "Columns include video_id (basename), fly_idx, role_idx, fly_role, bin, mean_com_mm, n_segments."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-top-fly-units-k",
    type=int,
    default=5,
    help="How many fly-units to list per bin in --btw-rwd-conditioned-com-top-fly-units-out. Default: %(default)s.",
)

g.add_argument(
    "--btw-rwd-conditioned-com-top-segs-out",
    type=str,
    default=None,
    help=(
        "Optional TSV debug export: for each distance bin, list the highest-COM segments "
        "(global across all fly-units) that landed in that bin. "
        "Includes video_id (basename), fly_idx, role_idx, fly_role, frame range s:e, and segment stats."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-com-top-segs-k",
    type=int,
    default=25,
    help="How many segments to list per bin in --btw-rwd-conditioned-com-top-segs-out. Default: %(default)s.",
)


# ---- Distance-binned between-reward distance traveled ----
g.add_argument(
    "--btw-rwd-conditioned-disttrav",
    action="store_true",
    help=(
        "Plot between-reward distance traveled as a function of max distance-from-reward "
        "(binned). Produces two plots: total segment distance and tail distance (max→end)."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-trn",
    type=int,
    default=2,
    help=(
        "Which training to analyze for --btw-rwd-conditioned-disttrav (1-based). "
        "Default: %(default)s (Training 2)."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-skip-first-sync-buckets",
    type=int,
    default=0,
    help=(
        "Exclude the first K sync buckets of the selected training from the distance-traveled analysis. "
        "Default: %(default)s."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-keep-first-sync-buckets",
    type=int,
    default=0,
    help=(
        "Cap this analysis to the first K sync buckets (after skipping), "
        "for between-reward conditioned dist-traveled plots. 0 means no cap."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-use-reward-exclusion-mask",
    action="store_true",
    help=(
        "Use VideoAnalysis.reward_exclusion_mask to mark some sync buckets incomplete in the distance-traveled analysis. "
        "If not set, all included buckets are treated as complete."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-exclude-wall-contact",
    action="store_true",
    help=(
        "Exclude wall-contact-contaminated between-reward segments from "
        "--btw-rwd-conditioned-disttrav. "
        "This is an analysis-specific alias for the older "
        "--com-exclude-wall-contact behavior."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-xbin",
    type=float,
    default=2.0,
    help="Bin width (mm) for max-distance-from-reward axis. Default: %(default)s.",
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-xmin",
    type=float,
    default=0.0,
    help="Minimum x (mm) for distance bins. Default: %(default)s.",
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-xmax",
    type=float,
    default=20.0,
    help="Maximum x (mm) for distance bins. Default: %(default)s.",
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-bin-edges",
    type=str,
    default=None,
    help=(
        "Explicit comma-separated bin edges for the max-distance-from-reward axis "
        "used by --btw-rwd-conditioned-disttrav. "
        "If provided, overrides --btw-rwd-conditioned-disttrav-xbin/"
        "--btw-rwd-conditioned-disttrav-xmin/"
        "--btw-rwd-conditioned-disttrav-xmax."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-ci-conf",
    type=float,
    default=0.95,
    help="Confidence level for distance-traveled error bars. Default: %(default)s.",
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-ymax",
    type=float,
    default=None,
    help="Optional fixed y-axis max for distance-traveled plots.",
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-xlabel",
    type=str,
    default=None,
    help="Optional x-axis label override for between-reward conditioned distance-traveled plots.",
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-ylabel",
    type=str,
    default=None,
    help="Optional y-axis label override for between-reward conditioned distance-traveled plots.",
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-show-swarm",
    action="store_true",
    help=(
        "Overlay per-fly points on --btw-rwd-conditioned-disttrav plots so the "
        "distribution within each max-distance bin is visible."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-top-sli",
    action="store_true",
    help=(
        "Restrict distance-traveled analysis to flies in the top SLI fraction "
        "(see --best-worst-sli, --best-worst-fraction, --best-worst-trn). "
        "Legacy shortcut for selecting the 'top' group; for top or bottom "
        "selection use --btw-rwd-conditioned-disttrav-sli-group."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-sli-group",
    type=str,
    choices=("top", "bottom"),
    default=None,
    help=(
        "Restrict distance-traveled analysis/export to a selected SLI subset: "
        "'top' or 'bottom'. Uses the SLI selection configured by "
        "--best-worst-sli together with --best-worst-fraction and/or the side-specific "
        "flags --top-sli-fraction and --bottom-sli-fraction."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-stats",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Calculate and display Welch/Games-Howell comparisons across groups for "
        "distance-traveled plots (default: enabled)."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-stats-paired",
    action="store_true",
    help="Use paired tests for post-hoc comparisons when unit IDs overlap across groups.",
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-stats-alpha",
    type=float,
    default=0.05,
    help="Alpha to use for statistical tests in distance-traveled plots.",
)

# ---- walking exclusion knobs (mapped to generic opts in call site) ----
g.add_argument(
    "--btw-rwd-conditioned-disttrav-exclude-nonwalking-frames",
    action="store_true",
    help=(
        "Framewise exclusion: within each between-reward segment, exclude frames where "
        "Trajectory.walking is False before computing max-distance frame and distance traveled."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-min-walk-frames",
    type=int,
    default=2,
    help=(
        "When --btw-rwd-conditioned-disttrav-exclude-nonwalking-frames is set, require at least "
        "this many kept (walking+finite) frames in a segment; otherwise drop the segment. "
        "Default: %(default)s."
    ),
)

# ---- caching/export for distance-binned disttrav ----
g.add_argument(
    "--btw-rwd-conditioned-disttrav-export-npz",
    type=str,
    default=None,
    help=(
        "Save a cached NPZ of the distance-binned between-reward distance-traveled result. "
        "Only applies when computing from raw data (i.e., without import mode)."
    ),
)

# ---- cached import + overlay for distance-binned disttrav ----
g.add_argument(
    "--btw-rwd-conditioned-disttrav-import-npz",
    type=str,
    action="append",
    default=None,
    help=(
        "Load cached NPZ result(s) instead of computing from raw data, and plot an overlay. "
        "Repeatable. Format: LABEL:PATH (e.g., 'regular_flat:exports/regular_flat.npz')."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-import-out",
    type=str,
    default=None,
    help=(
        "Output image base path when using --btw-rwd-conditioned-disttrav-import-npz. "
        "If omitted, defaults to the normal plot output base."
    ),
)

# ---- debug exports for distance-binned disttrav ----
g.add_argument(
    "--btw-rwd-conditioned-disttrav-quantiles-out",
    type=str,
    default=None,
    help=(
        "Optional TSV debug export: per-bin quantiles across fly-units (q25/median/q75/q90/q95) "
        "for both total and max→end distance traveled."
    ),
)

g.add_argument(
    "--btw-rwd-conditioned-disttrav-segs-out",
    type=str,
    default=None,
    help=(
        "Optional TSV debug export: top-K and random-K segment examples per x-bin, including "
        "video_id, s:e, max_d_i, dt_total, dt_tail, etc., for lookup in the annotated player."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-segs-plot-dir",
    type=str,
    default=None,
    help=(
        "Optional debug export: write sampled between-reward trajectory images for "
        "--btw-rwd-conditioned-disttrav, organized into directories by max-distance bin."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-segs-plot-zoom",
    action="store_true",
    help=(
        "When writing sampled segment images for --btw-rwd-conditioned-disttrav, "
        "zoom the plotted view around the reward circle."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-segs-plot-zoom-radius-mm",
    type=float,
    default=None,
    help=(
        "Optional zoom radius in mm for --btw-rwd-conditioned-disttrav-segs-plot-zoom. "
        "If omitted, EventChainPlotter uses its default reward-radius multiplier."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-segs-plot-pad",
    type=int,
    default=5,
    help=(
        "Frame padding on either side of each sampled between-reward interval when "
        "writing debug segment images. Default: %(default)s."
    ),
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-segs-top-k",
    type=int,
    default=10,
    help="How many top segments per bin to export (per metric). Default: %(default)s.",
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-segs-rand-k",
    type=int,
    default=10,
    help="How many random segments per bin to export. Default: %(default)s.",
)
g.add_argument(
    "--btw-rwd-conditioned-disttrav-segs-seed",
    type=int,
    default=0,
    help="RNG seed for random segment sampling. Default: %(default)s.",
)

# ---- Reward return distance (RRD) ----
g.add_argument(
    "--reward-return-distance",
    action="store_true",
    help=(
        "Compute Reward Return Distance (RRD): episodes start when entering a "
        "return circle around the reward and end on reward entry or return exit; "
        "aggregate entry/success counts and success distance stats by sync bucket."
    ),
)
g.add_argument(
    "--rrd-return-delta-mm",
    type=float,
    default=6.0,
    help="Return-circle radius offset from reward circle (mm). Default: %(default)s.",
)
g.add_argument(
    "--rrd-reward-delta-mm",
    type=float,
    default=0.0,
    help="Optional reward-circle radius offset (mm). Default: %(default)s.",
)
g.add_argument(
    "--rrd-min-inside-return-frames",
    type=int,
    default=1,
    help=(
        "Minimum number of consecutive frames the fly must remain inside the return circle "
        "after entry for an episode to be counted. Default: %(default)s."
    ),
)
g.add_argument(
    "--rrd-border-width-mm",
    type=float,
    default=0.1,
    help="Border width for in-circle classification (mm). Default: %(default)s.",
)
g.add_argument(
    "--rrd-exclude-wall-contact",
    action="store_true",
    help=(
        "If set: treat episodes with wall-contact overlap before reward entry as "
        "non-success (success=False, end_reason='dropped_wall'), and exclude them "
        "from success stats."
    ),
)
g.add_argument(
    "--rrd-debug",
    action="store_true",
    help="Print debug summaries and a few example episodes per training/fly.",
)
g.add_argument(
    "--rrd-debug-pause-over-mm",
    type=float,
    default=None,
    help=(
        "In --rrd-debug mode, pause execution when a SUCCESS RRD episode has "
        "distance traveled greater than this cutoff (in mm). "
        "Useful for inspecting anomalously long return paths. "
        "Default: disabled."
    ),
)

g.add_argument(
    "--rrd-debug-pause-mode",
    choices=("input", "pdb"),
    default="input",
    help=(
        "Pause mechanism used when --rrd-debug-pause-over-mm is triggered. "
        "'input' waits for Enter (safe for most runs); "
        "'pdb' drops into the Python debugger. "
        "Note: in non-interactive runs (no stdin), the pause is skipped (prints and continues). "
        "Default: %(default)s."
    ),
)

rrd = p.add_argument_group("Reward Return Distance (RRD) segment plots")

rrd.add_argument(
    "--rrd-seg-plots",
    action="store_true",
    help="Write debug plots of reward-return trajectory segments for a chosen training/bucket.",
)
rrd.add_argument(
    "--rrd-seg-trn",
    type=int,
    default=None,
    help="1-based training index for --rrd-seg-plots.",
)
rrd.add_argument(
    "--rrd-seg-bkt",
    type=int,
    default=None,
    help="1-based sync bucket index for --rrd-seg-plots.",
)
rrd.add_argument(
    "--rrd-seg-num",
    type=int,
    default=1,
    help="Max number of segments to plot per fly (default: 1).",
)
rrd.add_argument(
    "--rrd-seg-seed",
    type=int,
    default=None,
    help="Random seed for choosing segments (default: random).",
)
rrd.add_argument(
    "--rrd-seg-include-failures",
    action="store_true",
    help="Include failure episodes (exit_return/trn_end/dropped_wall) in plotted segments.",
)

rpseg = p.add_argument_group("Fraction-within-radius segment plots")

rpseg.add_argument(
    "--return-prob-seg-plots",
    action="store_true",
    help=(
        "Write debug plots of fraction-within-radius trajectory segments for a "
        "chosen training/bucket."
    ),
)
rpseg.add_argument(
    "--return-prob-seg-trn",
    type=int,
    default=None,
    help="1-based training index for --return-prob-seg-plots.",
)
rpseg.add_argument(
    "--return-prob-seg-bkt",
    type=int,
    default=None,
    help="1-based sync bucket index for --return-prob-seg-plots.",
)
rpseg.add_argument(
    "--return-prob-seg-outer-radius-mm",
    type=float,
    default=None,
    help="Outer-circle radius from reward-circle center (mm) for plotted segments.",
)
rpseg.add_argument(
    "--return-prob-seg-outer-delta-mm",
    type=float,
    default=None,
    help="Deprecated: outer-circle radius offset from reward circle (mm) for plotted segments.",
)
rpseg.add_argument(
    "--return-prob-seg-num",
    type=int,
    default=1,
    help="Max number of segments to plot per fly (default: 1).",
)
rpseg.add_argument(
    "--return-prob-seg-seed",
    type=int,
    default=None,
    help="Random seed for choosing segments (default: random).",
)
rpseg.add_argument(
    "--return-prob-seg-include-failures",
    action="store_true",
    help="Include failure episodes (exit_outer) in plotted segments.",
)

g.add_argument(
    "--btw-rwd-polar",
    action="store_true",
    help=(
        "Plot a polar angular occupancy histogram of fly positions between "
        "consecutive rewards, centered on the reward circle. Data are pooled "
        "across experimental flies."
    ),
)
g.add_argument(
    "--btw-rwd-polar-bins",
    type=int,
    default=36,
    help="Number of angular sectors for --btw-rwd-polar. Default: %(default)s",
)
g.add_argument(
    "--btw-rwd-polar-2d",
    action="store_true",
    help=(
        "Plot a 2D polar occupancy heatmap (theta x radius) instead of the "
        "1D angular histogram. Each angular wedge is subdivided into radial bins, "
        "and magnitude is shown via a color scale."
    ),
)
g.add_argument(
    "--btw-rwd-polar-both",
    action="store_true",
    help=(
        "Generate both the 1D angular histogram and the 2D theta×radius heatmap "
        "in a single run (writes two figures)."
    ),
)
g.add_argument(
    "--btw-rwd-polar-r-bins",
    type=int,
    default=12,
    help=("Number of radial bins for --btw-rwd-polar-2d. Default: %(default)s"),
)
g.add_argument(
    "--btw-rwd-polar-r-max",
    type=float,
    default=None,
    help=(
        "Optional fixed maximum radius (mm) for --btw-rwd-polar-2d binning and axis. "
        "Default: auto (derived from data, e.g. robust percentile)."
    ),
)
g.add_argument(
    "--btw-rwd-polar-2d-normalize",
    choices=("global", "per_theta", "none"),
    default="global",
    help=(
        "Normalization scheme for --btw-rwd-polar-2d. "
        "'global' normalizes counts by total frames (probability mass); "
        "'per_theta' normalizes each angular sector independently; "
        "'none' plots raw counts. Default: %(default)s"
    ),
)
g.add_argument(
    "--btw-rwd-polar-2d-vmax",
    type=float,
    default=None,
    help=(
        "Optional fixed upper limit for the 2D polar heatmap color scale "
        "(useful to keep scales consistent across groups/runs). "
        "Default: auto (max across subplots in this run)."
    ),
)
g.add_argument(
    "--btw-rwd-polar-aggregate",
    choices=("frames", "flies"),
    default="frames",
    help=(
        "Aggregation across flies. "
        "'frames' weights each frame equally (default). "
        "'flies' averages per-fly normalized distributions so each fly has equal weight."
    ),
)
g.add_argument(
    "--btw-rwd-polar-min-frames-per-fly",
    type=int,
    default=0,
    help=(
        "When --btw-rwd-polar-aggregate=flies, require at least this many samples "
        "per (fly, training) after filters (walking/wall) to include that fly."
    ),
)
g.add_argument(
    "--btw-rwd-polar-pool-trainings",
    action="store_true",
    help="Pool between-reward positions across all trainings into a single polar plot.",
)
g.add_argument(
    "--btw-rwd-polar-top-sli",
    action="store_true",
    help=(
        "When plotting --btw-rwd-polar, restrict to flies in the top SLI fraction "
        "(see --best-worst-sli, --best-worst-fraction, and --best-worst-trn). "
        "By default, all flies are included."
    ),
)
g.add_argument(
    "--btw-rwd-polar-rmax",
    type=float,
    default=None,
    help=(
        "Optional fixed maximum radial axis for --btw-rwd-polar (useful to keep "
        "scales consistent across groups). Default: auto."
    ),
)
g.add_argument(
    "--btw-rwd-polar-no-flip-y",
    action="store_true",
    help=(
        "Disable flipping the image Y axis when computing angles. "
        "By default, Y is flipped so angles match an 'up is positive' convention."
    ),
)
g.add_argument(
    "--btw-rwd-polar-exclude-wall-contact",
    action="store_true",
    help=(
        "When computing --btw-rwd-polar, omit frames that fall within detected "
        "wall-contact regions (requires wall-contact analysis; will auto-enable --wall)."
    ),
)
g.add_argument(
    "--btw-rwd-polar-debug",
    action="store_true",
    help="Enable debug outputs for --btw-rwd-polar (writes per-frame angle rows if --btw-rwd-polar-debug-out is set).",
)
g.add_argument(
    "--btw-rwd-polar-debug-out",
    type=str,
    default=None,
    help="TSV path for --btw-rwd-polar debug rows (e.g. imgs/btw_rwd_polar_debug.tsv). Default: disabled.",
)
g.add_argument(
    "--btw-rwd-polar-debug-max-rows",
    type=int,
    default=20000,
    help="Max number of rows to write to --btw-rwd-polar-debug-out. Default: %(default)s",
)
g.add_argument(
    "--btw-rwd-polar-debug-stride",
    type=int,
    default=1,
    help="Write every Nth frame to the debug TSV (1=every frame). Default: %(default)s",
)
g.add_argument(
    "--btw-rwd-polar-only-walking",
    action="store_true",
    help=(
        "When computing --btw-rwd-polar, include only frames where the fly is walking "
        "(according to Trajectory.walking)."
    ),
)
g.add_argument(
    "--btw-rwd-polar-per-fly",
    action="store_true",
    help="Also write per-fly polar occupancy plots (one figure per fly, with one subplot per training).",
)
g.add_argument(
    "--btw-rwd-polar-per-fly-out-dir",
    type=str,
    default="imgs/btw_rwd_polar_per_fly",
    help="Output directory for --btw-rwd-polar-per-fly. Default: %(default)s",
)
g.add_argument(
    "--btw-rwd-polar-per-fly-max",
    type=int,
    default=None,
    help="Optional cap on number of per-fly plots to write (useful for quick debugging). Default: no cap.",
)
g.add_argument(
    "--btw-rwd-polar-debug-per-fly",
    action="store_true",
    help="Write per-fly debug TSVs for --btw-rwd-polar (one TSV per fly).",
)
g.add_argument(
    "--btw-rwd-polar-debug-per-fly-out-dir",
    type=str,
    default="imgs/btw_rwd_polar_debug_per_fly",
    help="Output directory for --btw-rwd-polar-debug-per-fly TSVs. Default: %(default)s",
)
g.add_argument(
    "--btw-rwd-polar-debug-sample-mode",
    choices=("first", "random_windows"),
    default="first",
    help=(
        "Sampling mode for debug TSV rows. "
        "'first' writes rows in encounter order until capped; "
        "'random_windows' samples fixed-length windows across the video deterministically. "
        "Default: %(default)s"
    ),
)
g.add_argument(
    "--btw-rwd-polar-debug-num-windows",
    type=int,
    default=50,
    help="Number of debug windows per fly per training when using random_windows. Default: %(default)s",
)
g.add_argument(
    "--btw-rwd-polar-debug-window-len",
    type=int,
    default=50,
    help="Window length (frames) for random_windows debug sampling. Default: %(default)s",
)
g.add_argument(
    "--btw-rwd-polar-debug-seed",
    type=int,
    default=0,
    help="Base seed for deterministic debug sampling (random windows). Default: %(default)s",
)
g.add_argument(
    "--btw-rwd-polar-seg-majority-out",
    type=str,
    default=None,
    help="Write a TSV of between-reward segments whose frames fall most into target angular bins (e.g. 45/315 deg).",
)
g.add_argument(
    "--com-per-segment",
    action="store_true",
    help=(
        "Deprecated compatibility flag. COM is now always computed per "
        "between-reward segment and averaged by segment COM magnitude within "
        "each sync bucket."
    ),
)
g.add_argument(
    "--com-per-segment-agg",
    type=str,
    choices=("vector_mean", "mean_magnitude"),
    default="mean_magnitude",
    help=(
        "Deprecated compatibility option. COM sync-bucket values now always "
        "use 'mean_magnitude': average the magnitudes of individual "
        "between-reward segment COM vectors. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--com-per-segment-min-meddist-mm",
    type=float,
    default=0.0,
    help=(
        "Ignore between-reward segments whose median distance to the reward "
        "center is <= this threshold (mm) when computing COM. "
        "Default: %(default)s mm. Use 0 to disable filtering."
    ),
)
g.add_argument(
    "--com-exclude-wall-contact",
    action="store_true",
    help=(
        "Exclude wall-contact-contaminated data from COM calculation. "
        "Drop any between-reward segment that contains a wall-contact frame."
    ),
)
g.add_argument(
    "--lg-turn-plots",
    choices=("all_types", "turn_plus_1"),
    help="Generate large turn trajectory plot. Two modes are supported: 'all_types' includes all"
    " frames between two large turns, whereas 'turn_plus_1' shows a single sharp turn and a"
    " subsequent non-turn event.",
)
g.add_argument(
    "--bnd-ct-plots",
    type=str,
    choices=["troubleshooting", "display"],
    nargs="?",
    const="troubleshooting",
    default=None,
    help="Generate boundary contact/sharp turn trajectory plots using one of two modes:"
    " 'troubleshooting' for individual event plots, or 'display' for chaining events together.",
)
g.add_argument(
    "--bnd-ct-plot-mode",
    choices=["all_types", "turn_plus_1", "example_zoo"],
    default="all_types",
    help="Mode for boundary contact/sharp turn trajectory plot. 'all_types' includes all frames"
    " between two sharp turns. 'turn_plus_1' shows a single sharp turn and the subsequent event."
    " 'example_zoo' samples separate events by classification and renders them together.",
)
g.add_argument(
    "--bnd-ct-plot-start-fm",
    type=int,
    required=False,
    help="Specify the starting frame for the boundary contact trajectory plot "
    "when using 'display' mode. If not provided, the event chain will be "
    "selected randomly.",
)
g.add_argument(
    "--bnd-ct-plot-trainings",
    type=str,
    default=None,
    help=(
        "Comma-separated 1-based training indices to sample for boundary-contact "
        "trajectory plots. If omitted, all trainings are eligible."
    ),
)
g.add_argument(
    "--bnd-ct-plot-scope",
    choices=["all", "circular", "noncircular"],
    default="all",
    help=(
        "Limit boundary-contact/sharp-turn trajectory plots to circular "
        "turn-probability examples, non-circular boundary examples, or both."
    ),
)
g.add_argument(
    "--bnd-ct-plot-debug",
    action="store_true",
    help=(
        "Backward-compatible shortcut for --bnd-ct-plot-debug-tsv and "
        "--bnd-ct-plot-debug-labels."
    ),
)
g.add_argument(
    "--bnd-ct-plot-debug-tsv",
    action="store_true",
    help=(
        "Write a per-image TSV with boundary-contact/sharp-turn event diagnostics."
    ),
)
g.add_argument(
    "--bnd-ct-plot-debug-labels",
    action="store_true",
    help=(
        "Annotate boundary-contact/sharp-turn trajectory samples with event "
        "diagnostic labels."
    ),
)
g.add_argument(
    "--circle-single-frame-turn-mode",
    choices=["off", "local_window"],
    default="off",
    help=(
        "Deprecated compatibility option. One-frame outside-circle events are now "
        "handled by the standard boundary-crossing velocity-angle window."
    ),
)
g.add_argument(
    "--circle-low-speed-apex-turn-mode",
    choices=["off", "bridge"],
    default="off",
    help=(
        "Deprecated compatibility option. Low-speed apex cases are now handled by "
        "the standard boundary-crossing velocity-angle window and speed-skip logic."
    ),
)
g.add_argument(
    "--turn",
    help="detect turn events as a subset of boundary-contact events with respect either"
    " to the wall, to the plastic/agarose boundary, or the reward circle (circle) / "
    "LED reward times (reward)",
    choices=("agarose", "boundary", "circle", "reward", "wall"),
    nargs="+",
)
g.add_argument(
    "--behavior-state-detector",
    choices=("haberkern", "schmitt_butterworth"),
    default="haberkern",
    help=(
        "Frame-wise run/turn/rest detector. 'haberkern' preserves the existing "
        "detector; 'schmitt_butterworth' uses smoothed positions, speed "
        "hysteresis, and filtered path angular velocity. Default: haberkern."
    ),
)
g.add_argument(
    "--behavior-state-analysis",
    action="store_true",
    help=(
        "Opt in to frame-wise turn/run/rest detection using the detector selected "
        "by --behavior-state-detector."
    ),
)
g.add_argument(
    "--behavior-state-plots",
    action="store_true",
    help=(
        "Write color-coded trajectory plots for opt-in behavior states. "
        "Implies --behavior-state-analysis."
    ),
)
g.add_argument(
    "--behavior-state-plot-minimal",
    action="store_true",
    help="Render behavior-state trajectory plots in minimal mode.",
)
g.add_argument(
    "--behavior-state-plot-trn",
    type=int,
    default=None,
    help=(
        "1-based training index to plot for behavior-state trajectories. "
        "If omitted and no explicit frame window is supplied, the whole trajectory is plotted."
    ),
)
g.add_argument(
    "--behavior-state-plot-start-frame",
    type=int,
    default=None,
    help="Optional start frame for behavior-state trajectory plots.",
)
g.add_argument(
    "--behavior-state-plot-stop-frame",
    type=int,
    default=None,
    help="Optional stop frame for behavior-state trajectory plots.",
)
g.add_argument(
    "--behavior-state-plot-random-samples",
    type=int,
    default=None,
    metavar="N",
    help=(
        "Write N seeded, non-overlapping random base windows per selected fly "
        "and video. Base windows are detector-independent and contained within "
        "trainings; plot padding and turn-boundary expansion are applied only "
        "after sampling. Cannot be combined with explicit start/stop frames."
    ),
)
g.add_argument(
    "--behavior-state-plot-random-seed",
    type=int,
    default=None,
    metavar="SEED",
    help="Random seed used by --behavior-state-plot-random-samples.",
)
g.add_argument(
    "--behavior-state-plot-random-window",
    type=int,
    default=100,
    metavar="FRAMES",
    help=(
        "Frame span for each random behavior-state plot window. Default: 100 "
        "(for example, frames 63000-63100)."
    ),
)
g.add_argument(
    "--behavior-state-plot-fly",
    choices=("exp", "yoked"),
    default="exp",
    help=(
        "Fly role to use for behavior-state plots: experimental (exp) or yoked "
        "control. Default: exp."
    ),
)
g.add_argument(
    "--behavior-state-plot-pad",
    type=int,
    default=0,
    help="Frames of context to add on both sides of behavior-state trajectory plots.",
)
g.add_argument(
    "--behavior-state-plot-turn-boundary-pad",
    type=int,
    default=2,
    help=(
        "If a behavior-state plot window starts or stops inside a detected turn, "
        "expand to the full turn plus this many buffer frames. Use 0 to disable. "
        "Default: 2."
    ),
)
g.add_argument(
    "--behavior-state-plot-out-dir",
    type=str,
    default="imgs/behavior_states",
    help="Output directory for behavior-state trajectory plots.",
)
g.add_argument(
    "--behavior-state-plot-slow-markers",
    action="store_true",
    help=(
        "Overlay hollow circles on behavior-state trajectory plots where the fly "
        "is moving slowly. Circle area increases as body speed decreases."
    ),
)
g.add_argument(
    "--behavior-state-plot-slow-marker-speed-mm-s",
    type=float,
    default=2.5,
    help="Body-speed threshold in mm/s for behavior-state slow-marker overlay. Default: 2.5.",
)
g.add_argument(
    "--behavior-state-plot-slow-marker-min-size",
    type=float,
    default=18.0,
    help="Minimum slow-marker area in points^2. Default: 18.",
)
g.add_argument(
    "--behavior-state-plot-slow-marker-max-size",
    type=float,
    default=90.0,
    help="Maximum slow-marker area in points^2. Default: 90.",
)
g.add_argument(
    "--behavior-state-plot-slow-marker-max-count",
    type=int,
    default=600,
    help=(
        "Maximum number of slow markers to draw per behavior-state plot; dense "
        "windows are evenly subsampled. Default: 600."
    ),
)
g.add_argument(
    "--behavior-state-debug-tsv",
    action="store_true",
    help=(
        "With behavior-state plots, write a per-frame TSV of the current core "
        "turn-detector scores and labels next to each plot."
    ),
)
g.add_argument(
    "--behavior-state-sb-position-savgol-window",
    type=int,
    default=None,
    help="Position Savitzky-Golay window for schmitt_butterworth. Default: 3.",
)
g.add_argument(
    "--behavior-state-sb-position-savgol-order",
    type=int,
    default=None,
    help="Position Savitzky-Golay polynomial order. Default: 1.",
)
g.add_argument(
    "--behavior-state-sb-butterworth-cutoff-hz",
    type=float,
    default=None,
    help="Path-angular-velocity Butterworth cutoff in Hz. Default: 2.0.",
)
g.add_argument(
    "--behavior-state-sb-angular-moving-average-frames",
    type=int,
    default=None,
    help=(
        "Post-Butterworth moving-average width. Use 1 to disable; 2 and 3 "
        "support the planned low-FPS sweep. Default: 1."
    ),
)
g.add_argument(
    "--behavior-state-sb-turn-flank-frames",
    type=int,
    default=None,
    help="Frames in each incoming/outgoing turn line fit. Default: 2.",
)
g.add_argument(
    "--behavior-state-sb-turn-peak-deg-s",
    type=float,
    default=None,
    help="Absolute filtered angular-velocity peak threshold. Default: 120 deg/s.",
)
g.add_argument(
    "--behavior-state-sb-walking-start-mm-s",
    type=float,
    default=None,
    help="Inclusive walking-start Schmitt threshold. Default: 2 mm/s.",
)
g.add_argument(
    "--behavior-state-sb-stopping-start-mm-s",
    type=float,
    default=None,
    help="Inclusive stopping-start Schmitt threshold. Default: 1 mm/s.",
)
g.add_argument(
    "--behavior-state-sb-stopped-min-duration-s",
    type=float,
    default=None,
    help="Minimum stopped-bout duration. Default: 0.2 s.",
)
g.add_argument(
    "--behavior-state-sb-walking-min-duration-s",
    type=float,
    default=None,
    help="Minimum walking-bout duration. Default: 0.05 s.",
)
g.add_argument(
    "--behavior-state-sb-stop-extension-radius-mm",
    type=float,
    default=None,
    help="Fixed-endpoint stop-extension radius. Default: 0.5 mm.",
)
g.add_argument(
    "--behavior-state-sb-stop-extension-window-s",
    type=float,
    default=None,
    help="Maximum stop extension on each side. Default: 1 s.",
)
g.add_argument(
    "--behavior-state-sb-turn-merge-radius-mm",
    type=float,
    default=None,
    help="Maximum peak separation for transitive turn merging. Default: 0.5 mm.",
)
g.add_argument(
    "--behavior-state-sb-turn-min-angle-deg",
    type=float,
    default=None,
    help="Minimum absolute merged-turn angle. Default: 20 degrees.",
)
g.add_argument(
    "--behavior-state-turn-angular-small-deg-s",
    type=float,
    default=None,
    help=(
        "Small angular-speed threshold in deg/s for core behavior-state turn "
        "scoring. Applies to both theta-based and path-bearing angular speeds. "
        "Default: 80."
    ),
)
g.add_argument(
    "--behavior-state-turn-angular-source",
    choices=("theta", "path", "theta_or_path", "path_no_head_body"),
    default=None,
    help=(
        "Angular-speed source for core behavior-state turn scoring. 'theta' uses "
        "body heading angular speed, 'path' uses velocity-angle angular speed, "
        "'theta_or_path' uses the larger score from either source, and "
        "'path_no_head_body' uses velocity-angle angular speed while disabling "
        "the head-minus-body speed contribution. Default: theta_or_path."
    ),
)
g.add_argument(
    "--behavior-state-turn-path-min-speed-mm-s",
    type=float,
    default=None,
    help=(
        "Minimum body speed in mm/s required for velocity-angle angular speed to "
        "contribute to core behavior-state turn scoring. Default: 2.0."
    ),
)
g.add_argument(
    "--behavior-state-turn-path-min-segment-speed-mm-s",
    type=float,
    default=None,
    help=(
        "Minimum raw speed in mm/s required for both trajectory segments adjacent "
        "to a velocity-angle vertex. Use 0 for the older behavior. Default: same "
        "as --behavior-state-turn-path-min-speed-mm-s."
    ),
)
g.add_argument(
    "--behavior-state-turn-path-angular-alignment",
    choices=("vertex", "segment_end"),
    default=None,
    help=(
        "Frame assignment for velocity-angle angular speed. 'vertex' shifts each "
        "bend one frame earlier to label the spatial corner; 'segment_end' keeps "
        "the previous interval-ending assignment. Default: vertex."
    ),
)
g.add_argument(
    "--behavior-state-turn-path-angular-shift-frames",
    type=int,
    default=None,
    help=(
        "Frames to shift velocity-angle angular evidence earlier during core "
        "turn scoring. Default: 0. Heading angular evidence keeps the historical "
        "2-frame shift."
    ),
)
g.add_argument(
    "--behavior-state-turn-angular-large-deg-s",
    type=float,
    default=None,
    help=(
        "Large angular-speed threshold in deg/s for core behavior-state turn "
        "scoring. Applies to both theta-based and path-bearing angular speeds. "
        "Default: 120."
    ),
)
g.add_argument(
    "--behavior-state-turn-score-threshold",
    type=float,
    default=None,
    help=(
        "Minimum combined turn score required for core behavior-state turn "
        "detection before the minimum-segment filter is applied. Default: 1.8."
    ),
)
g.add_argument(
    "--behavior-state-turn-min-segments",
    type=int,
    default=None,
    help=(
        "Minimum number of plotted trajectory segments required for a detected "
        "turn island to be kept. Use 1 for the older behavior. Default: 2."
    ),
)
g.add_argument(
    "--behavior-state-turn-expand-largest-vertex",
    action="store_true",
    help=(
        "After core turn detection, add at most one adjacent segment to each "
        "detected turn when needed to include both segments attached to that "
        "turn's largest path-angle vertex. Default: off."
    ),
)
g.add_argument(
    "--behavior-state-turn-absorb-sharp-gaps",
    action="store_true",
    help=(
        "After core turn detection, absorb short non-turn gaps between adjacent "
        "turns when the gap contains path-angle evidence at least as sharp as "
        "the weaker neighboring turn, then split mixed-direction islands at "
        "their weakest opposite-sign vertex. Default: off."
    ),
)
g.add_argument(
    "--behavior-state-turn-sharp-gap-max-segments",
    type=int,
    default=None,
    help=(
        "Maximum non-turn gap size eligible for sharp-gap absorption. Default: 2."
    ),
)
g.add_argument(
    "--behavior-state-turn-sharp-gap-min-peak-ratio",
    type=float,
    default=None,
    help=(
        "Minimum ratio of gap path-angle peak to the weaker adjacent turn peak "
        "required for sharp-gap absorption. Default: 1.0."
    ),
)
g.add_argument(
    "--behavior-state-turn-rescue-pivot-pauses",
    action="store_true",
    help=(
        "After core turn detection, rescue one-frame pivot pauses as turns when "
        "one short segment is flanked by two moving segments with a large angle "
        "change. Includes incoming, short, and outgoing segments. Default: off."
    ),
)
g.add_argument(
    "--behavior-state-turn-pivot-min-angle-deg",
    type=float,
    default=None,
    help="Minimum flanking-segment angle for pivot-pause rescue. Default: 100.",
)
g.add_argument(
    "--behavior-state-turn-pivot-max-short-segments",
    type=int,
    default=None,
    help=(
        "Maximum number of consecutive low-speed middle segments allowed in "
        "pivot-pause rescue. Default: 1."
    ),
)
g.add_argument(
    "--behavior-state-turn-pivot-short-max-speed-mm-s",
    type=float,
    default=None,
    help=(
        "Maximum raw speed for the short middle segment in pivot-pause rescue. "
        "Default: same as path min segment speed."
    ),
)
g.add_argument(
    "--behavior-state-turn-pivot-flank-min-speed-mm-s",
    type=float,
    default=None,
    help=(
        "Minimum raw speed for the incoming and outgoing flanking segments in "
        "pivot-pause rescue. Default: same as path min segment speed."
    ),
)
g.add_argument(
    "--turn-dir",
    action="store_true",
    help="analyze directionality of agarose- and/or boundary-anchored turns",
)
g.add_argument(
    "--contact-geometry",
    choices=("horizontal", "circular"),
    default="horizontal",
    help="[turn-probability] use horizontal centre-line analysis "
    "or concentric-circle analysis (default: horizontal)",
)
g.add_argument(
    "--turn-prob-by-dist",
    type=str,
    help="Generate a plot of turn probability as a function of distance from the"
    " horizontal center line of the chamber. Provide a comma-separated list of"
    " monotonically increasing values.",
)
g.add_argument(
    "--turn-prob-dist-xlabel",
    type=str,
    default=None,
    help="Optional x-axis label override for turn-probability-by-distance plots.",
)
g.add_argument(
    "--turn-prob-dist-ylabel",
    type=str,
    default=None,
    help="Optional y-axis label override for turn-probability-by-distance plots.",
)
g.add_argument(
    "--turn-prob-dist-ymin",
    type=float,
    default=None,
    help="Optional lower y-axis limit (default: 0).",
)
g.add_argument(
    "--turn-prob-dist-ymax",
    type=float,
    default=None,
    help="Optional upper y-axis limit (default: determined from the data).",
)
g.add_argument(
    "--use-union-filter",
    dest="use_union_filter",
    action="store_true",
    help="Apply the union-based exclusion across all ticks (default).",
)
g.add_argument(
    "--no-union-filter",
    dest="use_union_filter",
    action="store_false",
    help="Disable the union-based exclusion (fall back to per-tick exclusion)",
)
g.add_argument(
    "--outside-circle-radii",
    type=str,
    help="Comma-separated list of radii (mm) concentric with the reward circle. "
    "Used for (i) histograms of exit-to-entry durations AND "
    "(ii) turn-probability-by-distance when --contact-geometry circular.",
)
g.add_argument(
    "--outside-circle-norm",
    action="store_true",
    help="whether to normalize the histograms"
    " plotted for the outside-event event analysis (see --outside-circle-radii)",
)
g.add_argument(
    "--memory-saver",
    action="store_true",
    help="opt-in memory reduction for large runs: frees raw video/source payloads "
    "after each VideoAnalysis finishes, and for summary-style runs may replace full "
    "trajectories with lightweight stubs. Some late-stage image/debug features may "
    "be skipped or remain incompatible with this mode.",
)
g.add_argument(
    "--agarose-dual-circle",
    action="store_true",
    help="analyze dual-circle agarose avoidance metric in large chambers",
)
g.add_argument(
    "--agarose-outer-delta-mm",
    type=float,
    default=0.5,
    help=(
        "radial offset in mm from the nominal agarose boundary to the outer "
        "analysis circle (default: 0.5)"
    ),
)
g.add_argument(
    "--agarose-inner-radius-offset-mm",
    type=float,
    default=0.0,
    help=(
        "radial offset in mm from the nominal agarose boundary to the inner "
        "analysis circle; circle centers remain concentric (default: 0)"
    ),
)
g.add_argument(
    "--agarose-dual-circle-boundary-policy",
    choices=("hysteretic", "legacy"),
    default="hysteretic",
    help=(
        "circle-boundary classification policy: 'hysteretic' uses the current "
        "outer-only 0.1 mm Schmitt band; 'legacy' reproduces the pre-2026-07-29 "
        "behavior by treating both circles' 0.1 mm bands as inside (default: "
        "hysteretic)"
    ),
)
g.add_argument(
    "--agarose-virtual-control",
    action="store_true",
    help=(
        "also compute a spatial negative-control dual-circle ratio using the same "
        "four-circle geometry rigidly rotated between the physical agarose wells"
    ),
)
g.add_argument(
    "--agarose-virtual-control-method",
    choices=("reward-analytical", "arena-rotation"),
    default="reward-analytical",
    help=(
        "virtual-site placement method: analytical reward-matched maximin sites "
        "or the legacy rigid arena-centered rotation (default: reward-analytical)"
    ),
)
g.add_argument(
    "--agarose-reward-control-seed",
    type=int,
    default=101,
    help="deterministic tie-break seed for analytical maximin draws (default: 101)",
)
g.add_argument(
    "--agarose-virtual-rotation-deg",
    type=float,
    default=45.0,
    help=(
        "rotation of virtual dual-circle centers around the arena center; 45 degrees "
        "maximizes separation from the four physical wells (default: 45)"
    ),
)
g.add_argument(
    "--export-agarose-reward-geometry-audit-csv",
    help=(
        "write a geometry-only CSV audit of sitewise reward-centered virtual "
        "agarose candidates, plus a sibling *_summary.csv file"
    ),
)
g.add_argument(
    "--agarose-reward-audit-angle-step-deg",
    type=float,
    default=5.0,
    help="angular grid spacing for the reward-centered geometry audit (default: 5)",
)
g.add_argument(
    "--agarose-reward-audit-candidate-method",
    choices=("analytical", "grid"),
    default="analytical",
    help=(
        "generate reward-centered candidates analytically on agarose-neighbor "
        "bisectors, or retain the iterative angular grid (default: analytical)"
    ),
)
g.add_argument(
    "--agarose-reward-audit-buffer-mm",
    type=float,
    default=1.0,
    help=(
        "minimum surface gap between a virtual outer circle and physical "
        "agarose boundaries in the geometry audit (default: 1)"
    ),
)
g.add_argument(
    "--agarose-reward-audit-max-outside-area-frac",
    type=float,
    default=0.25,
    help=(
        "maximum fraction of a virtual outer circle allowed outside the chamber "
        "floor in the reward-centered geometry audit (default: 0.25)"
    ),
)
g.add_argument(
    "--agarose-farthest-from-reward-only",
    action="store_true",
    help=(
        "restrict physical and virtual agarose dual-circle ratios to the site(s) "
        "farthest from the applicable reward-circle center; symmetry ties within "
        "0.25 mm are retained"
    ),
)
g.add_argument(
    "--agarose-wall-facing-entry-only",
    action="store_true",
    help=(
        "restrict physical and virtual agarose dual-circle ratios to episodes "
        "entering through the outward, wall-facing semicircle"
    ),
)
g.add_argument(
    "--agarose-wall-facing-reference",
    choices=("arena", "reward"),
    default="arena",
    help=(
        "reference point used to define the outward entry vector: the chamber-floor "
        "center or the applicable training's reward-circle center (default: arena)"
    ),
)
g.add_argument(
    "--agarose-exclude-reward-facing-arc-entries",
    action="store_true",
    help=(
        "exclude dual-circle episodes whose outer-boundary crossing lies on the "
        "arc inside a reward-centered circle expanded to the nearest edge of the "
        "nominal agarose area"
    ),
)
g.add_argument(
    "--agarose-dual-circle-min-total",
    type=int,
    default=None,
    help=(
        "Deprecated alias for --min-agarose-episodes: minimum number of "
        "dual-circle agarose episodes required to report a ratio for a fly/window; "
        "smaller totals are left as NaN (use 0 to disable this filter)"
    ),
)
g.add_argument(
    "--min-agarose-episodes",
    type=int,
    default=None,
    metavar="N",
    help=(
        "Minimum number of outer-circle entry/re-exit episodes required for one "
        "fly/window before reporting agarose-avoidance metrics. Default: 5."
    ),
)
g.add_argument(
    "--turnback-dual-circle",
    action="store_true",
    help="analyze dual-circle reward turn-back metric",
)
g.add_argument(
    "--min-turnback-episodes",
    type=int,
    default=None,
    metavar="N",
    help=(
        "Minimum number of inner-circle exit/re-entry episodes required for one "
        "fly/window before reporting turnback metrics. Default: 5."
    ),
)
g.add_argument(
    "--turnback-inner-radius-mm",
    type=float,
    default=None,
    help=(
        "Inner-circle radius from reward-circle center (mm) for turnback metric. "
        "If omitted, defaults to the reward-circle radius."
    ),
)
g.add_argument(
    "--turnback-inner-delta-mm",
    type=float,
    default=None,
    help="Deprecated: inner padding (mm) added to reward-circle radius for turnback metric",
)
g.add_argument(
    "--turnback-outer-radius-mm",
    type=float,
    default=None,
    help=(
        "Outer-circle radius from reward-circle center (mm) for turnback metric. "
        "If omitted, defaults to reward-circle radius + 2 mm."
    ),
)
g.add_argument(
    "--turnback-outer-delta-mm",
    type=float,
    default=None,
    help="Deprecated: outer padding (mm) added to reward-circle radius for turnback metric",
)
g.add_argument(
    "--turnback-border-width-mm",
    type=float,
    default=0.1,
    help="border thickness (mm) used for in-circle classification in turnback metric",
)
g.add_argument(
    "--turnback-inner-radius-offset-px",
    type=float,
    default=0.0,
    help="pixel offset added to inner circle radius (after reward radius conversion) for turnback metric",
)
g.add_argument(
    "--turnback-dual-circle-debug",
    action="store_true",
    help="print debug info for turnback dual-circle episodes",
)
g.add_argument(
    "--turnback-dual-circle-sensitivity",
    action="store_true",
    help="report per-bucket sensitivity of turnback dual-circle ratio to inner-radius ±pixel offsets (exp only)",
)
g.add_argument(
    "--turnback-dual-circle-sensitivity-jitter-px",
    type=str,
    default="0.5,1.0",
    help="comma-separated pixel offsets to test (e.g. '0.25,0.5,1.0')",
)
g.add_argument(
    "--turnback-dual-circle-sensitivity-min-total",
    type=int,
    default=10,
    help="minimum baseline episodes per bucket to include in max-|Δratio| summary",
)
g.add_argument("--turnback-dual-circle-sensitivity-top-k", type=int, default=15)
g.add_argument(
    "--turnback-dual-circle-sensitivity-stable-require-both", action="store_true"
)
g.add_argument(
    "--rc_turn_tests",
    help="which test(s) to apply for group comparisons of distance from reward circle"
    " at the start/end of turns. Choices: t-test ('t') and/or Mann-Whitney U test"
    " ('mwu'). For the t-test and Mann-Whitney U test, turns are averaged (one mean"
    " observation per fly per comparison).",
    default=("t"),
    choices=("t", "mwu"),
    nargs="+",
)
g.add_argument(
    "--turn_duration_thresh",
    help="maximum event duration of turn events, measured in seconds",
    type=float,
    default=0.75,
)
g.add_argument(
    "--end_turn_before_recontact",
    action="store_true",
    help="for turns anchored by the reward circle (--turn circle), whether to end"
    " the turns before re-entering the reward circle or re-contacting the wall"
    " (by default, turns end after those events)",
)
g.add_argument(
    "--minNumLT",
    type=int,
    help="minimum number of large turns per training for a fly to be included in plots",
    default=20,
)
g.add_argument("--turn_eg", action="store_true", help="save example images of turns")
g.add_argument(
    "--debug-large-turns",
    action="store_true",
    help="Dump per-video/per-fly large-turn summary for individual-strategy overlays.",
)
g.add_argument(
    "--turn_contact_thresh",
    help="threshold of contact events needed for turn stats to be reported over a"
    " given period (i.e., a sync bucket). Default: 10",
    type=int,
    default=10,
)
g.add_argument(
    "--min_vel_angle_delta",
    help="minimum velocity angle delta (degrees) required to label a turn",
    type=float,
    default=90,
)
g.add_argument(
    "--min_turn_speed",
    help="minimum speed (units: mm/s) at which to consider a frame's data when"
    " labeling turning events.",
    default=2,
    type=float,
)
g.add_argument(
    "--agarose_eg",
    action="store_true",
    help="save example images of agarose-contact events",
)
g.add_argument(
    "--n_rewards_start_end_avg",
    type=int,
    default=50,
    help="number of rewards over which to average boundary-contact events at"
    + " the beginning and end of the experiment.",
)
g.set_defaults(use_union_filter=True)

g = p.add_argument_group("tweaking analysis")
g.add_argument(
    "--shBB",
    dest="showByBucket",
    action="store_true",
    help='show rewards by "bucket" (--nb per training)',
)
g.add_argument(
    "--nb",
    dest="numBuckets",
    type=int,
    default=None,
    metavar="N",
    help="number of buckets per training (default: 1 if choice else 12)",
)
g.add_argument(
    "--nrc",
    dest="numRewardsCompare",
    type=int,
    default=100,
    metavar="N",
    help="number of rewards to compare (default: %(default)s)",
)
g.add_argument(
    "--sb",
    dest="syncBucketLenMin",
    type=float,
    default=10,
    metavar="F",
    help="length of sync buckets (in minutes, default: %(default)s); "
    + "synchronized with first reward",
)
g.add_argument(
    "--piTh",
    dest="piTh",
    type=int,
    default=10,
    metavar="N",
    help="calculate reward PI only if sum is at least this number "
    + "(default: %(default)s)",
)
g.add_argument(
    "--btw-rwd-sync-bucket-min-trajectories",
    type=int,
    default=5,
    metavar="N",
    help=(
        "Deprecated alias for --min-between-reward-trajectories: minimum number "
        "of between-reward trajectories required for one fly in one sync bucket "
        "before reporting between-reward sync-bucket metrics. Use 0 to disable "
        "this filter. Default: %(default)s."
    ),
)
g.add_argument(
    "--min-between-reward-trajectories",
    type=int,
    default=None,
    metavar="N",
    help=(
        "Minimum number of between-reward trajectories required for one fly/window "
        "before reporting between-reward trajectory metrics. Default: 5."
    ),
)
g.add_argument(
    "--apply-pi-pre",
    action="store_true",
    help="Apply PI threshold to pre-training reward window as well as training.",
)
g.add_argument(
    "--require-exp-target-sync-bucket",
    action="store_true",
    help=(
        "Withhold experimental-fly metric outputs for videos that do not pass "
        "the target sync-bucket presence filter in training 2, sync bucket 5. "
        "Default: disabled."
    ),
)
g.add_argument(
    "--require-exp-pi-threshold-bucket",
    action="store_true",
    help=(
        "Withhold experimental-fly metric outputs for videos whose experimental "
        "fly does not pass the reward PI count threshold (--piTh) in training 2, "
        "sync bucket 5. "
        "Default: disabled."
    ),
)
g.add_argument(
    "--pre-explor-grid-sz",
    type=float,
    default=1.0,
    help="size (in mm) of the grid used to subdivide the chamber floor when calculating "
    "pre-training exploration percentage.",
)
g.add_argument(
    "--independent-exclusion",
    action="store_true",
    help=(
        "Unlink the exclusion conditions between experimental and yoked control flies in learning stats and sync-bucket plots. "
        "By default, if a sync bucket value is excluded for one fly (such as due to piTh), then it is also excluded "
        "for the other. Using this flag, each fly is included or excluded independently of its pair."
    ),
)
g.add_argument(
    "--adbTh",
    dest="adbTh",
    type=int,
    default=5,
    metavar="N",
    help="calculate average distance traveled (or maximum distance reached) "
    + "between rewards for sync buckets only "
    + "if number of rewards is at least this number (default: %(default)s)",
)
g.add_argument(
    "--pib",
    dest="piBucketLenMin",
    type=float,
    default=None,
    metavar="F",
    help="length of post training buckets for positional PI (in minutes, "
    + "default: 10 if choice else 2)",
)
g.add_argument(
    "--rm",
    dest="radiusMult",
    type=float,
    default=1.3,
    metavar="F",
    help="multiplier for radius for positional PI (default: %(default)s)",
)
g1 = g.add_mutually_exclusive_group()
g1.add_argument(
    "--rmCC",
    dest="radiusMultCC",
    type=float,
    default=None,
    metavar="F",
    help="multiplier for radius for control circle (default: 2.5 if HtL else 3)",
)
g1.add_argument(
    "--rCC",
    dest="radiusCC",
    type=float,
    default=None,
    metavar="F",
    help="radius of control circle (in mm)",
)
g.add_argument(
    "--pb",
    dest="postBucketLenMin",
    type=float,
    default=3,
    metavar="F",
    help="length of post training buckets for number rewards (in minutes, "
    + "default: %(default)s)",
)
g.add_argument(
    "--rpib",
    dest="rpiPostBucketLenMin",
    type=float,
    default=3,
    metavar="F",
    help="length of post training buckets for reward PI (in minutes, "
    + "default: %(default)s)",
)
g.add_argument(
    "--skp",
    dest="skip",
    type=float,
    default=0,
    metavar="F",
    help="skip the given number of minutes from beginning of buckets "
    + "(default: %(default)s)",
)
g.add_argument(
    "--skip-first-sync-buckets",
    type=int,
    default=0,
    help=(
        "Globally exclude the first K sync buckets (within each training) from analyses "
        "that support sync-bucket windowing. Affects which sync buckets are included "
        "for plotting/exporting and other downstream computations. Default: %(default)s."
    ),
)
g.add_argument(
    "--keep-first-sync-buckets",
    type=int,
    default=0,
    help=(
        "Globally cap analyses to the first K sync buckets (within each training) "
        "for analyses that support sync-bucket windowing. Applied after skipping. "
        "Affects which sync buckets are included for plotting/exporting and other "
        "downstream computations. 0 means no cap. Default: %(default)s."
    ),
)
g.add_argument(
    "--sli-select-skip-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Exclude the first K sync buckets for SLI-based selections. "
        "Affects only SLI used for best/worst (and SLI set-op) selection. "
        "If omitted, defaults to no skip."
    ),
)
g.add_argument(
    "--sli-select-keep-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Cap SLI-based selections to the first K sync buckets (applied after selection skip). "
        "Affects only SLI used for best/worst (and SLI set-op) selection. "
        "If omitted, defaults to no cap."
    ),
)
g.add_argument(
    "--sli-select-bucket",
    type=str,
    default=None,
    help=(
        "Use a single sync bucket for SLI-based selection and correlation labels. "
        "Accepts 'first', 'last', or a 1-based sync bucket index. "
        "'last' follows the historical SLI convention of using the last "
        "practically populated sync bucket rather than a padded theoretical slot. "
        "Applied within the SLI selection window after "
        "--sli-select-skip-first-sync-buckets / --sli-select-keep-first-sync-buckets."
    ),
)
g.add_argument(
    "--skpPi",
    dest="skipPI",
    action="store_true",
    help="if fly did not visit both top and bottom during bucket's "
    + "--skp period, skip bucket's PI in %s" % STATS_FILE,
)
g.add_argument(
    "--minVis",
    dest="minVis",
    type=int,
    default=0,
    metavar="N",
    help="skip bucket's PI in %s unless each top and bottom " % STATS_FILE
    + "were visited at least this many times (default: %(default)s)",
)
g.add_argument(
    "--yoked",
    dest="yoked",
    action="store_true",
    help="when running multi-group analysis, use data from yoked flies "
    + "instead of experimental.",
)

g = p.add_argument_group("plotting")
g.add_argument("--shPlt", dest="showPlots", action="store_true", help="show plots")
g.add_argument(
    "--fs",
    dest="fontSize",
    type=float,
    default=mpl.rcParams["font.size"],
    metavar="F",
    help="font size for plots (default: %(default)s)",
)
g.add_argument(
    "--fontFamily",
    dest="fontFamily",
    type=str,
    default=None,
    help="Override the default font family for plots (e.g., 'Arial').",
)
g.add_argument(
    "--sync-bucket-y-tick-spacing",
    "--y-tick-spacing",
    dest="sync_bucket_y_tick_spacing",
    type=positive_finite_float,
    default=None,
    metavar="F",
    help=(
        "Override the major y-tick spacing for per-sync-bucket time-series "
        "plots generated by plotRewards and the default bundle pipeline. "
        "Axes that would require more than 100 ticks retain automatic spacing."
    ),
)
g.add_argument(
    "--imgFormat",
    dest="imageFormat",
    type=str,
    default="png",
    help="Desired format for plots saved by plotRewards (default: %(default)s)."
    " Other common options include 'svg' and 'pdf'.",
)
g.add_argument(
    "--event-chain-reward-circle-color",
    choices=("grey", "black"),
    default="grey",
    help=(
        "Reward-circle outline color for plots generated by EventChainPlotter. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--ws",
    dest="wspace",
    type=float,
    default=mpl.rcParams["figure.subplot.wspace"],
    metavar="F",
    help="width of space between subplots (default: %(default)s)",
)
g.add_argument(
    "--num-trainings",
    type=str,
    default=None,
    help=(
        "Training selection control. For most plots, provide a single integer "
        "to show the first N trainings/post-trainings (legacy behavior). "
        'For heatmaps (--pltHm), this is interpreted as a 1-based selector and '
        'accepts forms like "2", "1,3", or "2-4". Default: show all trainings.'
    ),
)
g.add_argument(
    "--hidePltTests",
    action="store_true",
    help="hide statistical tests displayed in plots saved by plotRewards"
    " (first-to-last bucket significance test and inline text with ABC/AUC test)",
)
g.add_argument(
    "--showExpYokedAUC",
    action="store_true",
    help=(
        "deprecated compatibility option; single-group reward-index, SLI, and "
        "rewards-per-distance AUC labels are now shown automatically."
    ),
)
g.add_argument(
    "--audit-rpid-auc",
    nargs="?",
    const=DEFAULT_RPID_AUC_AUDIT_CSV,
    default=None,
    metavar="CSV",
    help=(
        "Write an audit CSV containing the experimental and yoked reward PI "
        "inputs, bucket-wise differences, trapezoid terms, equations, and "
        "reconciliation against learning_stats.csv. With no path, writes "
        f"{DEFAULT_RPID_AUC_AUDIT_CSV}."
    ),
)
g.add_argument("--pltAll", dest="plotAll", action="store_true", help="plot all rewards")
g.add_argument(
    "--pltTrx",
    dest="plotTrx",
    choices=["grid", "overlay"],
    nargs="?",
    default=None,
    const="grid",
    help="plot trajectories (default: grid if no value given; overlay if specified)",
)
g.add_argument(
    "--cirTrx",
    dest="circleTrx",
    action="store_true",
    help="plot trajectories of randomly-sampled bouts of "
    + "circular motion (one file per video analysis)",
)
g.add_argument(
    "--av",
    dest="angVelOverTime",
    action="store_true",
    help="(requires --circle option) plot angular velocity over time, "
    + "in addition to default histogram plotting",
)
g.add_argument(
    "--avR",
    dest="angVelRewards",
    action="store_true",
    help="show rewards on the plot of angular velocity",
)
g.add_argument(
    "--pltThm", dest="plotThm", action="store_true", help="plot trajectory heatmaps"
)
g.add_argument(
    "--pltThmN",
    dest="plotThmNorm",
    action="store_true",
    help="plot normalized trajectory heatmaps",
)
g.add_argument(
    "--pltHm",
    dest="hm",
    choices=OPTS_HM,
    nargs="?",
    const=OP_LOG,
    default=None,
    help="plot heatmaps with linear (%s) or logarithmic (%s, default) colorbar"
    % OPTS_HM,
)
g.add_argument(
    "--hm-sync-bucket",
    type=int,
    default=None,
    metavar="N",
    help=(
        "Restrict each selected training heatmap to one 1-based sync bucket. "
        "Combine with --num-trainings to select the training; for example, "
        "--num-trainings 2 --hm-sync-bucket 5 plots T2 SB5. The post-training "
        "heatmap row is unchanged. Default: use the full training."
    ),
)
g.add_argument("--hm-pair-export", metavar="JSON",
               help="Export experimental-fly heatmap eligibility instead of plotting heatmaps.")
g.add_argument("--hm-pair-manifest", metavar="CSV",
               help="Explicit before/after recording and fly pairs for training heatmaps.")
g.add_argument("--hm-pair-side", choices=("before", "after"))
g.add_argument("--hm-pair-before-report", metavar="JSON")
g.add_argument("--hm-pair-after-report", metavar="JSON")
g.add_argument("--hm-pair-audit", metavar="CSV",
               help="Required output inclusion/exclusion report for paired heatmaps.")
hm_sync_bucket_portion = g.add_mutually_exclusive_group()
hm_sync_bucket_portion.add_argument(
    "--hm-sync-bucket-head-minutes",
    type=positive_finite_float,
    default=None,
    metavar="F",
    help=(
        "Restrict the selected --hm-sync-bucket to its first F minutes while "
        "retaining the original sync-bucket numbering and duration. Requires "
        "--hm-sync-bucket and cannot exceed --sb."
    ),
)
hm_sync_bucket_portion.add_argument(
    "--hm-sync-bucket-tail-minutes",
    type=positive_finite_float,
    default=None,
    metavar="F",
    help=(
        "Restrict the selected --hm-sync-bucket to its last F minutes while "
        "retaining the original sync-bucket numbering and duration. Requires "
        "--hm-sync-bucket and cannot exceed --sb."
    ),
)
g.add_argument(
    "--hm-periods",
    type=_parse_heatmap_periods,
    default=("training", "post"),
    metavar="PERIODS",
    help=(
        "Comma-separated heatmap periods chosen from pre,training,post. "
        "The default is training,post; use 'pre' for a standalone pre-training "
        "heatmap or 'pre,training,post' for all three."
    ),
)
g.add_argument(
    "--hm-post-start",
    choices=("fixed", "control"),
    default="fixed",
    help=(
        "Start policy for post-training heatmaps. 'fixed' uses the complete "
        "--rpib window beginning at the training stop (default). 'control' "
        "reproduces the legacy behavior by excluding positions before the first "
        "control-circle entry while retaining the fixed-window normalization."
    ),
)
g.add_argument(
    "--hm-pre-minutes",
    type=positive_finite_float,
    default=10.0,
    metavar="F",
    help=(
        "Length of the trailing pre-training window used when --hm-periods "
        "includes pre (default: %(default)s min). The window ends at T1 start; "
        "videos without a complete window are excluded."
    ),
)
g.add_argument(
    "--pltHmVmax",
    dest="hm_vmax",
    type=str,
    default=None,
    help=(
        "Override heatmap colorbar vmax. "
        "Provide one value for all rows, two as 'main,post' (pre inherits main), "
        "or three as 'pre,main,post'. Example: --pltHmVmax 0.03,0.01"
    ),
)
g.add_argument(
    "--pltHmVmin",
    dest="hm_vmin",
    type=str,
    default=None,
    help=(
        "Override heatmap colorbar vmin (log floor). "
        "Provide one value for all rows, two as 'main,post' (pre inherits main), "
        "or three as 'pre,main,post'. Example: --pltHmVmin 1e-4,2e-4"
    ),
)
g.add_argument(
    "--hmAlignDebug",
    dest="hm_align_debug",
    action="store_true",
    help=(
        "Print per-fly HTL heatmap alignment diagnostics, including transformed "
        "x/y ranges, chosen heatmap bounds, reward-circle coordinates, and "
        "out-of-bounds status."
    ),
)
g.add_argument(
    "--hm-map-export",
    metavar="NPZ",
    help="Save unclipped aggregate probability maps for post-hoc heatmap rendering (without --bg).",
)
g.add_argument(
    "--bg",
    dest="bg",
    type=float,
    nargs="?",
    const=0.6,
    default=None,
    metavar="F",
    help="plot heatmaps on chamber background with the given alpha "
    + "(default: %(const)s); use 0 to show chamber background",
)
g.add_argument(
    "--grn", dest="green", action="store_true", help="use green for LED color"
)
g.add_argument(
    "--fix",
    dest="fixSeed",
    nargs="?",
    const=101,
    type=int,
    help="fix random seed (default: 101)",
)
g.add_argument(
    "--tlen_nbins",
    type=int,
    default=40,
    help="number of bins to plot in histograms of between-"
    "reward trajectory lengths (default: %(default)s)",
)
g.add_argument(
    "--tlen_mincts",
    type=int,
    default=50,
    help="minimum number of between-reward trajectories per training for a fly to"
    " be included in plots (default: %(default)s)",
)
g.add_argument(
    "--tlen_hist_ubound",
    help="upper bounds to use for the between-reward trajectory length"
    " histograms. Must consist of three comma-separated values for the"
    " three subsets of plotted data: 1) all, 2) contactless only, and"
    " 3) with contact only. Default: %(default)s",
    default="1000,300,1000",
)
g.add_argument(
    "--lg_turn_nbins",
    type=int,
    default=15,
    help="number of bins to plot in histograms of distance from reward"
    " circle of large turns. Default: %(default)s",
)
g.add_argument(
    "--export-individual-strategy-data",
    action="store_true",
    help=(
        "Export per-fly data underlying the individual strategy overlays "
        "to a TSV file for reuse in standalone plotting / statistics"
    ),
)
g.add_argument(
    "--export-running-pi-sli-bundle",
    "--export-cum-reward-sli-bundle",
    dest="export_running_pi_sli_bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with running PI/SLI curves for multi-group overlays. "
        "--export-cum-reward-sli-bundle is a deprecated alias."
    ),
)
g.add_argument(
    "--running-pi-sli-debug-tsv",
    "--cum-reward-sli-debug-tsv",
    dest="running_pi_sli_debug_tsv",
    type=str,
    default=None,
    help=(
        "Optional TSV debug export for running PI/SLI bundles: one row per "
        "fly per reward-count tick, including counts and PI/SLI values."
    ),
)
g.add_argument(
    "--running-pi-sli-tick-spacing",
    "--cum-reward-sli-tick-spacing",
    dest="running_pi_sli_tick_spacing",
    type=int,
    default=5,
    help=(
        "Reward-count spacing for the x-axis used in running PI/SLI bundle exports. "
        "--cum-reward-sli-tick-spacing is a deprecated alias."
    ),
)
g.add_argument(
    "--running-pi-sli-trainings",
    "--cum-reward-sli-trainings",
    dest="running_pi_sli_trainings",
    type=str,
    default=None,
    help=(
        "Trainings to include in running PI/SLI bundle exports, e.g. '1-3' "
        "or '1,3,5'. Default: all. --cum-reward-sli-trainings is a "
        "deprecated alias."
    ),
)
g.add_argument(
    "--running-pi-sli-min-fly-pct",
    "--cum-reward-sli-min-fly-pct",
    dest="running_pi_sli_min_fly_pct",
    type=float,
    default=95.0,
    help=(
        "Recommended minimum percent of flies that must reach a reward-count "
        "tick for it to remain in running PI/SLI overlays. "
        "Use 0 to keep the full tail."
    ),
)
g.add_argument(
    "--running-pi-sli-max-rewards",
    "--cum-reward-sli-max-rewards",
    dest="running_pi_sli_max_rewards",
    type=int,
    default=None,
    help=(
        "Optional explicit cap on the reward-count ticks exported into running "
        "PI/SLI bundles. If unset, export up to each fly's available tail and let "
        "--running-pi-sli-min-fly-pct control plot-time truncation."
    ),
)
g.add_argument(
    "--cum-reward-sli-group",
    choices=["top", "bottom"],
    default=None,
    help="Deprecated for running PI/SLI bundles; top/bottom selection should be applied at plot time.",
)
g.add_argument(
    "--export-commag-sli-bundle",
    "--export-com-sli-bundle",
    dest="export_commag_sli_bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with per-video SLI and COM-magnitude time series "
        "for this run's vas. --export-com-sli-bundle is a deprecated alias."
    ),
)
g.add_argument(
    "--export-cum-rewards-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with cumulative calc reward counts by sync bucket "
        "+ SLI for multi-group overlays."
    ),
)

g.add_argument(
    "--cum-rewards-sli-debug",
    action="store_true",
    help=(
        "Debug export of cumulative-rewards+SLI bundle: print inferred shape, "
        "finite bucket counts, last cumulative count per training, and SLI."
    ),
)
g.add_argument(
    "--export-between-reward-maxdist-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with mean between-reward max distance by sync bucket "
        "+ SLI for multi-group overlays."
    ),
)
g.add_argument(
    "--export-bundle-exit-early",
    action=argparse.BooleanOptionalAction,
    default=_local_export_bundle_exit_early_enabled(),
    help=(
        "After postAnalyze writes any requested top-level SLI/data bundle export, "
        "return before generating default plots, stats, and other post-analysis "
        "outputs. Default can be set locally with EXPORT_BUNDLE_EXIT_EARLY in "
        ".analyze.local.env."
    ),
)
g.add_argument(
    "--export-btw-rwd-return-leg-dist-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with mean between-reward return-leg distance by sync "
        "bucket + SLI for multi-group overlays."
    ),
)
g.add_argument(
    "--export-learner-metric-table",
    type=str,
    default=None,
    metavar="PREFIX",
    help=(
        "Write a strong/weak learner report using one fixed SLI cohort assignment. "
        "Repeated-radius DCTR and alignment metrics use the configured absolute "
        "circle pairs; standalone metrics are reported once each."
    ),
)
g.add_argument(
    "--learner-metric-table-sli-mode",
    choices=("mean", "final"),
    default="mean",
    help=(
        "Rank report cohorts by mean-window SLI (default: T2 SB2-5, >=3 valid "
        "buckets) or final T2 SB5 SLI. Metric pooling is configured separately."
    ),
)
g.add_argument(
    "--learner-metric-table-stats",
    choices=("legacy", "mixed"),
    default="legacy",
    help=(
        "Use descriptive repeated-radius/raw Welch statistics (legacy, default), "
        "or fly random-intercept mixed models with Holm-adjusted comparisons."
    ),
)
g.add_argument(
    "--learner-metric-table-training",
    type=int,
    default=2,
    help="Training used for all learner-table metrics (default: 2).",
)
g.add_argument(
    "--learner-metric-table-skip-first-sync-buckets",
    type=int,
    default=1,
    help="Number of initial metric sync buckets to skip (default: 1, i.e. start at SB2).",
)
g.add_argument(
    "--learner-metric-table-keep-first-sync-buckets",
    type=int,
    default=4,
    help="Number of metric sync buckets to retain after skipping (default: 4, i.e. SB2-5).",
)
g.add_argument(
    "--learner-metric-table-require-sb5",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Require the experimental fly to contain the final selected sync bucket "
        "before reporting a metric value (default: enabled)."
    ),
)
g.add_argument(
    "--learner-metric-table-circle-pairs-mm",
    type=str,
    default="3:5,8:10,13:15",
    metavar="INNER:OUTER,...",
    help="Absolute inner:outer circle pairs in mm (default: 3:5,8:10,13:15).",
)
g.add_argument(
    "--learner-metric-table-dctr-inner-delta-mm",
    type=float,
    default=4.0,
    help="Inner radial delta for the table's dual-circle turnback ratio (default: 4 mm).",
)
g.add_argument(
    "--learner-metric-table-dctr-outer-delta-mm",
    type=float,
    default=8.0,
    help="Outer radial delta for the table's dual-circle turnback ratio (default: 8 mm).",
)
g.add_argument(
    "--learner-metric-table-alignment-inner-radius-mm",
    type=float,
    default=3.0,
    help="Inner absolute radius for home-vector alignment episodes (default: 3 mm).",
)
g.add_argument(
    "--learner-metric-table-alignment-outer-radius-mm",
    type=float,
    default=5.0,
    help="Outer absolute radius for home-vector alignment episodes (default: 5 mm).",
)
g.add_argument(
    "--btw-rwd-return-leg-dist-sli-debug-bucket",
    type=str,
    default=None,
    metavar="TRN,BKT",
    help=(
        "Temporary debug output for between-reward return-leg distance SLI bundles: "
        "print raw per-fly values for the selected 1-based training and sync bucket, "
        'sorted largest-to-smallest. Example: "2,4".'
    ),
)
g.add_argument(
    "--btw-rwd-return-leg-dist-sli-debug-condition",
    choices=["exp", "ctrl", "both"],
    default="exp",
    help=(
        "Condition to print for --btw-rwd-return-leg-dist-sli-debug-bucket. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--btw-rwd-return-leg-dist-sli-debug-top-n",
    type=int,
    default=0,
    help=(
        "Limit --btw-rwd-return-leg-dist-sli-debug-bucket output to the top N finite "
        "rows per group/condition. 0 prints all rows. Default: %(default)s."
    ),
)
g.add_argument(
    "--between-reward-maxdist-sli-debug",
    action="store_true",
    help=(
        "Debug export of between-reward-maxdist+SLI bundle: print per-video finite "
        "counts and bucket inference warnings."
    ),
)
g.add_argument(
    "--between-reward-maxdist-exclude-wall-contact",
    action="store_true",
    help=(
        "When exporting between-reward-maxdist bundles, exclude any between-reward "
        "trajectory that contains wall contact from the sync-bucket mean."
    ),
)
g.add_argument(
    "--export-turnback-sli-bundle",
    type=str,
    default=None,
    help="Write a .npz bundle with turnback dual-circle ratio + SLI for multi-group overlays.",
)
g.add_argument(
    "--export-turnback-outer-radius-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write a .npz bundle with fixed-window turnback ratios as a function of "
        "outer-circle radius for multi-group overlays/stats."
    ),
)
g.add_argument(
    "--export-turn-prob-dist-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with per-video sharp-turn probability by distance "
        "for cached plotting of turn-probability panels."
    ),
)
g.add_argument(
    "--export-return-prob-outer-radius-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with the fraction of trajectories within radius "
        "as a function of outer-circle radius for multi-group overlays/stats."
    ),
)
g.add_argument(
    "--export-return-prob-excursion-bin-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with the fraction of reward-exit trajectories "
        "within radius as a function of realized max-excursion bins for "
        "multi-group overlays/stats."
    ),
)
g.add_argument(
    "--export-return-leg-tortuosity-excursion-bin-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with mean return-leg tortuosity of between-reward "
        "trajectories as a function of maximum-distance bins for multi-group "
        "overlays/stats."
    ),
)
g.add_argument(
    "--export-return-leg-tortuosity-excursion-bin-examples",
    type=str,
    default=None,
    metavar="DIR",
    help=(
        "Export the highest-tortuosity contributing return-leg trajectories in "
        "each maximum-distance bin, plus a CSV manifest, under DIR."
    ),
)
g.add_argument(
    "--export-post-wall-departure-tortuosity-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write a .npz bundle containing, for wall-contact between-reward "
        "trajectories, the per-fly mean path distance after final wall "
        "departure divided by direct distance to the reward-circle perimeter."
    ),
)
g.add_argument(
    "--export-post-wall-departure-tortuosity-examples",
    type=str,
    default=None,
    metavar="DIR",
    help=(
        "Export ranked trajectory images for the post-wall departure "
        "tortuosity metric, plus a CSV manifest, under DIR."
    ),
)
g.add_argument(
    "--export-turnback-excursion-bin-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with dual-circle turnback ratio as a function of "
        "outer-radius bins for multi-group overlays/stats."
    ),
)
g.add_argument(
    '--export-turnback-home-vector-alignment-sli-bundle',
    type=str,
    default=None,
    help=(
        "Write an .npz scalar-bar bundle with mean home-vector heading alignment "
        "at successful turnback re-entry episodes for multi-group overlays/stats."
    )
)
g.add_argument(
    "--export-turn-home-vector-alignment-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz scalar-bar bundle with per-turn improvement in "
        "reward-center home-vector heading alignment for behavior-state turns."
    ),
)
g.add_argument(
    "--export-turnback-home-vector-alignment-examples",
    type=str,
    default=None,
    metavar="DIR",
    help=(
        "Export ranked diagnostic images comparing endpoint, re-entry-mean, "
        "and border-mean heading estimates for successful turnback re-entry "
        "episodes, plus a CSV manifest, under DIR."
    ),
)
g.add_argument(
    "--turnback-outer-radius-trainings",
    type=str,
    default=None,
    help=(
        "Trainings to include in turnback-outer-radius exports, e.g. '2' or '2-3'. "
        "Default: all trainings."
    ),
)
g.add_argument(
    "--return-prob-outer-radius-trainings",
    type=str,
    default=None,
    help=(
        "Trainings to include in return-prob-outer-radius exports, e.g. '2' or "
        "'2-3'. Default: all trainings."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-trainings",
    type=str,
    default=None,
    help=(
        "Trainings to include in return-prob-excursion-bin exports, e.g. '2' or "
        "'2-3'. Default: all trainings."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-trainings",
    type=str,
    default=None,
    help=(
        "Trainings to include in return-leg-tortuosity excursion-bin exports, "
        "e.g. '2' or '2-3'. Default: all trainings."
    ),
)
g.add_argument(
    "--post-wall-departure-tortuosity-trainings",
    type=str,
    default=None,
    help=(
        "Trainings to include in post-wall departure tortuosity exports, e.g. "
        "'2' or '2-3'. Default: all trainings."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-trainings",
    type=str,
    default=None,
    help=(
        "Trainings to include in turnback-excursion-bin exports, e.g. '2' or "
        "'2-3'. Default: all trainings."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-trainings",
    type=str,
    default=None,
    help=(
        "Trainings to include in turnback-home-vector-alignment exports, "
        "e.g. '2' or '2-3'. Default: 2."
    )
)
g.add_argument(
    "--turn-home-vector-alignment-trainings",
    type=str,
    default=None,
    help=(
        "Trainings to include in turn home-vector alignment exports, e.g. "
        "'1,2' or '1-2'. Default: 1,2."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-include-pre",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Include a pre-training panel before the selected trainings for turn "
        "home-vector alignment exports. Default: enabled."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-turn-filter",
    choices=("all", "exclude_wall_contact"),
    default="all",
    help=(
        "Turn inclusion filter for turn home-vector alignment exports. "
        "Default: all."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-anchor",
    choices=("frame", "segment_midpoint"),
    default="frame",
    help=(
        "Anchor point for start/end home vectors in turn home-vector alignment. "
        "Default: frame."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-home-target",
    choices=("reward_center", "opposite_reward_center"),
    default="reward_center",
    help=(
        "Destination of the start/end home vectors. 'reward_center' uses the "
        "reward-circle center; 'opposite_reward_center' uses that point rotated "
        "180 degrees about the center of the fly's chamber floor. Default: "
        "reward_center."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-min-turns",
    type=int,
    default=1,
    help="Minimum eligible turns required for a fly to contribute to a panel. Default: 1.",
)
g.add_argument(
    "--turn-home-vector-alignment-value-modes",
    default="exp",
    help=(
        "Comma-separated bundle value modes: exp and/or exp_minus_yok. "
        "The latter subtracts each video's yoked-fly panel mean from its "
        "experimental-fly panel mean. Default: exp."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-skip-existing",
    action="store_true",
    help=(
        "Do not overwrite turn home-vector alignment bundle files that already "
        "exist. Missing value-mode, SLI-subset, or radial-bin bundles are still written."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-radius-range-mm",
    type=str,
    default=None,
    help=(
        "Optional radial distance band from reward-circle center for turn home-vector "
        "alignment exports, formatted as lo-hi or lo:hi in mm. A turn is included "
        "only when frames start-1 through stop+2 are fully within [lo, hi)."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-radius-ranges-mm",
    type=str,
    default=None,
    help=(
        "Optional comma-separated radial distance bands from reward-circle center "
        "for turn home-vector alignment exports, e.g. '3-5,8-10'. The export "
        "bundle path is suffixed with each band slug."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-radius-assignment",
    choices=("full_containment", "max_distance_point"),
    default="full_containment",
    help=(
        "How turns are assigned to radial distance bands. 'full_containment' "
        "requires every frame from start-1 through stop+2 to lie in the band; "
        "'max_distance_point' assigns the turn according to the maximum radial "
        "distance over that span. Default: full_containment."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-sli-group",
    choices=["all", "top", "bottom"],
    default="all",
    help=(
        "Restrict turn home-vector alignment export to all flies, top-SLI flies, "
        "or bottom-SLI flies. Top/bottom groups are defined by the standard "
        "best/worst SLI selection options."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-sli-groups",
    type=str,
    default=None,
    help=(
        "Optional comma-separated SLI groups to export in one loaded run for "
        "turn home-vector alignment, e.g. 'all,top,bottom'. Output bundle paths "
        "are suffixed for non-all groups."
    ),
)
g.add_argument(
    '--turnback-home-vector-alignment-sli-group',
    choices=["all", "top", "bottom"],
    default="all",
    help=(
        "Restrict turnback home-vector alignment export to all flies, top-SLI "
        "flies, or bottom-SLI flies. Top/bottom groups are defined by the "
        "standard best/worst SLI selection options."
    )
)
g.add_argument(
    "--turnback-outer-radius-outer-radii-mm",
    type=str,
    default=None,
    help=(
        "Comma-separated outer-circle radii from reward-circle center (mm) for "
        "the turnback-outer-radius export, e.g. '15.5,16,16.5,17'."
    ),
)
g.add_argument(
    "--turnback-outer-radius-outer-deltas-mm",
    type=str,
    default=None,
    help=(
        "Deprecated: comma-separated outer-circle radius paddings (mm) for the turnback-outer-"
        "radius export, e.g. '0.5,1.0,1.5,2.0'."
    ),
)
g.add_argument(
    "--return-prob-outer-radius-outer-radii-mm",
    type=str,
    default=None,
    help=(
        "Comma-separated outer-circle radii from reward-circle center (mm) for "
        "the return-prob-outer-radius export, e.g. '15.5,16,16.5,17'."
    ),
)
g.add_argument(
    "--return-prob-outer-radius-outer-deltas-mm",
    type=str,
    default=None,
    help=(
        "Deprecated: comma-separated outer-circle radius paddings (mm) for the return-prob-"
        "outer-radius export, e.g. '0.5,1.0,1.5,2.0'."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-radii-mm",
    type=str,
    default=None,
    help=(
        "Comma-separated radial distance bin edges from reward-circle center (mm) "
        "for the return-prob-excursion-bin export. Use 'inf' as the final edge "
        "for an open-ended upper bin resolved to the maximum observed distance, "
        "e.g. '17,23,31,inf'."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-edges-mm",
    type=str,
    default=None,
    help=(
        "Deprecated: comma-separated bin edges (mm beyond reward-circle radius) for the "
        "return-prob-excursion-bin export. Use 'inf' as the final edge for an "
        "open-ended upper bin resolved to the maximum observed excursion, "
        "e.g. '2,8,16,inf'."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-radii-mm",
    type=str,
    default=None,
    help=(
        "Comma-separated radial distance bin edges from reward-circle center (mm) "
        "for the return-leg-tortuosity excursion-bin export."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-edges-mm",
    type=str,
    default=None,
    help=(
        "Deprecated: comma-separated bin edges in mm beyond reward-circle radius "
        "for the return-leg-tortuosity excursion-bin export."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-radius-pairs-mm",
    type=str,
    default=None,
    help=(
        "Optional independent radial distance ranges from reward-circle center, "
        "e.g. '17:19,22:24,27:29'."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-binning-mode",
    choices=["absolute_distance", "per_fly_quartile"],
    default="absolute_distance",
    help=(
        "Bin trajectories by fixed absolute maximum-distance ranges or by four "
        "equal-count maximum-distance quartiles calculated independently for "
        "each fly. Quartile mode does not use radius-edge options and requires "
        "--return-leg-tortuosity-excursion-bin-top-fraction 1.0. Default: "
        "%(default)s."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-pairs-mm",
    type=str,
    default=None,
    help=(
        "Deprecated: independent ranges in mm beyond reward-circle radius, "
        "e.g. '3:5,8:10,13:15'."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-radii-mm",
    type=str,
    default=None,
    help=(
        "Comma-separated outer-radius bin edges from reward-circle center (mm) "
        "for the turnback-excursion-bin export. Use 'inf' as the final edge for "
        "an open-ended upper bin resolved to the maximum observed distance, "
        "e.g. '17,23,31,inf'."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-edges-mm",
    type=str,
    default=None,
    help=(
        "Deprecated: comma-separated outer-radius bin edges (mm beyond reward-circle radius) "
        "for the turnback-excursion-bin export. Use 'inf' as the final edge for "
        "an open-ended upper bin resolved to the maximum observed excursion, "
        "e.g. '2,8,16,inf'."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-radius-pairs-mm",
    type=str,
    default=None,
    help=(
        "Optional comma-separated independent inner:outer radius pairs from "
        "reward-circle center (mm) for the turnback-excursion-bin export, "
        "e.g. '17:19,21:23,29:31'. When provided, this replaces "
        "--turnback-excursion-bin-radii-mm and computes one fixed dual-circle "
        "turnback ratio per pair."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-pairs-mm",
    type=str,
    default=None,
    help=(
        "Deprecated: optional comma-separated independent inner:outer radius-delta pairs "
        "(mm beyond reward-circle radius) for the turnback-excursion-bin export, "
        "e.g. '2:4,6:8,14:16'. When provided, this replaces "
        "--turnback-excursion-bin-edges-mm and computes one fixed dual-circle "
        "turnback ratio per pair."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-inner-radius-mm",
    type=float,
    default=None,
    help=(
        "Optional absolute inner radius in mm for turnback-home-vector-alignment "
        "episode geometry. Defaults to the shared turnback inner-radius setting, "
        "or reward radius plus inner delta."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-inner-delta-mm",
    type=float,
    default=None,
    help=(
        "Optional inner radius delta in mm relative to the reward circle for "
        "turnback-home-vector-alignment episode geometry. Defaults to the shared "
        "turnback inner delta, or 0."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-outer-radius-mm",
    type=float,
    default=None,
    help=(
        "Optional absolute outer radius in mm for turnback-home-vector-alignment "
        "episode geometry. Defaults to the shared turnback outer-radius setting, "
        "if provided."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-outer-delta-mm",
    type=float,
    default=None,
    help=(
        "Optional outer radius delta in mm relative to the reward circle for "
        "turnback-home-vector-alignment episode geometry. Defaults to the shared "
        "turnback outer delta, or 2."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-border-width-mm",
    type=float,
    default=None,
    help=(
        "Border width in mm passed to the turnback episode detector for "
        "turnback-home-vector-alignment. Defaults to the shared turnback border "
        "width, or 0.1."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-inner-radius-offset-px",
    type=float,
    default=None,
    help=(
        "Pixel offset applied to the inner radius for turnback-home-vector-alignment "
        "episode geometry. Defaults to the shared turnback inner-radius offset, or 0."
    ),
)
g.add_argument(
    "--turnback-outer-radius-skip-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket skip for turnback-outer-radius "
        "bundles. Defaults to --skip-first-sync-buckets."
    ),
)
g.add_argument(
    "--return-prob-outer-radius-skip-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket skip for return-prob-outer-radius "
        "bundles. Defaults to --skip-first-sync-buckets."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-skip-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket skip for return-prob-excursion-bin "
        "bundles. Defaults to --skip-first-sync-buckets."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-skip-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket skip for return-leg-tortuosity "
        "excursion-bin bundles. Defaults to --skip-first-sync-buckets."
    ),
)
g.add_argument(
    "--post-wall-departure-tortuosity-skip-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket skip for post-wall departure "
        "tortuosity. Defaults to --skip-first-sync-buckets."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-skip-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket skip for turnback-excursion-bin "
        "bundles. Defaults to --skip-first-sync-buckets."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-skip-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket skip for turnback-home-vector-alignment "
        "bundles. Default: 1."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-skip-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket skip for turn home-vector alignment "
        "bundles. Defaults to --skip-first-sync-buckets."
    ),
)
g.add_argument(
    "--turnback-outer-radius-keep-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket cap for turnback-outer-radius "
        "bundles. Defaults to --keep-first-sync-buckets."
    ),
)
g.add_argument(
    "--return-prob-outer-radius-keep-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket cap for return-prob-outer-radius "
        "bundles. Defaults to --keep-first-sync-buckets."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-keep-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket cap for return-prob-excursion-bin "
        "bundles. Defaults to --keep-first-sync-buckets."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-keep-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket cap for return-leg-tortuosity "
        "excursion-bin bundles. Defaults to --keep-first-sync-buckets."
    ),
)
g.add_argument(
    "--post-wall-departure-tortuosity-keep-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket cap for post-wall departure "
        "tortuosity. Defaults to --keep-first-sync-buckets."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-keep-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket cap for turnback-excursion-bin "
        "bundles. Defaults to --keep-first-sync-buckets."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-keep-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket cap for turnback-home-vector-alignment "
        "bundles. Default: 4."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-keep-first-sync-buckets",
    type=int,
    default=None,
    help=(
        "Optional export-specific sync-bucket cap for turn home-vector alignment "
        "bundles. Defaults to --keep-first-sync-buckets."
    ),
)
g.add_argument(
    "--turnback-outer-radius-last-sync-buckets",
    type=int,
    default=0,
    help=(
        "After training selection and optional skip/keep trimming, keep only the "
        "last K sync buckets per training for turnback-outer-radius bundles. "
        "Use 0 for no tail restriction."
    ),
)
g.add_argument(
    "--return-prob-outer-radius-last-sync-buckets",
    type=int,
    default=0,
    help=(
        "After training selection and optional skip/keep trimming, keep only the "
        "last K sync buckets per training for return-prob-outer-radius bundles. "
        "Use 0 for no tail restriction."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-last-sync-buckets",
    type=int,
    default=0,
    help=(
        "After training selection and optional skip/keep trimming, keep only the "
        "last K sync buckets per training for return-prob-excursion-bin bundles. "
        "Use 0 for no tail restriction."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-last-sync-buckets",
    type=int,
    default=0,
    help=(
        "After training selection and optional skip/keep trimming, keep only the "
        "last K sync buckets per training for turnback-excursion-bin bundles. "
        "Use 0 for no tail restriction."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-last-sync-buckets",
    type=int,
    default=None,
    help=(
        "After training selection and optional skip/keep trimming, keep only the "
        "last K sync buckets per training for turnback-home-vector-alignment bundles. "
        "Default: 0, meaning no tail restriction."
    ),
)
g.add_argument(
    "--turn-home-vector-alignment-last-sync-buckets",
    type=int,
    default=None,
    help=(
        "After training selection and optional skip/keep trimming, keep only the "
        "last K sync buckets per training for turn home-vector alignment bundles. "
        "Default: 0, meaning no tail restriction."
    ),
)
g.add_argument(
    "--return-prob-outer-radius-exclude-wall-contact",
    action="store_true",
    help=(
        "For return-prob-outer-radius exports, discard reward-exit episodes "
        "whose frame span overlaps wall contact."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-exclude-wall-contact",
    action="store_true",
    help=(
        "For return-prob-excursion-bin exports, discard reward-exit episodes "
        "whose frame span overlaps wall contact."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-exclude-wall-contact",
    action="store_true",
    help=(
        "Discard between-reward trajectories whose frame span overlaps wall "
        "contact."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-exclude-wall-contact-frames",
    action="store_true",
    help=(
        "Keep trajectories containing wall contact, but omit traveled-distance "
        "steps whose endpoint frames include wall contact. The original global "
        "maximum-distance denominator is retained."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-exclude-nonwalking-frames",
    action="store_true",
    help="Compute return-leg tortuosity after dropping nonwalking frames.",
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-min-walk-frames",
    type=int,
    default=2,
    help="Minimum kept frames required for return-leg tortuosity.",
)
g.add_argument(
    "--post-wall-departure-tortuosity-exclude-nonwalking-frames",
    action="store_true",
    help="Drop nonwalking frames from post-wall departure path distance.",
)
g.add_argument(
    "--post-wall-departure-tortuosity-min-walk-frames",
    type=int,
    default=2,
    help="Minimum kept frames required after final wall departure.",
)
g.add_argument(
    "--post-wall-departure-tortuosity-min-direct-distance-mm",
    type=float,
    default=0.0,
    help=(
        "Exclude departures whose direct distance to the reward-circle "
        "perimeter is at or below this value. Default: %(default)s."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-min-radius-mm",
    type=float,
    default=0.0,
    help="Minimum radius for path_over_max_radius return-leg tortuosity.",
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-min-displacement-mm",
    type=float,
    default=0.0,
    help="Minimum displacement for displacement-based tortuosity modes.",
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-metric-mode",
    choices=[
        "path_over_max_radius",
        "path_over_displacement",
        "straightness",
        "excess_path",
    ],
    default="path_over_max_radius",
    help="Return-leg tortuosity definition. Default: %(default)s.",
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-return-start-mode",
    choices=["global_max", "post_last_wall_max"],
    default="global_max",
    help=(
        "How to define the return-leg start. 'global_max' uses the full-episode "
        "maximum distance. 'post_last_wall_max' keeps the episode but starts at "
        "the maximum distance after its final wall-contact frame. Default: "
        "%(default)s."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-top-fraction",
    type=float,
    default=1.0,
    help=(
        "Within each fly and distance bin, average only the highest-tortuosity "
        "fraction of valid trajectories. Uses rank-based selection with "
        "ceil(fraction * n); 1.0 preserves the ordinary mean. Default: %(default)s."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-examples-per-bin",
    type=int,
    default=6,
    help="Number of ranked trajectory images to export per group and bin.",
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-examples-max-per-fly",
    type=int,
    default=0,
    help=(
        "Optional maximum examples from one fly in each group/bin; 0 disables "
        "the cap. Default: %(default)s."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-examples-role",
    choices=["exp", "ctrl", "both"],
    default="exp",
    help="Trajectory role to include in the diagnostic gallery. Default: %(default)s.",
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-examples-zoom-radius-mm",
    type=float,
    default=None,
    help=(
        "Reward-centered zoom radius for diagnostic images. By default each bin "
        "uses its upper edge plus 1 mm; use 0 for the full arena."
    ),
)
g.add_argument(
    "--post-wall-departure-tortuosity-examples-num",
    type=int,
    default=12,
    help="Total ranked trajectory images to export. Default: %(default)s.",
)
g.add_argument(
    "--post-wall-departure-tortuosity-examples-max-per-fly",
    type=int,
    default=1,
    help=(
        "Maximum ranked images from one fly; 0 disables the cap. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--post-wall-departure-tortuosity-examples-role",
    choices=["exp", "ctrl", "both"],
    default="exp",
    help="Trajectory role to include in the diagnostic gallery. Default: %(default)s.",
)
g.add_argument(
    "--post-wall-departure-tortuosity-examples-zoom-radius-mm",
    type=float,
    default=None,
    help=(
        "Reward-centered zoom radius for diagnostic images; unset or 0 uses "
        "the full arena."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-exclude-wall-contact",
    action="store_true",
    help=(
        "For turnback-excursion-bin exports, discard episodes whose frame span "
        "overlaps wall contact."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-exclude-wall-contact",
    action="store_true",
    help=(
        "For turnback-home-vector-alignment exports, discard successful re-entry "
        "episodes whose frame span overlaps wall contact."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-exclude-sampling-boundary-crossings",
    action="store_true",
    help=(
        "For averaged turnback-home-vector-alignment heading estimators, discard "
        "episodes where the before or after sampled frame set straddles the "
        "effective inner-circle turnback boundary."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-window-radius-frames",
    type=int,
    default=2,
    help=(
        "Symmetric frame radius used to estimate re-entry heading from x/y "
        "displacement. With the default mean estimator, frames event-radius "
        "through event-1 are averaged and compared with frames event through "
        "event+radius-1, symmetrically around the circle-border crossing. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-heading-estimator",
    choices=[
        "mean",
        "adaptive_mean_one_point",
        "one_point",
        "reentry_mean",
        "endpoint",
    ],
    default="mean",
    help=(
        "Heading estimator for turnback-home-vector-alignment. 'mean' uses "
        "the displacement between average pre- and post-border-crossing "
        "positions. 'adaptive_mean_one_point' uses 'mean' unless the mean "
        "sampler crosses the inner boundary within its before/after sample "
        "sets, then falls back to 'one_point'. 'one_point' uses the one-frame "
        "symmetric crossing vector from event-1 to event. 'reentry_mean' "
        "preserves the earlier event-centered mean that excludes the event "
        "frame. 'endpoint' preserves the original single pre/post endpoint "
        "displacement. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-home-vector-anchor",
    choices=["intersection", "reentry"],
    default="intersection",
    help=(
        "Home-vector anchor for turnback-home-vector-alignment. 'intersection' "
        "uses the intersection of the re-entry path segment with the effective "
        "inner turnback-circle boundary. 'reentry' preserves the earlier "
        "behavior using the fly position at the re-entry frame. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-max-interpolated-heading-frames",
    type=int,
    default=0,
    help=(
        "Optional maximum number of sampled heading frames that may have been "
        "interpolated from lost tracking. Use a negative value to allow any "
        "number. For the default two-frame-per-side sampler, 1 allows at most "
        "one interpolated sample among the heading frames. Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-examples-num",
    type=int,
    default=24,
    help=(
        "Total ranked turnback home-vector alignment diagnostic images to "
        "export. Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-examples-max-per-fly",
    type=int,
    default=4,
    help=(
        "Maximum diagnostic images from one fly; 0 disables the cap. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-examples-rank-mode",
    choices=[
        "border_minus_endpoint",
        "abs_border_minus_endpoint",
        "border_minus_one_point",
        "abs_border_minus_one_point",
        "border_minus_reentry_mean",
        "abs_border_minus_reentry_mean",
        "random",
    ],
    default="border_minus_endpoint",
    help=(
        "How to rank turnback home-vector alignment diagnostic images. "
        "'border_minus_endpoint' preserves the original ranking; "
        "'border_minus_one_point' prioritizes cases where the border-anchored "
        "mean exceeds the one-point symmetric estimate; "
        "'border_minus_reentry_mean' prioritizes cases where the border-anchored "
        "mean exceeds the re-entry-anchored mean. The abs_* modes rank by "
        "absolute disagreement. 'random' uniformly samples from eligible "
        "episodes using --turnback-home-vector-alignment-examples-random-seed. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-examples-random-seed",
    type=int,
    default=1,
    help=(
        "Random seed used when --turnback-home-vector-alignment-examples-rank-mode "
        "is random. Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-home-vector-alignment-examples-sampling-boundary-crossing-filter",
    choices=["all", "crossing", "noncrossing"],
    default="all",
    help=(
        "Restrict turnback home-vector diagnostic examples by whether the active "
        "averaged heading estimator's before/after sampled frame set crosses "
        "the effective inner-circle turnback boundary. Use 'crossing' to inspect "
        "episodes removed by --turnback-home-vector-alignment-exclude-sampling-"
        "boundary-crossings. Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-outer-radius-debug",
    action="store_true",
    help=(
        "Debug export of turnback-outer-radius+SLI bundle: print selected windows, "
        "radii, and per-video finite/count summaries."
    ),
)
g.add_argument(
    "--return-prob-outer-radius-debug",
    action="store_true",
    help=(
        "Debug export of return-prob-outer-radius+SLI bundle: print selected "
        "windows, radii, and per-video count summaries."
    ),
)
g.add_argument(
    "--return-prob-outer-radius-debug-episodes-csv",
    type=str,
    default=None,
    help=(
        "Optional sidecar CSV for return-prob-outer-radius exports. Writes one "
        "row per selected reward-anchored excursion episode, including outcome, "
        "radius geometry, wall-overlap status, and start/outcome positions when "
        "available."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-debug",
    action="store_true",
    help=(
        "Debug export of turnback-excursion-bin+SLI bundle: print selected "
        "windows, bins, and per-video count summaries."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-debug-episodes-csv",
    type=str,
    default=None,
    help=(
        "Optional sidecar CSV for turnback-excursion-bin fixed pair-mode exports. "
        "Writes one row per selected dual-circle episode, including event indices, "
        "turnback outcome, reward circle geometry, resolved inner/outer radii, "
        "and start/outcome positions."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-min-walking-fraction",
    type=float,
    default=0.0,
    help=(
        "Minimum fraction of episode frames where Trajectory.walking is true "
        "for a turnback-excursion-bin episode to be included. Use 0 to disable "
        "this filter. Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-require-home-vector-alignment",
    action="store_true",
    help=(
        "For fixed pair-mode turnback-excursion-bin exports, count a successful "
        "inner re-entry only when the theta-derived orientation/home-vector cosine is at least "
        "--turnback-excursion-bin-home-vector-alignment-threshold. The "
        "denominator remains all eligible inner-exit episodes."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-home-vector-alignment-threshold",
    type=float,
    default=0.0,
    help=(
        "Minimum theta-derived orientation/home-vector cosine required when "
        "--turnback-excursion-bin-require-home-vector-alignment is enabled. "
        "Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-home-vector-alignment-window-radius-frames",
    type=int,
    default=2,
    help=(
        "Deprecated compatibility option; the turnback-excursion-bin "
        "home-vector alignment filter now uses Trajectory.theta at the episode "
        "event frame. Default: "
        "%(default)s."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-home-vector-alignment-heading-estimator",
    choices=[
        "mean",
        "adaptive_mean_one_point",
        "one_point",
        "reentry_mean",
        "endpoint",
    ],
    default="mean",
    help=(
        "Deprecated compatibility option; the turnback-excursion-bin "
        "home-vector alignment filter now uses Trajectory.theta. Default: "
        "%(default)s."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-home-vector-alignment-home-vector-anchor",
    choices=["intersection", "reentry"],
    default="intersection",
    help=(
        "Deprecated compatibility option; the turnback-excursion-bin "
        "home-vector alignment filter anchors the home vector at the episode "
        "event frame. Default: %(default)s."
    ),
)
g.add_argument(
    "--turnback-excursion-bin-home-vector-alignment-max-interpolated-heading-frames",
    type=int,
    default=1,
    help=(
        "Deprecated compatibility option; the turnback-excursion-bin "
        "home-vector alignment filter now uses Trajectory.theta. Use -1 for no "
        "limit. Default: %(default)s."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-debug",
    action="store_true",
    help=(
        "Debug export of return-prob-excursion-bin+SLI bundle: print selected "
        "windows, bins, and per-video count summaries."
    ),
)
g.add_argument(
    "--return-leg-tortuosity-excursion-bin-debug",
    action="store_true",
    help="Print per-video segment counts for the new excursion-bin export.",
)
g.add_argument(
    "--return-prob-reward-radius-mm",
    type=float,
    default=None,
    help=(
        "Reward-circle classification radius from reward-circle center (mm) for "
        "the fraction-within-radius metric."
    ),
)
g.add_argument(
    "--return-prob-reward-delta-mm",
    type=float,
    default=None,
    help=(
        "Deprecated: padding (mm) added to reward-circle radius for the "
        "fraction-within-radius metric."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-reward-radius-mm",
    type=float,
    default=None,
    help=(
        "Reward-circle classification radius from reward-circle center (mm) for "
        "the excursion-bin fraction-within-radius metric."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-reward-delta-mm",
    type=float,
    default=None,
    help=(
        "Deprecated: padding (mm) added to reward-circle radius for the "
        "excursion-bin fraction-within-radius metric."
    ),
)
g.add_argument(
    "--return-prob-border-width-mm",
    type=float,
    default=0.1,
    help=(
        "Border thickness (mm) used for in-circle classification in the "
        "fraction-within-radius metric."
    ),
)
g.add_argument(
    "--return-prob-excursion-bin-border-width-mm",
    type=float,
    default=0.1,
    help=(
        "Border thickness (mm) used for in-circle classification in the "
        "excursion-bin fraction-within-radius metric."
    ),
)
g.add_argument(
    "--export-weaving-sli-bundle",
    type=str,
    default=None,
    help="Write an .npz bundle with weaving-per-exit ratio by sync bucket + SLI for multi-group overlays.",
)
g.add_argument(
    "--export-lgturn-startdist-sli-bundle",
    type=str,
    default=None,
    help="Write an .npz bundle with sync-bucket mean large-turn start distance + SLI for multi-group overlays.",
)
g.add_argument(
    "--export-reward-lgturn-pathlen-sli-bundle",
    type=str,
    default=None,
    help="Write an .npz bundle with reward-anchored large-turn path length + SLI for multi-group overlays.",
)
g.add_argument(
    "--export-reward-lv-sli-bundle",
    type=str,
    default=None,
    help="Write an .npz bundle with reward timing local variation + SLI for multi-group overlays.",
)
g.add_argument(
    "--export-speed-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with mean speed by sync bucket + SLI for "
        "multi-group overlays."
    ),
)
g.add_argument(
    "--reward-lgturn-pathlen-sli-debug",
    action="store_true",
    help="Debug export of reward-lgturn-pathlen+SLI bundle.",
)
g.add_argument(
    "--lgturn-startdist-sli-debug",
    action="store_true",
    help=(
        "Debug export of large-turn-startdist+SLI bundle: print inferred bucket plan, "
        "per-video presence/shape check, and finite counts."
    ),
)
g.add_argument(
    "--turnback-sli-debug",
    action="store_true",
    help=(
        "Debug export of turnback+SLI bundle: print inferred bucket plan, "
        "per-video presence/shape check, and finite counts."
    ),
)
g.add_argument(
    "--export-agarose-sli-bundle",
    type=str,
    default=None,
    help=(
        "Write an .npz bundle with experimental and yoked-control agarose "
        "dual-circle avoidance ratios + SLI for multi-group overlays. The "
        "yoked arrays are always included when present."
    ),
)
g.add_argument(
    "--agarose-sli-debug",
    action="store_true",
    help=(
        "Debug export of agarose+SLI bundle: print inferred bucket plan, "
        "per-video presence/shape check, and finite counts."
    ),
)
g.add_argument(
    "--agarose-sli-include-pre",
    action="store_true",
    help=(
        "When exporting agarose+SLI bundles, also store both the experiment-wide "
        "last-10-minute pre-training agarose metrics and the per-training last-10-minute "
        "pre windows immediately preceding each training."
    ),
)
g.add_argument(
    "--export-wallpct-sli-bundle",
    type=str,
    default=None,
    help="Write an .npz bundle with per-video SLI and %% time contacting wall "
    "per sync bucket (used for cross-run plots with optional SLI filtering).",
)
g.add_argument(
    "--export-group-label",
    type=str,
    default=None,
    help="Optional label stored in the exported bundle (overrides groupLabels/group index).",
)
g.add_argument(
    "--default-between-reward-sli-condition",
    choices=["exp", "ctrl", "exp_minus_ctrl"],
    default="exp",
    help=(
        "For the default one-shot between-reward SLI-bracketed plots emitted by analyze.py, "
        "choose which condition to show: experimental ('exp'), yoked ('ctrl'), or "
        "experimental minus yoked ('exp_minus_ctrl')."
    ),
)
g.add_argument(
    "--com-sli-debug",
    action="store_true",
    help="Emit comprehensive debug summaries for COM+SLI export/plot pipeline.",
)

g = p.add_argument_group('rt-trx "debug"')
g.add_argument(
    "--shTI", dest="showTrackIssues", action="store_true", help="show tracking issues"
)
g.add_argument(
    "--shRM",
    dest="showRewardMismatch",
    action="store_true",
    help="show mismatch between calculated and actual rewards "
    + "(typically due to dropped frames in rt-trx.py)",
)
g.add_argument(
    "--dlyCk",
    dest="delayCheckMult",
    type=float,
    metavar="F",
    nargs="?",
    const=3,
    default=None,
    help='check delay between response and "LED on," using the given '
    + 'standard deviation multiplier to set the "LED on" threshold '
    + "(default: %(const)s)",
)
g.add_argument(
    "--log-fly-grps",
    action="store_true",
    help="Output the members (video filename + fly number) of fly groups, e.g., "
    '"strong" or "fast" learners, top/bottom SLI percentiles, etc.',
)
g.add_argument(
    "--dump-sli-cohorts",
    nargs="?",
    const="logs/sli_cohorts",
    default=None,
    metavar="DIR",
    help=(
        "Write three sorted fly lists for debugging SLI sample-size differences: "
        "finite T2 SB5 SLI, finite T2 SLI AUC, and the exact finite pairs in the "
        "rewards-per-distance vs SLI correlation. With no DIR, writes under "
        "logs/sli_cohorts."
    ),
)
g.add_argument(
    "--dump-large-turn-exits",
    action="store_true",
    help=(
        "Dump per-video/per-fly reward-circle exits and whether each is associated "
        "with an accepted large turn."
    ),
)
g.add_argument(
    "--exit-events-csv",
    default=None,
    help="Path to exit-event CSV; if set, export stitched annotated event images.",
)
g.add_argument(
    "--exit-events-outdir",
    default="exports/exit_events",
    help="Output directory for annotated exit event images.",
)
g.add_argument(
    "--exit-events-include-pre-training",
    action="store_true",
    help="Include rows with trn_range_idx == 0 (pre-training). Default: skip them.",
)
g.add_argument(
    "--exit-events-max-frames",
    type=int,
    default=40,
    help="Max tiles per event (uniformly subsampled if exceeded).",
)
g.add_argument(
    "--exit-events-stride",
    type=int,
    default=1,
    help="Frame stride within each event window (before max-frames cap).",
)
g.add_argument(
    "--exit-events-nc",
    type=int,
    default=10,
    help="Number of columns in the stitched grid.",
)
g.add_argument(
    "--exit-events-d",
    type=int,
    default=10,
    help="Pixel spacing between tiles in the stitched grid.",
)
g.add_argument(
    "--exit-events-resize",
    type=float,
    default=None,
    help="Resize factor applied to tiles before stitching (e.g., 0.5, 2.0).",
)
g.add_argument(
    "--exit-events-crop-radius-px",
    type=int,
    default=None,
    help="Crop radius around the fly in pixels (tile size = 2r × 2r)",
)
g.add_argument(
    "--exit-events-no-headers",
    action="store_true",
    help="Do not label tiles with frame indices.",
)
g.add_argument(
    "--reward-turn-debug",
    action="store_true",
    help="Sanity check reward-anchored large turns: print a few windows and validate bounds.",
)
g.add_argument(
    "--agarose-dual-circle-debug-csv",
    default=None,
    help=(
        "Optional CSV path for one-row-per-episode agarose dual-circle debug output, "
        "including exact frame ranges and pre/training/bucket assignments."
    ),
)
g.add_argument(
    "--agarose-dual-circle-debug-context-sec",
    type=float,
    default=2.0,
    help=(
        "Seconds of context to include before/after each agarose dual-circle episode "
        "in the debug CSV frame suggestions (default: %(default)s)."
    ),
)
g.add_argument(
    "--agarose-dual-circle-debug-images-dir",
    default=None,
    help=(
        "Optional directory for annotated examples of actual dual-circle episodes, "
        "including the trajectory and entry vector used by the wall-facing filter."
    ),
)
g.add_argument(
    "--agarose-dual-circle-debug-max-images",
    type=int,
    default=12,
    help="Maximum number of annotated dual-circle episode images (default: %(default)s).",
)
g.add_argument(
    "--agarose-dual-circle-debug-training-index",
    type=int,
    default=None,
    help=(
        "Optional one-based training index used to select debug images from sync "
        "buckets (for example, 2 for training 2)."
    ),
)
g.add_argument(
    "--agarose-dual-circle-debug-sync-bucket-start-index",
    type=int,
    default=None,
    help="Optional one-based first sync bucket to include in debug images.",
)
g.add_argument(
    "--agarose-dual-circle-debug-sync-bucket-end-index",
    type=int,
    default=None,
    help="Optional one-based last sync bucket to include in debug images (inclusive).",
)
g.add_argument("--timeit", action="store_true", help="log stats of processing times")

g = p.add_argument_group("specialized files and player")
g.add_argument(
    "--ann", dest="annotate", action="store_true", help="write annotated video"
)
g.add_argument(
    "--jaabaOut",
    dest="jaabaOut",
    action="store_true",
    help="write JAABA-compatible trajectory file",
)
g.add_argument(
    "--orient",
    dest="chooseOrientations",
    action="store_true",
    help="resolve head-tail orientations",
)
g.add_argument(
    "--circle",
    dest="circle",
    action="store_true",
    help="analyze trajectories for circular, pivoting, and turning motion "
    + "(defaults to heuristic algorithm), including turn direction and radius",
)
g.add_argument(
    "--jab",
    dest="useJAABA",
    action="store_true",
    help="use JAABA algorithm for circular motion analysis",
)
g.add_argument(
    "--circlePredictFile",
    dest="circlePredictFile",
    default=CircularMotionDetector.CIRCLE_PREDICT_FILE,
    metavar="file.jab",
    help=".jab file inside JAABA/data directory to use for circular analysis",
)
g.add_argument(
    "--mat",
    dest="matFile",
    action="store_true",
    help="write MATLAB file (see yanglab Wiki for fields)",
)
g.add_argument("--play", dest="play", action="store_true", help="play annotated video")


def _argv_option_present(argv, option_name: str) -> bool:
    prefix = option_name + "="
    return any(arg == option_name or arg.startswith(prefix) for arg in argv)


_COM_OPTIONS_NOTICE_EMITTED = False


def _normalize_com_options(opts, argv=None):
    """Keep deprecated COM CLI flags from reintroducing obsolete calculation paths."""
    global _COM_OPTIONS_NOTICE_EMITTED
    argv = sys.argv[1:] if argv is None else list(argv)
    emit_notice = not _COM_OPTIONS_NOTICE_EMITTED
    if emit_notice and _argv_option_present(argv, "--com-per-segment"):
        print(
            "[COM] NOTE: --com-per-segment is deprecated and ignored; COM is "
            "always computed per between-reward segment."
        )
    if emit_notice and _argv_option_present(argv, "--com-per-segment-agg"):
        requested = str(getattr(opts, "com_per_segment_agg", "")).strip().lower()
        if requested != "mean_magnitude":
            print(
                "[COM] NOTE: --com-per-segment-agg is deprecated and ignored; "
                "COM sync-bucket values always use mean_magnitude aggregation."
            )
    _COM_OPTIONS_NOTICE_EMITTED = True

    opts.com_per_segment = True
    opts.com_per_segment_agg = "mean_magnitude"


opts = p.parse_args()
if opts.hm_map_export and not opts.hm:
    p.error("--hm-map-export requires --pltHm")
if opts.hm_map_export and opts.bg is not None:
    p.error("--hm-map-export does not support chamber backgrounds (--bg)")
if any(getattr(opts, name, None) for name in (
    "hm_pair_export", "hm_pair_manifest", "hm_pair_side", "hm_pair_before_report",
    "hm_pair_after_report", "hm_pair_audit",
)) and not opts.hm:
    p.error("Heatmap pairing options require --pltHm")
_normalize_com_options(opts)
if opts.timeit:
    start_t = timeit.default_timer()

# - - -


def _normalize_learner_metric_table_options(opts):
    """Apply explicit report defaults before per-video calculations begin."""
    if not getattr(opts, "export_learner_metric_table", None):
        return

    # Cohort selection is resolved on a local copy by the exporter. Report
    # selection must not override the SLI policy of other requested outputs.
    if not hasattr(opts, "top_sli_fraction"):
        opts.top_sli_fraction = 0.2
    if not hasattr(opts, "bottom_sli_fraction"):
        opts.bottom_sli_fraction = 0.5

    metric_training = int(getattr(opts, "learner_metric_table_training", 2) or 2)
    metric_skip = int(
        getattr(opts, "learner_metric_table_skip_first_sync_buckets", 1) or 0
    )
    metric_keep = int(
        getattr(opts, "learner_metric_table_keep_first_sync_buckets", 4) or 0
    )
    if metric_training < 1:
        raise SystemExit("--learner-metric-table-training must be at least 1")
    if metric_skip < 0:
        raise SystemExit(
            "--learner-metric-table-skip-first-sync-buckets cannot be negative"
        )
    if metric_keep < 1:
        raise SystemExit(
            "--learner-metric-table-keep-first-sync-buckets must be at least 1"
        )

    try:
        parse_circle_pairs_mm(
            getattr(opts, "learner_metric_table_circle_pairs_mm", None)
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    # Retain the legacy single-pair options below for CLI compatibility.  The
    # learner report itself now uses the absolute multi-pair option above.
    inner_delta = float(
        getattr(opts, "learner_metric_table_dctr_inner_delta_mm", 4.0)
    )
    outer_delta = float(
        getattr(opts, "learner_metric_table_dctr_outer_delta_mm", 8.0)
    )
    if inner_delta < 0 or outer_delta <= inner_delta:
        raise SystemExit(
            "learner-table DCTR radii require 0 <= inner delta < outer delta"
        )

    alignment_inner = float(
        getattr(opts, "learner_metric_table_alignment_inner_radius_mm", 3.0)
    )
    alignment_outer = float(
        getattr(opts, "learner_metric_table_alignment_outer_radius_mm", 5.0)
    )
    if alignment_inner < 0 or alignment_outer <= alignment_inner:
        raise SystemExit(
            "learner-table alignment radii require "
            "0 <= inner radius < outer radius"
        )


def pcap(s):
    """
    Capitalizes the first character of the given string if a certain condition is met.

    This function checks a global condition `P` and, if true, capitalizes the first character
    of the input string `s`. Otherwise, it returns the string unchanged. This is typically
    used for formatting output strings in a context where capitalization is conditional.

    Parameters:
    - s : str
        The string to potentially capitalize.

    Returns:
    - str
        The input string with the first character capitalized if the condition `P` is true;
        otherwise, the original string.

    Note:
    - The global variable `P` determines whether the capitalization occurs. This function
      assumes that `P` is defined elsewhere in the global scope.
    """
    return s[:1].upper() + s[1:] if P else s


def headerForType(va, tp, calc):
    """
    Generate a header string for a specified report type.

    This function dynamically constructs a header string based on the report type (`tp`), a
    flag indicating the nature of the reward (`calc`), and the characteristics of the `va`
    object. It supports a diverse range of report types, including averages, counts,
    event-specific metrics, and more, tailored to the analysis of experimental data,
    particularly in the context of Drosophila behavior studies.

    Parameters:
    - va : VideoAnalysis
        A VideoAnalysis instance encapsulating various attributes that may affect the header's
        format. Its structure and properties are dependent on the broader experimental and
        analytical context, such as the specific behavior being tracked or the experimental
        setup (e.g., open-loop or choice tasks).
    - tp : str
        A string identifier for the report type. This could represent a wide array of reports,
        such as 'atb' (average time between rewards), 'adb' (average distance between
        rewards), CSV reports for distinct events (e.g., turns, wall contacts), among others.
        The function adjusts the header output based on this identifier.
    - calc : bool or specific flag
        Indicates whether the report pertains to a "calculated" reward or an "actual" reward.
        A "calculated" reward refers to an event determined by the trajectory of the subject
        (e.g., Drosophila) entering a predefined training circle, as defined by a computerized
        tracking system. An "actual" reward refers to the provision of a tangible stimulus to
        the subject.

    Returns:
    - str
        A header string specifically formatted according to the report type, the nature of the
        reward (calculated vs. actual), and the attributes of the `va` object. If the report
        type is unrecognized, an ArgumentError is raised.

    Raises:
    - ArgumentError
        Triggered if the `tp` (type) parameter does not match any known report type
        configurations within the system.

    Examples:
    - Generating a header for a report on average time between calculated rewards:
        headerForType(va_object, 'atb', True) ->
        "\naverage time between __calculated__ rewards: ..."
    - For a CSV report detailing distances between actual rewards without preceding wall
        contact:
        headerForType(va_object, 'dbr_no_contact_csv', False) ->
        "\ndistance between actual rewards with no preceding wall contact"

    """
    if "_exp_min_yok" in tp:
        return ""
    elif tp == "atb" or "adb" in tp:
        return "\naverage %s between %s rewards:" % (
            "time" if tp == "atb" else "distance traveled",
            cVsA_l(calc),
        )
    elif tp in ("nr", "nr_all", "nrc"):
        return "\nnumber %s rewards by sync bucket:" % cVsA_l(calc, tp == "nrc")
    elif tp == "meddist":
        return "\nmedian distance to reward circle center"
    elif tp == "meddist_csv":
        return '\n"median distance to reward circle center, by sync bucket (exp and yoked control), by training"'
    elif tp == "commag":
        return "\nCOM magnitude from reward center"
    elif tp == "commag_csv":
        return '\n"COM magnitude from reward center, by sync bucket (exp and yoked control), by training"'
    elif tp == "rrd_mean_dist":
        return "\nreward return distance (mean success path length) [mm]"
    elif (
        tp
        in (
            "%s_csv" % evt
            for evt in (
                "agarose",
                "boundary",
                "wall",
            )
        )
        or "agarose_turn_csv" in tp
        or "agarose_turn_dir_csv" in tp
        or "boundary_turn_csv" in tp
        or "boundary_turn_dir_csv" in tp
        or "wall_turn_csv" in tp
        or "wall_turn_dir_csv" in tp
    ):
        if "turn" in tp:
            ellipse_ref_pt, boundary_tp = tp.split("_")[:2]
            if ellipse_ref_pt == "ctr":
                ellipse_ref_pt = "center"
            metric = "directionality" if "turn_dir" in tp else "events"
            return "\n%s turn %s by training (border crossings based on ellipse %s)" % (
                boundary_tp,
                metric,
                ellipse_ref_pt,
            )
        return "\n%s-contact events by training:" % (tp.split("_")[0],)
    elif tp == "bot_top_cross":
        return "\n# bottom-to-top crossings:"
    elif tp == "lg_turn_rwd_csv":
        return "stats for turns >= 90 deg on exit from reward circle"
    if "max_ctr_d_no_contact" in tp:
        if "csv" not in tp:
            return ""
        return (
            "\nmean of max. dist. from center for each trajectory with no"
            " preceding wall contact"
        )
    if tp == "btwn_rwd_dist_from_ctr":
        return "\nmean of dist. from center between rewards"
    if "dbr" in tp:
        if "csv" not in tp:
            return ""
        return "\ndistance between calculated rewards" + (
            " with no preceding wall contact" if "no_contact" in tp else ""
        )
    elif "r_no_contact" in tp:
        if "csv" not in tp:
            return ""

        return (
            "\n%s by training"
            % CONTACTLESS_RWDS_LABEL
            % ("agarose-adjacent" if "agarose" in tp else "outer")
        )
    elif (
        tp in ("pcm", "turn", "pivot", "wall", "agarose", "r_no_contact", "boundary")
        or "_turn" in tp
    ):
        return ""
    elif tp == "agarose_per_rwd":
        return "\nagarose contact events per reward:"
    elif tp == "agarose_dual_circle":
        return "\ndual-circle agarose avoidance ratio by sync bucket:"
    elif tp == "turnback_dual_circle":
        return "\ndual-circle reward turnback ratio by sync bucket:"
    elif tp == "rpd":
        return "\nrewards per distance traveled [m⁻¹]:"
    elif tp == "ppi":
        return "\npositional PI (r*%s) by post bucket:" % util.formatFloat(
            opts.radiusMult, 2
        )
    elif tp in ("rpi", "rpi_combined"):
        return "\n%s reward PI by%s bucket:" % (
            cVsA_l(True),
            " sync" if tp == "rpi" else "",
        )
    elif tp == "rpip":
        return ""
    elif tp in ("rpid", "rpipd"):
        return ""
    elif tp == "nrp":
        return "\nnumber %s rewards by post bucket:" % cVsA_l(True)
    elif tp == "nrpp":
        return ""
    elif tp == "c_pi":
        if va.openLoop:
            return "\npositional preference for LED side:"
        else:
            h = "positional preference (for top)"
            h1 = "\n" + skipMsg(opts.skip) if opts.skip else ""
            return (
                "\n"
                + (
                    "%s by bucket:" % h
                    if opts.numBuckets > 1
                    else '"%s, including %s-min post bucket:"'
                    % (h, bucketLenForType(tp)[1])
                )
                + h1
            )
    elif tp == "rdp":
        return "\naverage RDP line length (epsilon %.1f)" % opts.rdp
    elif tp == "bysb2":
        return va.bySB2Header if hasattr(va, "bySB2Header") else None
    elif tp == "frc":
        return "\nfirst reward in first sync bucket is control:"
    elif tp == "xmb":
        return "\ncrossed midline before first reward in first sync bucket:"
    elif tp in ("spd", "spd_sb"):
        return "\naverage %s%s:" % (va.speedLbl, " (by SB)" if "sb" in tp else "")
    elif tp == "stp":
        return "\naverage stop fraction:"
    elif tp == "rpm":
        return "\nrewards per minute:"
    elif tp in (
        "agarose_pct_edge",
        "agarose_pct_edge_csv",
        "agarose_pct_ctr",
        "agarose_pct_ctr_csv",
        "boundary_pct_edge",
        "boundary_pct_edge_csv",
        "boundary_pct_ctr",
        "boundary_pct_ctr_csv",
    ):
        tp_split = tp.split("_")
        region_tp = tp_split[0]
        contact_tp = tp_split[2]
        calc_method = {"ctr": "body center", "edge": "edge of fitted ellipse"}[
            contact_tp
        ]
        is_agarose = region_tp == "agarose"

        return (
            f"\n% time {'over agarose' if is_agarose else 'past border'} (contact events begin when"
            + f" %s crosses {'agarose ' if is_agarose else ''}border)" % calc_method
        )
    elif tp.startswith("agarose_dur"):
        if tp.endswith("_csv"):
            calc_method = {"ctr": "body center", "edge": "edge of fitted ellipse"}[
                tp.split("_")[-2]
            ]
            is_agarose = tp.startswith("agarose")

            return (
                f"\nduration of visits {'to agarose' if is_agarose else 'past border'} (contact events begin when"
                + f" %s crosses {'agarose ' if is_agarose else ''}border)" % calc_method
            )
        else:
            return ""
    elif "pic" in tp:
        modifier = "reward" if tp == "pic" else f"{opts.pctTimeCircleRad}mm"
        return f"\n% time in {modifier} circle:"
    elif tp in ("psc_conc", "psc_shift"):
        return ""
    elif tp in ("psc_conc_csv", "psc_shift_csv"):
        which = "concentric" if tp == "psc_conc_csv" else "shifted (2 cm down)"
        return f'\n"% time in slide circle ({which}), experimental fly only, by sync bucket:"'
    elif tp == "rpd_auc_csv":
        return '\n"AUC of rewards per distance (exp and yoked control), by training:"'
    elif tp == "meddist_auc_csv":
        return '\n"AUC of median distance to rwd. circle center (exp and yoked control), by training:"'
    elif tp == "rpid_auc_csv":
        return '\n"AUC of reward PI difference (exp - yoked), by training"'
    else:
        raise ArgumentError(tp)


def fliesForType(va, tp, calc=None):
    """
    Determines the set of flies to be analyzed based on the report type and calculation flag.

    This function selects flies for analysis based on the specified report type (`tp`) and an
    optional calculation flag (`calc`). The selection criteria vary, emphasizing either all
    flies or a specific subset, depending on the analysis focus (e.g., calculated vs. actual
    rewards, specific events, or conditions).

    Parameters:
    - va : VideoAnalysis
        An instance of VideoAnalysis containing attributes and data related to the video
        analysis of Drosophila behavior.
    - tp : str
        A string identifier for the type of report or analysis being conducted. This parameter
        determines which flies are selected for analysis.
    - calc : bool, optional
        An optional flag indicating whether the analysis pertains to a calculated condition
        or measurement. The default is None, which applies specific default logic based on
        the report type.

    Returns:
    - tuple
        A tuple containing the indices of flies selected for the analysis. The content and
        length of the tuple vary based on the report type and the calculation flag.

    Raises:
    - ArgumentError
        If the `tp` (type) parameter does not match any recognized report type configurations
        within the system.

    Note:
    The function is designed to support a wide range of report types and scenarios in the
    behavioral analysis of Drosophila, factoring in both predefined conditions and the nature
    of rewards (calculated vs. actual).
    """
    if tp in ("atb", "nr", "nrc"):
        return va.flies if calc else (0,)
    elif (
        tp in ("ppi", "frc", "xmb", "rpm", "turn", "pivot", "pcm", "rpid", "rpipd")
        or "_exp_min_yok" in tp
    ):
        return (0,)
    elif (
        tp
        in (
            "adb",
            "nrp",
            "nrpp",
            "rpi",
            "rpip",
            "c_pi",
            "rdp",
            "bysb2",
            "spd",
            "stp",
            "meddist",
            "commag",
            "agarose",
            "agarose_per_rwd",
            "agarose_pct_edge",
            "agarose_pct_ctr",
            "boundary_pct_edge",
            "boundary_pct_ctr",
            "boundary",
            "wall",
            "psc_conc",
            "psc_shift",
            "rpd",
            "agarose_dual_circle",
            "turnback_dual_circle",
            "rrd_mean_dist",
        )
        or "r_no_contact" in tp
        or "dbr" in tp
        or "_turn" in tp
        or "max_ctr_d" in tp
        or "agarose_dur" in tp
        or "boundary_dur" in tp
    ):
        return va.flies
    else:
        raise ArgumentError(tp)


def bucketLenForType(tp):
    """
    Determines the bucket length for time-based analyses based on the report type.

    This function calculates the length of time buckets (intervals) for various types of
    analyses. The bucket length varies depending on the specific type of report or analysis
    being conducted, reflecting different temporal granularities required for accurate
    measurement and interpretation.

    Parameters:
    - tp : str
        A string identifier for the type of report or analysis, which dictates the bucket
        length used in the analysis.

    Returns:
    - tuple
        A tuple where the first element is the bucket length as a float and the second element
        is a formatted string representation of the bucket length. If the report type does not
        specify a bucket length, None is returned.

    Note:
    This function is crucial for analyses that segment data into temporal intervals, such as
    post-training rewards analysis, contact or turn event analysis, and positional preference
    indices. The bucket length determines the temporal resolution of the analysis, impacting
    the interpretation of Drosophila behavior over time.
    """
    bl = None
    if (
        tp
        in (
            "nr",
            "nrc",
            "rpi",
            "bysb2",
            "pcm",
            "turn",
            "pivot",
            "agarose",
            "agarose_per_rwd",
            "agarose_pct_edge",
            "agarose_pct_ctr",
            "boundary_pct_edge",
            "boundary_pct_ctr",
            "boundary",
            "wall",
            "wallpct",
            "dbr",
            "meddist",
            "meddist_exp_min_yok",
            "commag",
            "commag_exp_min_yok",
            "rpid",
            "rpd",
            "rpd_exp_min_yok",
            "rlv",
            "speed",
            "max_ctr_d_no_contact",
            "psc_conc",
            "psc_shift",
            "agarose_dual_circle",
            "agarose_dual_circle_exp_min_yok",
            "turnback_dual_circle",
            "turnback_dual_circle_exp_min_yok",
            "rrd_mean_dist",
            "weaving",
        )
        or "_turn" in tp
        or "r_no_contact" in tp
        or "_dur" in tp
    ):
        bl = opts.syncBucketLenMin
    elif tp in ("ppi", "c_pi"):
        bl = opts.piBucketLenMin
    elif tp in ("nrp", "nrpp", "pic", "pic_custom"):
        bl = opts.postBucketLenMin
    elif tp in ("rpip", "rpi_combined", "rpipd", "spd_sb"):
        bl = opts.rpiPostBucketLenMin
    return bl, bl if bl is None else util.formatFloat(bl, 1)


def columnNamesForLargeTurnAnalysis(va):
    """
    Generates a list of column names for analyzing large turn events in relation to reward
    circle exits.

    This function constructs column names that combine metrics related to large turns, such as
    the number of large turns, the median distance from the reward circle during these turns,
    and the ratio of large turns to reward circle exits. Each column name is further specified
    by the trial number and a description of the fly involved.

    Parameters:
    - va (VideoAnalysis): A VideoAnalysis instance. It must have attributes `trns` (trainings)
                          and `trx` (trajectories), where each training and trajectory has
                          properties used in naming.

    Returns:
    - list of str: A list of column names. Each column name is formatted to include the metric
                   type, trial number, and a descriptive label for the fly involved in the
                   turn events.
    """
    types = (
        "# lg turns",
        "median distance from rwd circle for lg turns",
        "# lg turns / # rwd circle exits",
    )
    out = []
    for t in va.trns:
        for trj in va.trx:
            for tp in types:
                out.append("%s- T%i- %s" % (tp, t.n, flyDesc(trj.f)))
    return out


def columnNamesForBoundaryContactType(va, tp):
    """
    Generates a list of column names for analyzing contact events with boundaries or zones,
    specified by type.

    This function creates column names based on the type of boundary contact event being
    analyzed (e.g., wall, agarose), including specifics like contact type (all-wall, sidewall,
    agarose-adjacent) and context (e.g., / rwd for reward-related). Each column name is
    further detailed by the trial number, the start or end of the trial, and the fly involved.

    Parameters:
    - va (VideoAnalysis): A VideoAnalysis instance. It must have attributes `trns`
                          (trainings), `flies` (fly identifiers), and potentially other
                          properties relevant to boundary contact analysis.
    - tp (str): A string indicating the type of contact event to analyze (e.g., "wall",
                "agarose", "agarose_pct").

    Returns:
    - list of str: A list of column names tailored for the analysis of specific boundary
                   contact events. Each name incorporates details about the contact type,
                   trial information, and the fly involved, formatted for clarity and
                   specificity.
    """
    parts = tp.split("_")
    if (
        len(parts) >= 4
        and parts[-1] == "csv"
        and parts[-2] in ("edge", "ctr")
        and parts[-3] in ("pct", "dur")
    ):
        evt_tp = "_".join(parts[:-2])
    else:
        evt_tp = "_".join(parts[:-1])
    directions = [""]
    if evt_tp == "wall":
        contact_types = ["all-wall", "sidewall", "agarose-adjacent"]
        suffixes = (" / rwd",)
    elif evt_tp in ("agarose", "boundary"):
        contact_types = [evt_tp]
        suffixes = ("", " / rwd")
    elif evt_tp == "agarose_pct":
        contact_types = ["% time spent on agarose"]
        suffixes = ("",)
    elif evt_tp == "boundary_pct":
        contact_types = ["% time spent past border"]
        suffixes = ("",)
    elif evt_tp == "agarose_dur":
        contact_types = ["duration of visits to agarose"]
        suffixes = ("",)
    elif evt_tp == "boundary_dur":
        contact_types = ["duration of periods spent past border"]
        suffixes = ("",)
    elif "_turn" in evt_tp:
        directional = "_dir" in evt_tp
        ellipse_ref_tp, boundary_tp = evt_tp.split("_turn")[0].split("_")
        variants = [""]
        if ellipse_ref_tp == "edge":
            variants.extend(["inside-line ", "outside-line "])
        if directional:
            directions = ["toward-center ", "away-from-center "]
        contact_types = ["%s%s turns" % (variant, boundary_tp) for variant in variants]
        suffixes = (" / contact evt",)
    else:
        contact_types = [""]
        suffixes = [""]
    if evt_tp in ("wall", "agarose", "boundary"):
        contact_types = ["%s contact evts" % el for el in contact_types]
    columns = []
    for contact_tp in contact_types:
        for trn_n in range(len(va.trns) + 1):
            for f in va.flies:
                for direction in directions:
                    for suffix in suffixes:
                        if trn_n >= 1:
                            trn_desc = "T%i %s" % (
                                trn_n,
                                "start" if trn_n == 1 else "end",
                            )
                        else:
                            trn_desc = "pre last 10m"
                        if len(contact_tp) == 0 and len(suffix) == 0:
                            prefix = ""
                        else:
                            prefix = "%s%s%s- " % (direction, contact_tp, suffix)
                        columns.append("%s%s (%s)" % (prefix, trn_desc, flyDesc(f)))
        if evt_tp == "agarose_pct":
            for t in va.trns:
                for f in va.flies:
                    prefix = "%s- " % contact_tp if contact_tp else ""
                    columns.append(
                        "%sT%i post last 10m (%s)" % (prefix, t.n, flyDesc(f))
                    )
    return columns


def columnNamesForType(va, tp, calc, n):
    """
    Generates a list of column names for a specified analysis type, potentially
    including calculation-specific and training-specific variations.

    Parameters:
    - va (VideoAnalysis): An instance of the VideoAnalysis class, representing the
      context of the video analysis.
    - tp (str): The type of analysis being performed, which determines the format
      and content of the column names. Examples include 'atb', 'adb', 'nr', etc.
    - calc (bool): Indicates whether additional calculation-specific columns should
      be included. This often affects whether pre- and post-calculation columns are
      added.
    - n (int): A numeric parameter that influences the generation of certain column
      names, particularly in types that involve numerical thresholds or bucket counts.

    Returns:
    - list of str: A list containing the generated column names appropriate for the
      specified analysis type. The format and number of columns can vary significantly
      based on the type of analysis and the provided parameters.

    Raises:
    - ArgumentError: If the provided analysis type (`tp`) is not recognized or supported
      by the function.

    Note:
    This function is designed to be highly flexible to accommodate a wide range of analysis
    types and configurations. The returned column names are tailored to the specifics of
    the analysis, including distinctions between different types of data (e.g., behavioral
    analysis, contact analysis), calculation variations, and the structure of training
    sessions.
    """

    def fiNe(pst, f=None):
        if va.noyc and f == 1:
            return ()
        fly = "" if f is None else "%s fly " % (flyDesc(f))
        return "%sfirst%s" % (fly, pst), "%snext%s" % (fly, pst)

    bl = bucketLenForType(tp)[1]
    if "_exp_min_yok" in tp:
        return None
    elif tp in ("atb", "adb", "adb_csv"):
        nr = " %d" % n
        if tp == "adb_csv":
            pre_cols = ["pre last 10m (%s)" % flyDesc(f) for f in range(len(va.trx))]
            cols = (
                fiNe(nr, 0)
                + fiNe(nr, 1)
                + tuple(["%s bucket #%%i" % (flyDesc(f)) for f in range(len(va.trx))])
            )
            cols_per_trn = len(cols)
            cols = ",".join(cols)
            cols = duplicateColumnsAcrossTrns(cols, va.trns).split(",")
            for t in va.trns:
                for i in range(2 * len(va.flies), 3 * len(va.flies)):
                    cols[(t.n - 1) * cols_per_trn + i] = cols[
                        (t.n - 1) * cols_per_trn + i
                    ] % (1 if t.n == 1 else 5)
            return pre_cols + cols
        return fiNe(nr, 0) + fiNe(nr, 1) if calc or tp == "adb" else fiNe(nr)
    elif tp in ("nr", "nrc"):
        if opts.numBuckets == 1:
            return [f"{flyDesc(f)} fly" for f in range(len(va.trx))]
        bl = " %s min" % bl
        return fiNe(bl, 0) + fiNe(bl, 1) if calc else fiNe(bl)
    elif tp == "meddist":
        n_buckets = len(va.syncMedDist[0]["exp"])
        flies = [flyDesc(0)] + ([flyDesc(1)] if len(va.flies) > 1 else [])
        names = []
        for f in flies:
            for b in range(1, n_buckets + 1):
                names.append(f"{f}_b{b}")
        return names
    elif tp == "commag":
        df = va._numRewardsMsg(True, silent=True)
        _, n_buckets, _ = va._syncBucket(va.trns[0], df)

        flies = [flyDesc(0)] + ([flyDesc(1)] if len(va.flies) > 1 else [])
        names = []
        for f in flies:
            for b in range(1, n_buckets + 1):
                names.append(f"{f}_b{b}")
        return names

    elif tp == "ppi":
        return ("post %s min" % bl,)
    elif tp in ("rpi", "bysb2"):
        n = len(vaVarForType(va, tp, calc)[0])
        bl = "%s min" % bl

        def cols(f):
            if va.noyc and f == 1:
                return ()
            cs = ["#%d" % (i + 1) for i in range(n)]
            cs[0] = "%s fly %s %s" % (flyDesc(f), bl, cs[0])
            return tuple(cs)

        return cols(0) + cols(1)
    elif tp == "nrp":
        bl = " %s min" % bl

        def cols(f):
            if va.noyc and f == 1:
                return ()
            cs = ("trn. last", "post 1st", "post 2nd", "post 3rd")
            return tuple("%s fly %s%s" % (flyDesc(f), c, bl) for c in cs)

        return cols(0) + cols(1)
    elif tp in ("dbr_no_contact_csv", "max_ctr_d_no_contact_csv"):
        return ["T%i end (%s)" % (len(va.trns), flyDesc(f)) for f in va.flies]
    elif (
        tp
        in (
            "agarose_csv",
            "boundary_csv",
            "wall_csv",
            "agarose_pct_edge_csv",
            "agarose_pct_ctr_csv",
            "boundary_pct_edge_csv",
            "boundary_pct_ctr_csv",
        )
        or ("r_no_contact" in tp and "csv" in tp)
        or "agarose_turn_csv" in tp
        or "agarose_turn_dir_csv" in tp
        or "boundary_turn_csv" in tp
        or "boundary_turn_dir_csv" in tp
        or "wall_turn_csv" in tp
        or "wall_turn_dir_csv" in tp
    ):
        return columnNamesForBoundaryContactType(va, tp)
    elif "agarose_dur" in tp or "boundary_dur" in tp:
        if "csv" in tp:
            return columnNamesForBoundaryContactType(va, tp)
        return None
    elif tp == "btwn_rwd_dist_from_ctr":
        pass
        return [
            f"{metric} dist - {timeframe} ({flyDesc(f)})"
            for f in va.flies
            for timeframe in ("first 24", "last 24")
            for metric in ("max", "mean")
        ]
    elif tp == "lg_turn_rwd_csv":
        return columnNamesForLargeTurnAnalysis(va)
    elif (
        tp
        in (
            "nrpp",
            "rpid",
            "rpip",
            "pcm",
            "turn",
            "pivot",
            "agarose",
            "boundary",
            "wall",
            "rpipd",
            "dbr",
            "meddist",
            "dbr_no_contact",
            "max_ctr_d_no_contact",
            "psc_conc",
            "psc_shift",
            "agarose_dual_circle",
            "turnback_dual_circle",
            "rrd_mean_dist",
        )
        or "_turn" in tp
        or "r_no_contact" in tp
    ):
        return None
    elif tp == "c_pi":
        if va.openLoop:
            ps = (" pre",) + (("",) if va.alt else (" on", " off"))
        else:
            ps = ("", " post") if opts.numBuckets == 1 else (" first", " next")

        def cols(f):
            if va.noyc and f == 1:
                return ()
            return tuple("%s fly %s" % (flyDesc(f), p) for p in ps)

        return cols(0) + cols(1)
    elif tp == "rdp":
        return "exp fly", "yok fly"
    elif tp in ("frc", "xmb", "rpm"):
        return ("exp fly",)
    elif tp == "bot_top_cross":
        cols = []
        for timeframe in ("", "post"):
            cols.extend([f"{flyDesc(f)} fly {timeframe}" for f in range(len(va.trx))])
        return cols
    elif tp in ("spd", "stp"):

        def cols(f):
            if va.noyc and f == 1:
                return ()
            f = "%s fly " % (flyDesc(f))
            return (f + "pre", f + "training")

        return cols(0) + cols(1)
    elif tp in ("pic", "pic_custom"):
        return colNamesForPrePostAndTraining(
            va,
            ((1, 1), (2, 1), (bl, 2)),
            pre_bl=(
                ((3, 1),),
                ((10, 1),),
            ),
            entireTrn=True,
        )
    elif tp in (
        "nr_all",
        "rpd",
        "meddist_csv",
        "agarose_pct_edge",
        "agarose_pct_ctr",
        "boundary_pct_edge",
        "boundary_pct_ctr",
    ):
        # Use T1 to define the base block; writer will duplicate across trainings.
        df = va._numRewardsMsg(True, silent=True)
        _, n_buckets, _ = va._syncBucket(va.trns[0], df)

        # Build columns per fly, then per bucket.
        # If there's only one fly, you'll just get the "exp" block.
        col_blocks = []
        for f in range(len(va.flies)):
            fly_label = f"{flyDesc(f)}"
            col_blocks.extend(f"{fly_label} b{i + 1}" for i in range(n_buckets))
        return tuple(col_blocks)
    elif tp == "agarose_per_rwd":
        return None
    elif tp in ("psc_conc_csv", "psc_shift_csv"):
        # Use T1 to define the base block; writer will duplicate across trainings.
        df = va._numRewardsMsg(True, silent=True)
        _, n_buckets, _ = va._syncBucket(va.trns[0], df)
        return tuple(f"b{i+1}" for i in range(n_buckets))
    elif tp == "rpi_combined":
        return colNamesForPrePostAndTraining(
            va,
            bl,
            entirePrePost=False,
            bySyncB=True,
            extendedPost=True,
            intersperseExpYok=True,
            includeFirstTrainingLastSB=True,
        )
    elif tp == "spd_sb":
        return colNamesForPrePostAndTraining(
            va,
            bl,
            entirePrePost=False,
            bySyncB=True,
            extendedPost=False,
            intersperseExpYok=True,
        )
    elif tp in ("rpd_auc_csv", "meddist_auc_csv"):
        # One AUC per training, per fly (exp / ctrl if yoked available)
        col_blocks = []
        has_ctrl = len(va.flies) > 1
        for t in va.trns:
            col_blocks.append(f"T{t.n} (exp)")
            if has_ctrl:
                col_blocks.append(f"T{t.n} (ctrl)")
        return tuple(col_blocks)
    elif tp == "rpid_auc_csv":
        # One AUC per training (exp - yoked difference)
        return tuple(f"T{t.n}" for t in va.trns)
    else:
        raise ArgumentError(tp)


def colNamesForPrePostAndTraining(
    va,
    post_bl,
    pre_bl=None,
    entireTrn=False,
    bySyncB=False,
    entirePrePost=True,
    extendedPost=False,
    intersperseExpYok=False,
    includeFirstTrainingLastSB=False,
):
    """
    Returns a tuple of column names organized by training sessions, with configurable
    entries for pre and post-analysis periods and an option to intersperse column names
    with experimental and yoked control groups.

    Parameters:
    - va (VideoAnalysis): An instance of the VideoAnalysis class, providing context.
    - post_bl (str, int, or tuple of tuples): The bucket length(s) for the post-period, influencing
      naming of columns related to time/duration. If tuple of tuples, each inner tuple should contain (bucket_length, number_of_periods).
    - pre_bl (str, int, tuple of tuples, or tuple of two tuples of tuples, optional):
      The bucket length(s) for the pre-period, influencing naming of columns related to time/duration.
      If a tuple of tuples, each inner tuple should contain (bucket_length, number_of_periods).
      If a tuple of two tuples of tuples, the first set is anchored to the start of the pre-period,
      and the second set is anchored to the end. Defaults to None, meaning only the entire pre-period will be used.
    - entireTrn (bool, optional): Include a column for the entire training period. Defaults to False.
    - bySyncB (bool, optional): Include columns for sync buckets of specific trainings. Defaults to False.
    - entirePrePost (bool, optional): Adds columns for the entire pre and post periods. Defaults to True.
    - extendedPost (bool, optional): Includes alternate post-bucket durations for the last training. Defaults to False.
    - intersperseExpYok (bool, optional): Intersperse column names with "(exp)" and "(yok)" to indicate experimental and yoked control groups. Defaults to False.
    - includeFirstTrainingLastSB (bool, optional): Include training 1's last sync bucket alongside its first when bySyncB is enabled. Defaults to False.

    Returns:
    - tuple of str: A tuple containing the generated column names, organized to reflect
      the structure of the analysis and the specified configuration options.
    """
    skipT = not entireTrn and not bySyncB
    if intersperseExpYok and len(va.flies) == 1:
        intersperseExpYok = False

    def create_col_name(base_name, is_exp, modifier=""):
        label = " (exp)" if is_exp else " (yok)"
        return (
            f"{base_name}{label}{modifier}"
            if intersperseExpYok
            else f"{base_name}{modifier}"
        )

    def ordinal(n):
        return f"{n}{'tsnrhtdd'[(n//10%10!=1)*(n%10<4)*n%10::4]}"

    def reverse_ordinal(n):
        reverse_ordinals = {1: "last", 2: "2nd-to-last", 3: "3rd-to-last"}
        return reverse_ordinals.get(n, f"{ordinal(n)}-to-last")

    cs = []

    if isinstance(post_bl, (str, int)):
        post_bl_info = [
            (post_bl, 2)
        ]  # Use default of two periods if post_bl is a single value
    else:
        post_bl_info = post_bl

    if pre_bl is None:
        pre_bl_info_start = []
        pre_bl_info_end = []
    elif isinstance(pre_bl, (str, int)):
        pre_bl_info_start = [(pre_bl, 1)]
        pre_bl_info_end = []
    elif isinstance(pre_bl[0][0], tuple):
        pre_bl_info_start = pre_bl[0]
        pre_bl_info_end = pre_bl[1]
    else:
        pre_bl_info_start = pre_bl
        pre_bl_info_end = []

    # Pre-training columns (start-anchored)
    for bl_len, periods in pre_bl_info_start:
        bl_str = f" {bl_len} min"
        for period in range(1, periods + 1):
            ordinal_period = ordinal(period)
            pre_name = f"pre {ordinal_period}{bl_str}"
            if intersperseExpYok:
                cs.append(create_col_name(pre_name, True))
                cs.append(create_col_name(pre_name, False))
            else:
                cs.append(pre_name)

    # Pre-training columns (end-anchored)
    total_periods = sum(p for _, p in pre_bl_info_end)
    for bl_len, periods in pre_bl_info_end:
        bl_str = f" {bl_len} min"
        for period in range(1, periods + 1):
            reverse_ord_period = reverse_ordinal(total_periods - period + 1)
            pre_name = f"pre {reverse_ord_period}{bl_str}"
            if intersperseExpYok:
                cs.append(create_col_name(pre_name, True))
                cs.append(create_col_name(pre_name, False))
            else:
                cs.append(pre_name)
        total_periods -= periods

    if entirePrePost:
        if intersperseExpYok:
            cs.append(create_col_name("entire pre", True))
            cs.append(create_col_name("entire pre", False))
        else:
            cs.append("entire pre")

    # Training and post-training columns
    for t_idx, t in enumerate(va.trns):
        if bySyncB:
            bucket_labels = ("last",)
            if t_idx == 0:
                bucket_labels = (
                    ("first", "last") if includeFirstTrainingLastSB else ("first",)
                )
            for label in bucket_labels:
                sb_name = f"{t.name()} {label} SB"
                cs.append(create_col_name(sb_name, True))
                if intersperseExpYok:
                    cs.append(create_col_name(sb_name, False))
        if entireTrn:
            cs.extend(
                [create_col_name(t.name(), True), create_col_name(t.name(), False)]
                if intersperseExpYok
                else [t.name()]
            )
        modifiers = ("", "(no ctrl sync)") if extendedPost and t.n == 3 else ("",)

        for bl_len, periods in post_bl_info:
            bl_str = f" {bl_len} min"
            for period in range(1, periods + 1):
                ordinal_period = ordinal(period)
                for modifier in modifiers if ordinal_period == "1st" else ("",):
                    post_name = f"{t.name() + ' ' if period == 1 and not skipT else ''}post {ordinal_period}{bl_str}{modifier}"
                    if intersperseExpYok:
                        cs.append(create_col_name(post_name, True))
                        cs.append(create_col_name(post_name, False))
                    else:
                        cs.append(post_name)

    if entirePrePost:
        pre_post_cols = (
            [
                create_col_name(f"entire post-T{len(va.trns)}", True),
                create_col_name(f"entire post-T{len(va.trns)}", False),
            ]
            if intersperseExpYok
            else [f"entire post-T{len(va.trns)}"]
        )
        return tuple(cs + pre_post_cols)
    else:
        pre_col = (
            [
                create_col_name("pre last 10 min", True),
                create_col_name("pre last 10 min", False),
            ]
            if intersperseExpYok
            else ["pre last 10 min"]
        )
        return tuple(pre_col + cs)


def vaVarForType(va, tp, calc):
    """
    Retrieves the relevant variable(s) from a VideoAnalysis instance based on the specified
    analysis type and calculation flag.

    Parameters:
    - va (VideoAnalysis): The VideoAnalysis instance containing experimental data and analysis
                          results.
    - tp (str): The type of analysis, which determines which variable(s) to retrieve. Examples
                include 'atb' (average time between), 'adb' (average distance between), 'nr'
                (number of rewards), among others.
    - calc (bool): A flag indicating whether the calculation is for a calculated metric (True)
                   or an actual metric (False). This flag is relevant for certain types of
                   analysis where the distinction between calculated and actual metrics is
                   significant.

    Returns:
    - Variable(s): Depending on the analysis type and the calc flag, this function returns the
                   appropriate variable(s) from the VideoAnalysis instance. The return type
                   can vary (e.g., list, numpy array, scalar) based on the specific analysis
                   type.

    Raises:
    - ArgumentError: If the provided analysis type (`tp`) is not recognized or if the
                     calculation flag does not apply to the given type.

    Note:
    This function is a key component of a larger analysis pipeline, allowing for flexible
    retrieval of data based on analysis needs. The distinction between calculated and actual
    metrics, as well as the variety of analysis types, reflects the complex nature of
    behavioral data analysis.
    """
    if tp == "atb":
        return va.avgTimeBtwnCalc if calc else va.avgTimeBetween
    elif "adb" in tp:
        if calc:
            if "csv" in tp:
                return [va.distBetweenCalcForCSV()]
            else:
                return va.avgDistBtwnCalc
        else:
            return va.avgDistBetween
    elif tp in ("nr", "nrc"):
        return va.numRewards[calc][tp == "nrc"]
    elif tp == "nr_all":
        return va._masked_num_rewards_tot(calc)
    elif tp == "ppi":
        return va.posPI
    elif tp == "rpi":
        return va.rewardPI
    elif tp == "rpid":
        return va.rewardPI
    elif tp == "rpi_combined":
        return va.rewardPiCombined()
    elif tp == "rpip":
        return va.rewardPiPst
    elif tp == "rpipd":
        return va.rewardPiPst
    elif tp == "nrp":
        return va.numRewardsPost
    elif tp == "nrpp":
        return va.numRewardsPostPlot
    elif tp == "c_pi":
        return va.posPI
    elif tp == "rdp":
        return va.rdpAvgLL
    elif tp == "bysb2":
        return va.bySB2
    elif tp == "frc":
        return va.firstRewardCtrl
    elif tp == "xmb":
        return va.xedMidlineBefore
    elif tp == "spd":
        return va.speed
    elif tp == "spd_sb":
        return va.speeds_over_sbs
    elif tp == "stp":
        return va.stopFrac
    elif tp == "rpm":
        return va.rewardsPerMin
    elif tp == "pcm":
        return va.circleSync
    elif tp == "turn":
        return va.turnResults["meanTurnRadii"]
    elif tp == "pivot":
        return va.turnResults["numPivots"]
    elif tp == "pic":
        return va.pctInC["rwd"]
    elif tp == "pic_custom":
        return va.pctInC["custom"]
    elif tp == "psc_conc":  # psc = pref-slide-circle
        return va.slidePctConc
    elif tp == "psc_shift":
        return va.slidePctShift
    elif tp in ("psc_conc_csv", "psc_shift_csv"):
        # Source data are assembled by _aggregate_slide_circle_metrics():
        #   self.slidePctConc = [(exp_row, ctrl_row), ...]
        #   self.slidePctShift = [(exp_row, ctrl_row), ...]
        src_name = "slidePctConc" if tp == "psc_conc_csv" else "slidePctShift"
        data = getattr(va, src_name, [])

        # Fallback if aggregator didn't run produce the correct number of NaNs
        if not data:
            df = va._numRewardsMsg(True, silent=True)
            total = 0
            for trn in va.trns:
                _, nb, _ = va._syncBucket(trn, df)
                total += nb
            return [[np.nan] * total]

        flat_exp = []
        for item in data:
            # item should be (exp_row, ctrl_row); tolerate missing/bad traj
            if (
                isinstance(item, (tuple, list))
                and len(item) >= 1
                and item[0] is not None
            ):
                exp_row = item[0]
            else:
                exp_row = []
            flat_exp.extend(exp_row)
        return [flat_exp]
    elif tp == "dbr":
        return va.avgDistancesByBkt
    elif tp in ("rpd", "rpd_exp_min_yok"):
        return va.rwdsPerDist
    elif tp in ("agarose_dual_circle", "agarose_dual_circle_exp_min_yok"):
        return dual_circle_ratio_to_rows(
            va, counts_attr="agarose_dual_circle_counts", tp_label="agarose_dual_circle"
        )
    elif tp in (
        "turnback_dual_circle",
        "turnback_dual_circle_exp_min_yok",
    ):
        return dual_circle_ratio_to_rows(
            va,
            counts_attr="reward_turnback_dual_circle_counts",
            tp_label="turnback_dual_circle",
        )
    elif tp == "rrd_mean_dist":
        data = []
        has_ctrl = len(va.flies) > 1
        flies = ["exp"] + (["ctrl"] if has_ctrl else [])
        for trn_dict in getattr(va, "rrdMeanDistByBktMm", []):
            row = []
            for fkey in flies:
                row.extend(trn_dict.get(fkey, []))
            data.append(row)
        return np.array(data) if data else np.zeros((len(va.trns), 0))
    elif tp in ("meddist", "meddist_exp_min_yok"):
        # flatten syncMedDist into (n_trns, n_flies * n_buckets)
        data = []
        has_ctrl = len(va.flies) > 1
        flies = ["exp"] + (["ctrl"] if has_ctrl else [])
        for trn_dict in va.syncMedDist:
            row = []
            for fkey in flies:
                row.extend(trn_dict[fkey])
            data.append(row)
        return np.array(data)
    elif tp == "meddist_csv":
        # Flatten across trainings in the same order as column names:
        # for each training: [exp b1..bN, (ctrl b1..bN if exists)]
        flat = []
        has_ctrl = len(va.flies) > 1
        for trn_dict in va.syncMedDist:
            # Safeguard if structure is missing or malformed
            exp_vals = trn_dict.get("exp", [])
            ctrl_vals = trn_dict.get("ctrl", []) if has_ctrl else None

            # How many buckets should we write? Use exp's length if present; otherwise fall back
            n_buckets = (
                len(exp_vals)
                if isinstance(exp_vals, (list, tuple))
                else (
                    len(ctrl_vals)
                    if (has_ctrl and isinstance(ctrl_vals, (list, tuple)))
                    else 0
                )
            )

            # Append EXP buckets
            for i in range(n_buckets):
                v = exp_vals[i] if i < len(exp_vals) else np.nan
                flat.append(v)

            # Append CTRL buckets (if we have a ctrl fly in this VA)
            if has_ctrl:
                for i in range(n_buckets):
                    v = ctrl_vals[i] if (ctrl_vals and i < len(ctrl_vals)) else np.nan
                    flat.append(v)
        # writeStats expects a list-like of rows for CSV-style types
        return [flat]
    elif tp in ("commag", "commag_exp_min_yok"):
        data = []
        has_ctrl = len(va.flies) > 1
        flies = ["exp"] + (["ctrl"] if has_ctrl else [])
        for trn_dict in getattr(va, "syncCOMMag", []):
            row = []
            for fkey in flies:
                row.extend(trn_dict.get(fkey, []))
            data.append(row)
        return np.array(data) if data else np.zeros((len(va.trns), 0))
    elif tp == "dbr_no_contact_csv":
        return [va.contactless_trajectory_lengths[opts.wall_orientation]["csv"]]
    elif tp == "max_ctr_d_no_contact_csv":
        return [va.contactless_max_dists[opts.wall_orientation]["csv"]]
    elif tp == "dbr_no_contact":
        return va.contactless_trajectory_lengths[opts.wall_orientation]["trn"]
    elif tp == "max_ctr_d_no_contact":
        return va.contactless_max_dists[opts.wall_orientation]["trn"]
    elif "r_no_contact" in tp:
        if "agarose" in tp:
            boundary_orientation = "agarose_adj"
        else:
            boundary_orientation = "all"
        if "csv" in tp:
            return va.contactless_rewards[boundary_orientation]["csv"]
        return va.contactless_rewards[boundary_orientation]["trn"]
    elif tp == "btwn_rwd_dist_from_ctr":
        return va.btwnRwdDistsFromCtr
    elif tp in ("agarose", "wall", "boundary"):
        if tp == "agarose" or tp == "boundary":
            return va.boundary_event_counts["%s_contact" % tp]
        return va.boundary_events["%s_contact" % tp][
            :, va.wall_orientation_idx :: len(va.wall_orientations), :
        ]
    elif tp == "agarose_per_rwd":
        return va.boundary_events["agarose_contact"]
    elif tp == "bot_top_cross":
        return va.botToTopCrossings
    elif tp in ("agarose_pct_edge", "agarose_pct_ctr"):
        ref_pt = tp.split("_")[-1]
        return getattr(va, f'onAgarose{"" if ref_pt == "edge" else "Ctr"}SB')
    elif tp in (
        "agarose_pct_edge_csv",
        "agarose_pct_ctr_csv",
        "boundary_pct_edge_csv",
        "boundary_pct_ctr_csv",
    ):
        tp_split = tp.split("_")
        region_tp = "_".join(tp_split[:-3])
        contact_tp = tp_split[-2]
        return [va.regionPercentagesCsv[region_tp][contact_tp]]
    elif "agarose_dur" in tp:
        tp_split = tp.split("_")
        region_tp = tp_split[0]
        contact_tp = tp_split[2]
        if tp.endswith("_csv"):
            return [va.regionVisitDurCsv[region_tp][contact_tp]]
        region_tp = region_tp.capitalize()
        contact_tp = contact_tp.capitalize()
        return getattr(va, f"on{region_tp}{contact_tp}DurSB")
    elif "turn_duration" in tp:
        return va.boundary_event_durations[tp.split("_duration")[0]]
    elif tp == "wall_csv":
        return va.wall_contact_evts_for_csv
    elif tp == "agarose_csv":
        return va.agarose_contact_evts_for_csv
    elif tp == "boundary_csv":
        return va.boundary_contact_evts_for_csv
    elif tp == "lg_turn_rwd_csv":
        return [va.large_turn_stats.flatten()]
    elif "_turn_csv" in tp:
        boundary_tp = tp.split("_turn_csv")[0]
        attrs_to_fetch = ["%s_turn_evts_for_csv" % boundary_tp]
        if "edge" in boundary_tp:
            boundary_tp = boundary_tp.split("_")[1]
            attrs_to_fetch.append("inside_line_%s_turn_evts_for_csv" % boundary_tp)
            attrs_to_fetch.append("outside_line_%s_turn_evts_for_csv" % boundary_tp)
        return np.hstack(
            [getattr(va, attr_to_fetch) for attr_to_fetch in attrs_to_fetch]
        )
    elif "turn_dir" in tp:
        tp_split = tp.split("_")
        ellipse_ref_pt = tp_split[0]
        boundary_tp = tp_split[1]
        return [va.turn_dir_metrics[boundary_tp][ellipse_ref_pt]]
    elif "_turn" in tp:
        if "_exp_min_yok" in tp:
            tp = tp.split("_exp_min_yok")[0]
        if "line" in tp:
            return va.boundary_events[tp]
        if "ctr" in tp or "edge" in tp:
            return va.boundary_events[tp]
    elif tp in ("rpd_auc_csv", "meddist_auc_csv", "rpid_auc_csv"):
        return flatten_auc_entries(va, tp.replace("_auc_csv", ""))
    else:
        raise ArgumentError(tp)


def trnsForType(va, tp):
    """
    Selects and returns training sessions relevant to the specified analysis type.

    Parameters:
    - va (VideoAnalysis): The VideoAnalysis instance containing information about various
                          trials and experimental conditions.
    - tp (str): The type of analysis, which determines the set of training sessions to be
                returned. This influences which trials are considered relevant based on the
                analysis focus (e.g., positional PI, reward PI, etc.).

    Returns:
    - list: A list of trainings deemed relevant for the specified analysis type. The criteria
            for relevance vary by analysis type, with some types requiring specific subsets of
            trials or even excluding certain trials based on experimental conditions.

    Note:
    The returned list of trials is instrumental in conducting analyses that are tailored to
    specific experimental conditions or objectives. By filtering trials based on the analysis
    type, this function facilitates focused and relevant data analysis.
    """
    if tp == "ppi":
        return [] if opts.rdp else va.posPITrns
    elif tp in ("rpi", "rpid", "rpipd"):
        return va.rewardPITrns
    elif tp == "rdp":
        return va.trns[-1:] if opts.rdp else []
    else:
        return va.trns


def typeCalc(tc):
    """
    Parses a type-calculation string to identify the analysis type and whether it pertains to
    calculated rewards.

    Parameters:
    - tc (str): A string combining the analysis type with an optional 'c' flag, separated by a
                dash. The flag 'c' indicates that the analysis refers to calculated rewards,
                which are based on the trajectory of the fly entering the training circle,
                rather than actual rewards that involve the delivery of a stimulus.

    Returns:
    - (str, bool): A tuple where the first element is the analysis type and the second element
                   is a boolean indicating whether the analysis pertains to calculated rewards
                   (True if 'c' is present, otherwise False).

    Examples:
    - typeCalc("atb-c") returns ("atb", True), indicating an analysis type of 'atb' with
      calculated rewards.
    - typeCalc("adb") returns ("adb", False), indicating an analysis type of 'adb' without
      specifying reward calculation type.
    """
    ps = tc.split("-")
    return ps[0], ps[1] == "c" if len(ps) > 1 else False


def checkValues(vas, tp, calc, a):
    """
    Validates that data for 'bad' trajectories are marked as NaN.

    Parameters:
    - vas (list[VideoAnalysis]): A list of VideoAnalysis objects, each representing analysis
                                 results for a video.
    - tp (str): The type of analysis being conducted, which affects which trajectories are
                considered.
    - calc (bool): Indicates the nature of the rewards being analyzed: True for calculated
                   rewards based on trajectories, and False for actual rewards.
    - a (numpy.ndarray): An array containing the analysis data. It is expected to have
                         dimensions corresponding to [video index, analysis dimension,
                         trajectory/bucket index].

    Raises:
    - AssertionError: If any 'bad' trajectory identified by VideoAnalysis objects does not
                      have its corresponding data set to NaN in the array.

    """
    fs = fliesForType(vas[0], tp, calc)
    npf = int(a.shape[2] / len(fs))
    for i, va in enumerate(vas):
        for f in fs:
            if va._bad(f):
                assert np.all(np.isnan(a[i, :, f * npf : (f + 1) * npf]))


def drawLegend(tp, ng, nf, nrp, gls, customizer):
    """
    Generates and adds a legend to the plot based on the experimental setup, including
    distinguishing between experimental and control groups, and accommodating for various
    plotting preferences such as font size and location.

    Parameters:
    - tp ng, nf, nrp, gls: As previously defined.
    - customizer: Plot customizer with font size attributes.
    """
    kwargs = compact_legend_spacing(customizer.in_plot_font_size)
    if gls:
        gls = [normalize_multiline_label(gl) for gl in gls]
    prop_dict = {"style": "italic"}
    if ng == 1 and nf == 2 and not P:
        # Single group with exp vs yok: show both explicitly
        exp_color, yok_color = get_palette(tp)
        kwargs["labels"] = ["Experimental", "Yoked"]
        kwargs["handles"] = [
            plt.Line2D([], [], color=exp_color, linestyle="-"),
            plt.Line2D([], [], color=yok_color, linestyle="-"),
        ]
        kwargs["loc"] = "best"
    elif gls and (not P or LEG):
        if customizer.font_size_customized:
            kwargs["loc"] = "best"
        elif tp in ("rpd", "rpd_exp_min_yok"):
            kwargs["loc"] = 1
            prop_dict["size"] = "medium"
        else:
            kwargs["loc"] = 1 if nrp else 4
            prop_dict["size"] = "medium"
    kwargs["prop"] = prop_dict
    if not gls and "labels" not in kwargs:
        return None
    return plt.legend(**kwargs)


def plotRewards(
    va,
    tp,
    a,
    trns,
    gis,
    gls,
    vas=None,
    save_auc_types=None,
    sli_extremes=None,  # None | "top" | "bottom" | "both"
    sli_fraction=None,  # legacy shared fraction; retained for compatibility
    sli_top_fraction=None,  # Optional[float]
    sli_bottom_fraction=None,  # Optional[float]
    sli_training_idx=None,  # which training index to compute extremes
    sli_selected=None,  # optional precomputed (bottom, top)
    num_trainings=None,  # optional training control; legacy first-N limit or heatmap selector
    sli_custom_selection=None,  # Optional[List[int]], indices into vas
    sli_custom_label=None,  # Optional[str]
    plot_fly_roles=None,  # Optional iterable of fly role indices to draw
    output_suffix=None,  # Optional filename suffix appended before extension
):
    """
    Plots reward data from Drosophila behavior analysis.

    This function visualizes the reward data collected from experiments involving Drosophila,
    grouping the data according to user-defined criteria and displaying it in a meaningful way
    to facilitate behavioral analysis.

    Parameters:
        - va (VideoAnalysis): An instance of VideoAnalysis representing the analysis of a single video.
        - tp (str): The type of plot to generate, which determines how the data is visualized.
        - a (numpy.ndarray): An array of data to be plotted, structured to match the requirements
                            of the specified plot type.
        - trns (list[Training]): A list of Training instances, each containing training data for
                                the Drosophila involved in the analysis.
        - gis (list[int]): Indices specifying the group to which each VideoAnalysis instance belongs.
        - gls (list[str]): Labels for each group, used for annotating the plot.
        - vas (list[VideoAnalysis]): A list of VideoAnalysis instances, each analysis corresponding
                                    to a different video.
        - num_trainings (str | None): Optional training control. For these plots it keeps
                                    the legacy meaning of showing the first N trainings
                                    when a single integer is provided. Default None shows all.

    Returns:
        - The function does not return a value but generates and displays a plot based on the
        provided data and parameters.

    Raises:
        - ValueError: If any of the input parameters are invalid or not in the expected format.
        - RuntimeError: If there's an issue generating the plot.
    """

    def _pct_tag(frac):
        if frac is None:
            return ""
        return str(int(round(frac * 100)))

    nrp = tp == "nrpp"
    rpi, rpip = tp in ("rpi", "rpip"), tp in ("rpip", "rpipd")
    r_diff = tp in ("rpid", "rpipd")
    sli_axis = (
        load_plot_sli_axis_limits(opts, selected_groups=bool(sli_extremes))
        if r_diff
        else None
    )
    diff_tp = r_diff or "exp_min_yok" in tp
    bnd_contact = tp in ("wall", "agarose", "boundary")
    num_events = tp == "agarose"
    evts_per_rwd = tp == "agarose_per_rwd"
    pct_time = tp in (
        "agarose_pct_edge",
        "agarose_pct_ctr",
        "boundary_pct_edge",
        "boundary_pct_ctr",
    )
    bnd_turn = "_turn" in tp
    visit_dur = "_dur" in tp
    rpd = tp == "rpd"
    meddist = tp == "meddist"
    commag = tp == "commag"
    agarose_dual = tp == "agarose_dual_circle"
    turnback_dual = tp == "turnback_dual_circle"
    rrd_mean_dist = tp == "rrd_mean_dist"
    auc_to_csv = r_diff or rpd
    psc = tp in ("psc_conc", "psc_shift")
    pcm, turn_rad, pivot = tp == "pcm", tp == "turn", tp == "pivot"
    circle = pcm or turn_rad or pivot
    post = nrp or rpip
    nnpb = va.rpiNumNonPostBuckets if rpip else va.numNonPostBuckets
    fs, ng = fliesForType(va, tp), gis.max() + 1
    plot_fs = tuple(fs if plot_fly_roles is None else plot_fly_roles)
    plot_fs = tuple(f for f in plot_fs if f in fs)
    if not plot_fs:
        plot_fs = tuple(fs)
    nf = len(fs)

    # CSV AUC values are data products, not statistical plot annotations.
    # Capture them before optional learner-subset filtering and regardless of
    # how many comparison groups are being plotted.
    if save_auc_types and tp in save_auc_types and vas is not None:
        store_auc_entries(vas, tp, a, nf)

    # Pair the displayed RPD curves using only their own bucket eligibility.
    # Union the exclusions so both means, CIs, and tests use the same pairs;
    # keep the raw measurements and experimental-only plot independent.
    paired_rpd = rpd and nf == 2 and 0 in plot_fs and 1 in plot_fs
    if paired_rpd:
        a = propagate_nans(a)

    # Normalize SLI fraction metadata for labeling / filenames.
    # New-style side-specific fractions override the legacy shared fraction.
    if sli_top_fraction is None:
        sli_top_fraction = sli_fraction
    if sli_bottom_fraction is None:
        sli_bottom_fraction = sli_fraction
    if sli_top_fraction is None and sli_bottom_fraction is None and sli_extremes:
        sli_top_fraction = 0.1
        sli_bottom_fraction = 0.1
    sli_both_linestyles = [
        spec[3]
        for spec in sli_extreme_plot_specs(
            top=None,
            bottom=None,
            top_fraction=sli_top_fraction,
            bottom_fraction=sli_bottom_fraction,
        )
    ]

    # --- Apply custom SLI-based subset, if requested ---
    if sli_custom_selection is not None and _tp_supports_sli_defined_subsets(tp):
        selected = np.asarray(sli_custom_selection, dtype=int)
        a = a[selected, :, :]

        # Single group: all selected are in group 0
        gis = np.zeros(len(selected), dtype=int)
        if sli_custom_label is not None and getattr(opts, "sli_set_op", None):
            parts = [sli_custom_label]

            # Add training/bucket specs:
            if getattr(opts, "sli_pos", None):
                trn, bkt = opts.sli_pos.split(",")
                parts.append(f"[pos: T{trn},B{bkt}]")

            if getattr(opts, "sli_neg", None):
                trn, bkt = opts.sli_neg.split(",")
                parts.append(f"[neg: T{trn},B{bkt}]")
            gls = [" ".join(parts)]
        else:
            gls = [sli_custom_label]
        ng = 1

    if sli_extremes and _tp_supports_sli_defined_subsets(tp):
        if sli_selected is not None:
            bottom, top = sli_selected
            bottom = [] if bottom is None else bottom
            top = [] if top is None else top
        else:
            # need raw_4 shaped array (video, training, fly, bucket)
            use_training_mean = bool(getattr(opts, "sli_use_training_mean", False))
            sli_min_valid_buckets = int(
                getattr(opts, "sli_min_valid_sync_buckets", 3)
            )
            skip_k = int(getattr(opts, "skip_first_sync_buckets", 0) or 0)
            n_videos = len(vas)
            n_trains = len(trns)
            n_flies = len(va.flies)
            nb = a.shape[2] // n_flies
            raw_4 = a.reshape((n_videos, n_trains, n_flies, nb))
            sli_ser = compute_sli_per_fly(
                raw_4,
                sli_training_idx,
                bucket_idx=None,
                average_over_buckets=use_training_mean,
                skip_first_sync_buckets=skip_k,
                min_valid_buckets=sli_min_valid_buckets,
            )
            bottom, top = select_fractional_groups(
                sli_ser,
                top_fraction=sli_top_fraction,
                bottom_fraction=sli_bottom_fraction,
            )
            bottom = [] if bottom is None else bottom
            top = [] if top is None else top

        if sli_extremes == "bottom":
            selected = bottom
            selected_groups = [0] * len(selected)
            gls = [pct_label("Bottom", sli_bottom_fraction)]
        elif sli_extremes == "top":
            selected = top
            selected_groups = [0] * len(selected)
            gls = [pct_label("Top", sli_top_fraction)]
        elif sli_extremes == "both":
            extreme_specs = sli_extreme_plot_specs(
                top=top,
                bottom=bottom,
                top_fraction=sli_top_fraction,
                bottom_fraction=sli_bottom_fraction,
            )
            selected = [idx for _, indices, _, _ in extreme_specs for idx in indices]
            selected_groups = [
                group_idx
                for group_idx, (_, indices, _, _) in enumerate(extreme_specs)
                for _ in indices
            ]
            gls = [label for _, _, label, _ in extreme_specs]
        if tp == "rpid" and sli_extremes and getattr(opts, "log_fly_grps", False):
            log_fly_group("SLI_BOTTOM_LEARNERS", bottom, vas)
            log_fly_group("SLI_TOP_LEARNERS", top, vas)
        # Now filter a down to just those flies
        selected = np.asarray(selected, dtype=int)
        a = a[selected, :, :]
        if sli_extremes == "both":
            gis = np.asarray(selected_groups, dtype=int)
        else:
            gis = np.zeros(len(selected), dtype=int)
        ng = len(gls)

    palette = get_palette(tp)
    nb, (meanC, fly2C) = int(a.shape[2] / nf), FLY_COLS

    def getVals(g, b=None, delta=False, f1=None, i_idx=None):
        if i_idx is None:
            i_idx = i

        vis = np.flatnonzero(gis == g)

        def gvs(f):
            o = f * nb
            return a[vis, i_idx, o : o + nb] if b is None else a[vis, i_idx, o + b]

        return gvs(0) - gvs(1) if delta else gvs(f1 if f1 is not None else f)

    def _panel_bucket_top_geom_for_current_axis(i_idx, f):
        fly_roles = plot_fs if joinF else [f]

        tops = []
        for j in range(nb):
            vals = []
            for f_plot in fly_roles:
                for g_plot in range(ng):
                    mci_g = util.meanConfInt(
                        getVals(g_plot, j, False, f1=f_plot, i_idx=i_idx)
                    )
                    top = mci_g[2] if np.isfinite(mci_g[2]) else mci_g[0]
                    if np.isfinite(top):
                        vals.append(top)
            tops.append(max(vals) if vals else np.nan)
        return tops

    def _panel_bucket_geom_bounds_for_current_axis(i_idx, f):
        fly_roles = plot_fs if joinF else [f]

        panel_top = -np.inf
        panel_bottom = np.inf

        for j in range(nb):
            for f_plot in fly_roles:
                for g_plot in range(ng):
                    mci_g = util.meanConfInt(
                        getVals(g_plot, j, False, f1=f_plot, i_idx=i_idx)
                    )
                    top = mci_g[2] if np.isfinite(mci_g[2]) else mci_g[0]
                    bot = mci_g[1] if np.isfinite(mci_g[1]) else mci_g[0]

                    if np.isfinite(top):
                        panel_top = max(panel_top, top)
                    if np.isfinite(bot):
                        panel_bottom = min(panel_bottom, bot)

        return panel_bottom, panel_top

    def _text_final_y(txt):
        if hasattr(txt, "_final_y_"):
            return float(txt._final_y_)
        if hasattr(txt, "_y_"):
            return float(txt._y_)
        return None

    def _relayout_bucket_n_labels(texts, *, x_pos, min_gap):
        ordered = sorted(
            texts,
            key=lambda txt: (
                float(getattr(txt, "_y_", np.nan)),
                int(getattr(txt, "_group_idx_", 0)),
            ),
        )
        last_y = None
        for txt in ordered:
            y = _text_final_y(txt)
            if y is None or not np.isfinite(y):
                continue
            if last_y is not None:
                y = max(float(y), float(last_y) + float(min_gap))
            txt.set_x(float(x_pos))
            txt.set_y(float(y))
            txt._final_y_ = float(y)
            last_y = float(y)
        return last_y

    meanOnly, showN, showV, joinF, fillBtw = True, True, False, True, True
    showPG, showPP = True, True  # p values between groups, for post
    showPFL = (
        True if not opts.hidePltTests else False
    )  # p values between first and last buckets
    showPT = not P if not opts.hidePltTests else False  # p values between trainings
    if (
        rpi
        or rpd
        or diff_tp
        or meddist
        or commag
        or agarose_dual
        or turnback_dual
        or rrd_mean_dist
    ):
        showPFL = False
        showPT = False
    showSS = not P  # speed stats
    if (
        "_dur" in tp
        or psc
        or num_events
        or meddist
        or commag
        or rpi
        or rpd
        or agarose_dual
        or turnback_dual
        or rrd_mean_dist
    ):
        showSS = False
    useAxLimsForStatsVerticalAlignment = (
        circle
        or num_events
        or evts_per_rwd
        or pct_time
        or visit_dur
        or psc
        or rpd
        or meddist
        or commag
        or agarose_dual
        or turnback_dual
        or rrd_mean_dist
    )
    useDynamicAxisLims = (
        circle
        or num_events
        or visit_dur
        or psc
        or meddist
        or commag
        or rpd
        or diff_tp
        or agarose_dual
        or turnback_dual
        or rrd_mean_dist
    )
    if sli_axis is not None and sli_axis.fixed:
        useDynamicAxisLims = False
    useMidPlotAUCVerticalAlignment = (
        rpi
        or r_diff
        or circle
        or bnd_contact
        or evts_per_rwd
        or pct_time
        or bnd_turn
        or "dbr" in tp
        or rpd
        or meddist
        or commag
        or "no_contact" in tp
        or diff_tp
    )
    hideAUCCumulative = (
        diff_tp or meddist or rpd or agarose_dual or turnback_dual or rrd_mean_dist
    )
    legend = None
    if showSS and vas:
        speed, stpFr = (
            np.array([getattr(va, k) for va in vas]) for k in ("speed", "stopFrac")
        )
        speed, stpFr = (np.nanmean(a, axis=0) for a in (speed, stpFr))
    nr = 1 if joinF else len(plot_fs)
    bl, blf = bucketLenForType(tp)
    xs = (np.arange(nb) + (-(nnpb - 1) if post else 1)) * bl
    if nrp:
        ylim = [0, 60]
    elif bnd_contact:
        ylim = [0, 15]
    elif tp == "dbr":
        ylim = [0, 1600]
    elif tp == "rpd":
        ylim = [0, 60]
    elif tp == "rpd_exp_min_yok":
        ylim = [0, 60]
    elif tp == "meddist":
        ylim = [0, 10]
    elif tp == "meddist_exp_min_yok":
        ylim = [-0.5, 0.5]
    elif tp == "agarose_dual_circle_exp_min_yok":
        ylim = [-0.5, 0.5]
    elif tp == "turnback_dual_circle_exp_min_yok":
        ylim = [-0.5, 0.5]
    elif agarose_dual or turnback_dual:
        ylim = [0, 1]
    elif rrd_mean_dist:
        ylim = list(default_sync_bucket_ylim("rrd_mean_dist"))
    elif commag:
        ylim = list(default_sync_bucket_ylim("commag"))
    elif tp == "dbr_no_contact":
        ylim = [0, 150]
    elif tp == "max_ctr_d_no_contact":
        ylim = [0, 40]
    elif "turn_duration" in tp:
        if "_exp_min_yok" in tp:
            ylim = [-2, 2]
        else:
            ylim = [0, 2]
    elif tp in ("psc_conc", "psc_shift"):
        ylim = [0, 100]
    elif pct_time:
        ylim = [0, 100]
    elif tp.startswith("agarose_dur") or tp.startswith("boundary_dur"):
        ylim = [0, 5]
    elif tp == "agarose_per_rwd":
        ylim = [0, 15]
    elif r_diff:
        if sli_axis.fixed:
            ylim = list(sli_axis.limits)
        else:
            ylim = [-0.25, 0.25]
    else:
        ylim = [-1, 1]
    if circle:
        ylim[0] = 0
    lbls, fbv = collections.defaultdict(list), []
    tas = 2 * [None]  # index: 0:under curve, 1:between curves
    if P and F2T:
        trns = trns[:2]

    # Apply optional user-specified training limit
    limit = _parse_num_trainings_limit(num_trainings)
    if limit is not None:
        trns = trns[:limit]

    nc = len(trns)
    figsize = pch(
        ([5.33, 11.74, 18.18][nc - 1], 4.68 * nr), ((10, 15, 20)[nc - 1], 5 * nr)
    )
    axs = plt.subplots(nr, nc, figsize=figsize)[1]
    if nr == 1:
        if nc == 1:
            axs = np.array([[axs]])
        else:
            axs = axs[None]
    annotation_texts_by_ax = collections.defaultdict(list)
    auc_texts_by_ax = collections.defaultdict(list)

    def _track_annotation_text(ax, txt):
        if txt is not None:
            annotation_texts_by_ax[ax].append(txt)
        return txt

    def _add_auc_text(ax, x, y, label, *, size, base_y):
        txt = util.pltText(x, y, label, size=size, color="0")
        txt._y_ = base_y
        txt._final_y_ = y
        _track_annotation_text(ax, txt)
        auc_texts_by_ax[ax].append(txt)
        return txt

    def _auc_base_y(panel_top, ann_span):
        anchor = panel_top if np.isfinite(panel_top) else global_geom_top
        return anchor + 0.16 * ann_span

    def _subplot_title(t, f):
        title = ("post %d" % t.n) if post else t.name()
        if joinF:
            return title
        return ("%s " % title if f == 0 else "") + "fly %d" % (f + 1)

    mci_min, mci_max = None, None

    global_geom_top = -np.inf
    global_geom_bottom = np.inf

    for f_scan in plot_fs:
        for i_scan in range(len(trns)):
            panel_bottom, panel_top = _panel_bucket_geom_bounds_for_current_axis(
                i_scan, f_scan
            )
            if np.isfinite(panel_top):
                global_geom_top = max(global_geom_top, panel_top)
            if np.isfinite(panel_bottom):
                global_geom_bottom = min(global_geom_bottom, panel_bottom)

    if not np.isfinite(global_geom_top):
        global_geom_top = ylim[1]
    if not np.isfinite(global_geom_bottom):
        global_geom_bottom = ylim[0]

    global_ann_span = max(ylim[1], global_geom_top) - min(ylim[0], global_geom_bottom)

    for f in plot_fs:
        if tp in (
            "rpid",
            "rpipd",
            "rpd",
            "rpd_exp_min_yok",
            "meddist",
            "meddist_exp_min_yok",
            "commag",
            "commag_exp_min_yok",
        ):
            exp_color, yok_color = palette[0], palette[1]
            mc = exp_color if f == 0 else yok_color
        else:
            mc = fly2C if joinF and f == 1 else meanC
        for i, t in enumerate(trns):
            nosym = not t.hasSymCtrl()
            comparable = not ((nf == 1 and nosym) or psc)
            ax = axs[0 if joinF else f, i]
            plt.sca(ax)
            if P and f == 0:
                plt.locator_params(axis="y", nbins=5)
            # delta: return difference between fly 0 and fly 1
            if not meanOnly:
                # plot line for each video
                assert ng == 1
                for v in range(a.shape[0]):
                    ys = a[v, i, f * nb : (f + 1) * nb]
                    fin = np.isfinite(ys)
                    plt.plot(
                        xs[fin],
                        ys[fin],
                        color="skyblue" if f == 0 else "tomato",
                        marker="o",
                        ms=3,
                    )
            if i == 0 and f == 0:
                if not rpip and not r_diff:
                    all_line_vals = []
                    for grp_idx in range(ng):
                        for f_idx in (0,) if diff_tp else va.flies:
                            line_vals = np.array(
                                [
                                    util.meanConfInt(
                                        getVals(grp_idx, b, False, f1=f_idx)
                                    )[0]
                                    for b in range(nb)
                                ]
                            ).T
                            all_line_vals.append(line_vals)
                else:
                    all_line_vals = []
            # plot mean and confidence interval
            mci_by_group = []
            for g in range(ng):
                mci = np.array([util.meanConfInt(getVals(g, b)) for b in range(nb)]).T
                mci_by_group.append(mci)
            bucket_top_geom = _panel_bucket_top_geom_for_current_axis(i, f)
            panel_geom_vals = [y for y in bucket_top_geom if np.isfinite(y)]
            panel_geom_top = max(panel_geom_vals) if panel_geom_vals else ylim[1]
            ann_span = global_ann_span
            for g in range(ng):  # group
                if pcm:
                    rewardsAvgs = np.mean(
                        [
                            list(rewards)
                            for rewards in [
                                va.numRewardsTot[1][0][slice(opts.yoked, None, 2)]
                                for va in np.asarray(vas)[np.flatnonzero(gis == g)]
                            ]
                            if len(
                                np.flatnonzero(
                                    [len(rewardGrp) == nb for rewardGrp in rewards]
                                )
                            )
                            == len(rewards)
                        ],
                        axis=0,
                    )
                    assert rewardsAvgs.shape == (nc, nb)
                mci = np.array([util.meanConfInt(getVals(g, b)) for b in range(nb)]).T

                if not np.all(np.isnan(mci[2, :])):
                    mci_min = (
                        min(mci_min, np.nanmin(mci[1, :]))
                        if mci_min is not None
                        else np.nanmin(mci[1, :])
                    )

                if not np.all(np.isnan(mci[2, :])):
                    mci_max = (
                        max(mci_max, np.nanmax(mci[2, :]))
                        if mci_max is not None
                        else np.nanmax(mci[2, :])
                    )

                if turn_rad or pivot:
                    ylim[1] = 8 if turn_rad else 50
                    # 4 rows: mean, lower bound, upper bound, number samples
                if not (rpip and f == 1 and not nosym):
                    for j in range(3):
                        ys = mci[j, :]
                        fin = np.isfinite(ys)
                        linestyles = (
                            sli_both_linestyles
                            if sli_extremes == "both"
                            else ["-", "--", ":"]
                        )
                        if j == 0 or not fillBtw:
                            (line,) = plt.plot(
                                xs[fin],
                                ys[fin],
                                color=mc,
                                marker="o",
                                ms=3 if j == 0 else 2,
                                mec=mc,
                                linewidth=2 if j == 0 else 1,
                                linestyle=linestyles[g] if j == 0 else linestyles[1],
                            )
                            if i == 0 and j == 0 and f == 0 and gls:
                                line.set_label(gls[g] + (" yoked-ctrl" if f else ""))
                        if j == 2 and fillBtw:
                            plt.fill_between(
                                xs[fin], mci[1, :][fin], ys[fin], color=mc, alpha=0.15
                            )

                    if useDynamicAxisLims and mci_max is not None:
                        if mci_min is not None and mci_min < ylim[0]:
                            new_ymin = mci_min * 1.2
                            ylim[0] = new_ymin
                        if mci_max is not None and mci_max > ylim[1]:
                            # Base headroom factor (works even when fonts are default)
                            base_pad = 1.1

                            if getattr(customizer, "font_size_customized", False):
                                extra = 1 + 0.6 * (customizer.increase_factor - 1)
                                pad_factor = base_pad * extra
                            else:
                                pad_factor = base_pad
                            new_ymax = mci_max * pad_factor
                            ylim[1] = new_ymax
                    # sample sizes
                    if showN and (not nrp or i == 0) and (ng == 1 or f == 0):
                        for j, n in enumerate(mci[3, :1] if nrp else mci[3, :]):
                            if n > 0:
                                lblText = (
                                    "%.2f" % rewardsAvgs[i + f][j] if pcm else "%d" % n
                                )
                                key = util.join("|", (i, j))

                                group_geom_y = mci[0, j]
                                if not np.isfinite(group_geom_y):
                                    continue

                                base_y_for_count = group_geom_y + 0.018 * ann_span
                                occupied_ys = [group_geom_y]

                                y_pos, va_align = pick_above_or_expand(
                                    base_y_for_count,
                                    occupied_ys,
                                    ylim,
                                    span_override=ann_span,
                                )
                                if y_pos is None:
                                    continue

                                txt = util.pltText(
                                    xs[j],
                                    y_pos,
                                    lblText,
                                    ha="center",
                                    size=customizer.in_plot_font_size,
                                    color=".2",
                                )
                                txt._y_ = group_geom_y
                                txt._final_y_ = y_pos
                                txt._group_idx_ = int(g)
                                txt._data_point_y_ = float(group_geom_y)
                                txt._data_marker_size_points_ = 3.0
                                lbls[key].append(txt)
                                _track_annotation_text(ax, txt)
                                stack_top = _relayout_bucket_n_labels(
                                    lbls[key],
                                    x_pos=xs[j],
                                    min_gap=0.06 * ann_span,
                                )
                                if (
                                    stack_top is not None
                                    and np.isfinite(stack_top)
                                    and stack_top > ylim[1] - 0.02 * ann_span
                                ):
                                    ylim[1] = float(stack_top) + 0.05 * ann_span
                    # values
                    if showV:
                        for j, y in enumerate(mci[0, :]):
                            if np.isfinite(y):
                                util.pltText(
                                    xs[j],
                                    y - 0.08 * (30 if nrp else 1),
                                    ("%%.%df" % (1 if nrp else 2)) % y,
                                    ha="center",
                                    size=customizer.in_plot_font_size,
                                    color=".2",
                                )
                # For a single plotted group, compare paired experimental/yoked
                # AUCs when both curves are present.  Experimental-only and
                # already-differenced plots instead test their signed AUCs
                # against zero.  Run after the final curve for training index 1.
                show_single_group_auc = (
                    ng == 1
                    and g == ng - 1
                    and f == plot_fs[-1]
                    and i == 1
                    and (rpi or r_diff or rpd or tp == "rpd_exp_min_yok")
                    and not opts.hidePltTests
                )
                if show_single_group_auc:
                    primary_fly = 0 if 0 in plot_fs else plot_fs[0]
                    primary_series = getVals(0, None, False, f1=primary_fly)
                    reference_series = (
                        getVals(0, None, False, f1=1)
                        if not diff_tp and 0 in plot_fs and 1 in plot_fs
                        else None
                    )
                    auc_result = compute_single_group_auc_test(
                        primary_series,
                        reference_series=reference_series,
                    )
                    if auc_result is not None:
                        if useMidPlotAUCVerticalAlignment:
                            base_y_for_auc = _auc_base_y(panel_geom_top, ann_span)
                            occupied_panel_ys = [
                                y
                                for y in [panel_geom_top]
                                if y is not None and np.isfinite(y)
                            ]
                            ys_auc, va_align = pick_above_or_expand(
                                base_y_for_auc,
                                occupied_panel_ys,
                                ylim,
                                span_override=ann_span,
                            )
                        else:
                            base_y_for_auc = (
                                -0.79 if nosym else pch(-0.55, -0.46)
                            )
                            avoid_ys = [
                                (
                                    txt._final_y_
                                    if hasattr(txt, "_final_y_")
                                    else getattr(txt, "_y_", None)
                                )
                                for text_list in lbls.values()
                                for txt in text_list
                                if hasattr(txt, "_y_")
                                or hasattr(txt, "_final_y_")
                            ]
                            avoid_ys = [y for y in avoid_ys if y is not None]
                            ys_auc, va_align = pick_non_overlapping_y(
                                base_y_for_auc,
                                avoid_ys,
                                ylim,
                                prefer="above",
                            )

                        if ys_auc is not None:
                            _add_auc_text(
                                ax,
                                0.05 * (xs[-1] + 2 * bl - xs[0]),
                                ys_auc,
                                format_auc_annotation(
                                    "AUC",
                                    auc_result.ns,
                                    auc_result.p_value,
                                ),
                                size=pch(12, customizer.font_size * TIME_PLOT_STATS_FONT_SCALE),
                                base_y=base_y_for_auc,
                            )

                # t-test p values
                if (
                    showPG
                    and ng == 2
                    and g == 1
                    and f == 0
                    or showPG
                    and ng == 1
                    and f == nf - 1
                    or rpip
                    and showPP
                    and ng == 1
                    and f == nf - 1
                    and comparable
                    or diff_tp
                    and ng == 1
                ) and not nrp:
                    if g == 1:
                        cmpg = True
                        dlt = nosym and (nf >= 2)
                    else:
                        cmpg = False
                        dlt = (nf >= 2) and nosym and (not diff_tp)
                    tpm = np.array(
                        [
                            (
                                ttest_ind(getVals(0, b, dlt), getVals(1, b, dlt))
                                if cmpg
                                else ttest_rel(
                                    getVals(0, b, f1=0), getVals(0, b, f1=1)
                                )
                                if paired_rpd
                                else ttest_1samp(getVals(0, b, dlt, 0), 0)
                            )[:2]
                            + (np.nanmean(getVals(int(cmpg), b)),)
                            for b in range(nb)
                        ]
                    ).T
                    # 3 rows: t-test t and p and mean for g == int(cmpg)
                    assert util.isClose(mci[0, :], tpm[2, :])
                    for j, p in enumerate(tpm[1, :]):
                        txts_here = lbls.get(util.join("|", (i, j)), [])
                        strs = util.p2stars(p, nanR="")
                        avoid_ys = [
                            t._final_y_ if hasattr(t, "_final_y_") else t._y_
                            for t in txts_here
                        ]
                        avoid_ys = [
                            y for y in avoid_ys if y is not None and np.isfinite(y)
                        ]

                        geom_y = bucket_top_geom[j]
                        occupied_ys = avoid_ys + (
                            [geom_y] if np.isfinite(geom_y) else []
                        )
                        fallback_y = mci[0, j]
                        if occupied_ys:
                            anchor_y = max(occupied_ys)
                        elif np.isfinite(mci[0, j]):
                            anchor_y = mci[0, j]
                        else:
                            continue
                        base_y_for_star = anchor_y + 0.04 * ann_span

                        ys, va_align = pick_above_or_expand(
                            base_y_for_star,
                            occupied_ys,
                            ylim,
                            span_override=ann_span,
                        )
                        txt = util.pltText(
                            xs[j],
                            ys,
                            strs,
                            ha="center",
                            va=va_align,
                            size=customizer.in_plot_font_size,
                            color="0",
                            weight="bold",
                        )
                        txt._y_ = anchor_y
                        txt._final_y_ = ys
                        txt._firstSm_ = False
                        txt._ontp_ = True
                        sample_size_texts = [
                            text
                            for text in txts_here
                            if hasattr(text, "_data_point_y_")
                        ]
                        if sample_size_texts:
                            txt._sample_size_texts_ = tuple(sample_size_texts)
                        key = util.join("|", (i, j))
                        lbls[key].append(txt)
                        _track_annotation_text(ax, txt)

                        if i == 0:
                            all_line_vals.append([ys])

                    # AUC
                    if ng > 1 and not tp == "rpip" and not opts.hidePltTests:
                        if useMidPlotAUCVerticalAlignment:
                            base_y_for_auc = _auc_base_y(panel_geom_top, ann_span)

                            occupied_panel_ys = [
                                y
                                for y in [panel_geom_top]
                                if y is not None and np.isfinite(y)
                            ]

                            ys, va_align = pick_above_or_expand(
                                base_y_for_auc,
                                occupied_panel_ys,
                                ylim,
                                span_override=ann_span,
                            )
                        else:
                            base_y_for_auc = -0.79 if nosym else pch(-0.55, -0.46)

                            avoid_ys = [
                                (
                                    t._final_y_
                                    if hasattr(t, "_final_y_")
                                    else getattr(t, "_y_", None)
                                )
                                for tlist in lbls.values()
                                for t in tlist
                                if hasattr(t, "_y_") or hasattr(t, "_final_y_")
                            ]
                            avoid_ys = [y for y in avoid_ys if y is not None]

                            ys, va_align = pick_non_overlapping_y(
                                base_y_for_auc,
                                avoid_ys,
                                ylim,
                                prefer="above",
                            )

                        printed_header = False
                        for btwn in pch((False,), (False, True)):
                            # Skip when not saving AUCs or when control symmetry / single-fly make btwn invalid
                            cond1 = (not auc_to_csv) or btwn
                            cond2 = (nosym and not btwn) or (nf == 1 and btwn)
                            if diff_tp and not btwn:
                                if i == 1:
                                    pass  # allow AUC only for training 2 for exp-minus-yoked plots
                                else:
                                    continue
                            elif cond1 and cond2:
                                continue
                            a_ = tuple(
                                signed_auc_values(getVals(x, None, btwn))
                                for x in (0, 1)
                            )
                            if tas[btwn] is None:
                                tas[btwn] = a_
                            else:
                                tas[btwn] = util.tupleAdd(tas[btwn], a_)
                            if auc_to_csv and cond2:
                                if diff_tp and i == 1:
                                    pass
                                else:
                                    continue
                            tot_types = (False,) if hideAUCCumulative else (False, True)
                            for tot in tot_types:
                                if i == 0 and tot:
                                    continue

                                def getA(g):
                                    values = (
                                        (
                                            (
                                                tas[0][g] + a_[g]
                                                if nosym
                                                else tas[btwn][g]
                                            )
                                            if tot
                                            else a_[g]
                                        )
                                    )
                                    return auc_or_abc_test_values(
                                        values,
                                        between_curves=btwn,
                                    )

                                try:
                                    a0, a1 = getA(0), getA(1)
                                except (
                                    TypeError
                                ):  # triggered, e.g., for 3x center training
                                    continue
                                if tot:
                                    prefix = "total "
                                else:
                                    prefix = ""
                                if nosym and tot:
                                    if nf == 1 or not btwn:
                                        label = "AUC"
                                    else:
                                        label = "AUC + ABC"
                                else:
                                    if btwn:
                                        label = "ABC"
                                    else:
                                        label = "AUC"
                                nm = pcap(f"{prefix}{label}")
                                tpn = ttest_ind(
                                    a0,
                                    a1,
                                    "%s, %s"
                                    % (
                                        "training 1-%d" % (i + 1) if tot else t.name(),
                                        nm,
                                    ),
                                    silent=True,
                                )
                                if i == 0 and not printed_header and tpn[4] is not None:
                                    print(
                                        "\narea under reward index curve or between curves "
                                        + "by group:"
                                    )
                                    printed_header = True
                                if tpn[4] is not None:
                                    print(tpn[4])

                                txt = _add_auc_text(
                                    ax,
                                    0.05 * (xs[-1] + 2 * bl - xs[0]),
                                    ys,
                                    format_auc_annotation(
                                        nm,
                                        (tpn[2], tpn[3]),
                                        tpn[1],
                                    ),
                                    size=pch(12, customizer.font_size * TIME_PLOT_STATS_FONT_SCALE),
                                    base_y=base_y_for_auc,
                                )

                runPFL = showPFL and ng == 1 and f == 0 and not post and comparable
                runPT = showPT and ng == 1 and f == 0 and not post and comparable
                if runPFL or runPT:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", r"Mean of empty slice")
                        ms_group0 = np.array(
                            [np.nanmean(getVals(0, b)) for b in range(nb)]
                        )
                        if nf > 1:
                            ms_group1 = np.array(
                                [np.nanmean(getVals(0, b, f1=True)) for b in range(nb)]
                            )
                        else:
                            ms_group1 = None
                        if ms_group1 is not None:
                            max_mean_value = max(
                                np.nanmax(ms_group0), np.nanmax(ms_group1)
                            )
                            min_mean_value = min(
                                np.nanmin(ms_group0), np.nanmin(ms_group1)
                            )
                        else:
                            max_mean_value = max(ms_group0)
                            min_mean_value = min(ms_group0)
                # t-test first vs. last
                if showPFL and ng == 1 and f == 0 and not post and comparable:
                    lb = nb - 1
                    while True:
                        tpn = ttest_rel(getVals(0, 0, nosym), getVals(0, lb, nosym))
                        if tpn[3] < 2 and lb > 1:
                            lb = lb - 1
                        else:
                            break
                    assert util.isClose(mci[0, :], ms_group0)
                    x1, x2 = xs[0], xs[lb]
                    col = "0"
                    if np.isfinite(max_mean_value):
                        # candidate base y just above the higher of the two bars
                        base_y = max_mean_value
                        keys = [util.join("|", (i, j)) for j in (0, lb)]
                        txts_near = sum([lbls.get(k, []) for k in keys], [])
                        avoid_ys = [
                            (t._final_y_ if hasattr(t, "_final_y_") else t._y_)
                            for t in txts_near
                        ]
                        y_star, va_align = pick_non_overlapping_y(
                            base_y, avoid_ys, ylim, prefer="above"
                        )

                        # draw the connecting line at y_star - small offset
                        h = 0.03 * ann_span
                        y_line = y_star - 0.5 * h
                        plt.plot(
                            [
                                x1,
                                x1,
                                x2,
                                x2,
                            ],
                            [y_line, y_star, y_star, y_line],
                            lw=1.5,
                            c=col,
                        )

                        # draw the significance stars at y_star
                        util.pltText(
                            (x1 + x2) * 0.5,
                            y_star,
                            util.p2stars(tpn[1]),
                            ha="center",
                            va=va_align,
                            size=pch(11, customizer.in_plot_font_size),
                            color=col,
                            weight="bold",
                        )
                # t-test between trainings
                if showPT and ng == 1 and f == 0 and not post and comparable:
                    assert len(fbv) == i
                    fbv.append(getVals(0, 0, nosym))
                    if i > 0 and t.hasSymCtrl() == trns[0].hasSymCtrl():
                        tpn = ttest_rel(fbv[0], fbv[i])

                        util.pltText(
                            xs[0],
                            (
                                ylim[0] + 0.90 * ann_span
                                if useAxLimsForStatsVerticalAlignment
                                else -0.7
                            ),
                            "1st bucket, t1 vs. t%d (n=%d): %s"
                            % (i + 1, min(tpn[2], tpn[3]), util.p2stars(tpn[1], True)),
                            size=customizer.in_plot_font_size,
                            color="0",
                        )
                # speed stats
                if showSS and ng == 1 and f == 1 and not post:
                    for f1 in va.flies:
                        i1 = i * 2 + f1
                        util.pltText(
                            xs[1],
                            (
                                (0.80 - 0.05 * f1) * ann_span
                                if useAxLimsForStatsVerticalAlignment
                                else -0.83 - f1 * 0.11
                            ),
                            "%s: %s/s: %s, stop: %s"
                            % (
                                flyDesc(f1),
                                "mm" if SPEED_ON_BOTTOM else "px",
                                util.join(", ", speed[i1], p=1),
                                util.join(", ", stpFr[i1], p=2),
                            ),
                            size=customizer.in_plot_font_size,
                            color="0",
                        )
            if f == 0 or not joinF:
                plt.title(
                    maybe_sentence_case(pcap(_subplot_title(t, f)))
                )
                xlabel_text = sync_bucket_endpoint_xlabel(bl, post=post)
                if opts.plot_rewards_xlabel is not None:
                    xlabel_text = str(opts.plot_rewards_xlabel)
                plt.xlabel(maybe_sentence_case(pcap(xlabel_text)))
                if not P or i == 0:
                    ylabels = dict(
                        nrp="circle enter events",
                        turn="average turn radius (mm)",
                        pivot="number of pivots",
                        pcm="proportion circular motion",
                        wall="wall-contact events per reward",
                        agarose="agarose contact events",
                        agarose_per_rwd="agarose contact events per reward",
                        boundary="boundary contact events",
                        dbr=DIST_BTWN_REWARDS_LABEL % "",
                        dbr_no_contact=DIST_BTWN_REWARDS_LABEL
                        % " (no preceding wall contact)",
                        max_ctr_d_no_contact="mean of max dists. from center\n(trajectories w/"
                        " no preceding wall contact)",
                        r_no_contact=CONTACTLESS_RWDS_LABEL,
                        rpid="SLI",
                        rpipd="SLI",
                        rpd="RPD (m⁻¹)",
                        rpd_exp_min_yok="Yoked-subtracted RPD (m⁻¹)",
                        agarose_dual_circle="dual-circle agarose avoidance ratio",
                        agarose_dual_circle_exp_min_yok="dual-circle agarose avoidance ratio\n$(\\text{exp} - \\text{yok})$",
                        turnback_dual_circle="dual-circle reward turnback ratio",
                        turnback_dual_circle_exp_min_yok="dual-circle reward turnback ratio\n$(\\text{exp} - \\text{yok})$",
                        rrd_mean_dist="Reward return distance [mm]",
                        meddist="median dist. to reward\ncircle center [mm]",
                        meddist_exp_min_yok="med. dist. to center [mm]\n$(\\text{exp} - \\text{yok})$",
                        commag="COM distance from reward center (mm)",
                        commag_exp_min_yok="COM distance from reward center (mm)\n"
                        "$(\\text{exp} - \\text{yok})$",
                    )
                    if opts.prefCircleSlideRad:
                        ylabels["psc_conc"] = PSC_LABEL % (
                            "reward-aligned",
                            opts.prefCircleSlideRad,
                        )
                        ylabels["psc_shift"] = PSC_LABEL % (
                            "shifted 2 cm down",
                            opts.prefCircleSlideRad,
                        )
                    if opts.turn:
                        label_variant = {"_exp_min_yok": ", exp - yoked", "": ""}
                        for turn_boundary in opts.turn:
                            for variant in label_variant:
                                ylabels["%s_turn%s" % (turn_boundary, variant)] = (
                                    TURN_LABEL % (turn_boundary, label_variant[variant])
                                )
                                ylabels[
                                    "%s_turn_duration%s" % (turn_boundary, variant)
                                ] = TURN_DURATION_LABEL % (label_variant[variant])
                                for turn_tp in ("inside", "outside"):
                                    ylabels[
                                        "%s_line_%s_turn%s"
                                        % (turn_tp, turn_boundary, variant)
                                    ] = TURN_LABEL % (
                                        turn_boundary,
                                        label_variant[variant],
                                    )
                                    ylabels[
                                        "%s_line_%s_turn_duration%s"
                                        % (turn_tp, turn_boundary, variant)
                                    ] = TURN_DURATION_LABEL % (label_variant[variant])
                    for name, boundary_orientation in (
                        ("agarose-adjacent", "agarose_adj"),
                        ("all", "all"),
                    ):
                        ylabels["r_no_contact_%s" % boundary_orientation] = (
                            CONTACTLESS_RWDS_LABEL % name
                        )
                    for boundary_tp in ("agarose", "boundary"):
                        for ellipse_ref_pt in ("edge", "ctr"):
                            ylabels["%s_dur_%s" % (boundary_tp, ellipse_ref_pt)] = (
                                "%s contact duration (s)\n(%s ellipse ref. pt.)"
                                % (boundary_tp, ellipse_ref_pt)
                            )
                            ylabels[f"{boundary_tp}_pct_{ellipse_ref_pt}"] = (
                                f"% time {'over agarose' if boundary_tp == 'agarose' else 'past boundary'}\n"
                                f"(ellipse {'center' if ellipse_ref_pt == 'ctr' else 'edge'})"
                            )
                    y_label_tp = tp
                    if y_label_tp.startswith("ctr_") or y_label_tp.startswith("edge_"):
                        y_label_tp = "_".join(y_label_tp.split("_")[1:])
                    ylabel_text = (
                        str(opts.plot_rewards_ylabel)
                        if opts.plot_rewards_ylabel is not None
                        else ylabels.get(y_label_tp, "reward index")
                    )
                    plt.ylabel(
                        maybe_sentence_case(
                            pcap(ylabel_text)
                        )
                    )
                draw_reward_reference_line(ax, tp, opts)
                if post:
                    plt.xlim(xs[0] - bl, xs[-1] + bl)
                    plt.ylim(*ylim)
                    if nnpb > 0:  # "training end" line
                        xl = xs[nnpb - 1]
                        plt.plot(
                            [xl, xl],
                            ylim,
                            color="0.5",
                            linewidth=2,
                            linestyle="--",
                            zorder=1,
                        )
                else:
                    plt.xlim(0, xs[-1])
                    plt.ylim(*ylim)
                apply_sync_bucket_xticks(ax, xs)
            if i == 0 and f == 0 and not psc:
                legend = drawLegend(tp, ng, len(plot_fs), nrp, gls, customizer)

    fig = plt.gcf()
    all_axes = fig.get_axes()
    if useDynamicAxisLims and mci_max is not None:
        for ax in all_axes:
            ax.set_ylim(ylim[0], ylim[1])

    if annotation_texts_by_ax:
        for _ in range(2):
            prev_ymax = float(ylim[1])
            for ax in all_axes:
                ax.set_ylim(ylim[0], ylim[1])
            for ax, texts in annotation_texts_by_ax.items():
                resolve_annotation_text_overlaps(ax, texts, ylim)
            if float(ylim[1]) <= prev_ymax + 1e-12:
                break
        for ax in all_axes:
            ax.set_ylim(ylim[0], ylim[1])

    if legend is not None:
        fig.canvas.draw()  # ensures renderer exists

        # Convert legend bbox to figure coords
        legend_bbox = legend.get_window_extent(fig.canvas.renderer)
        legend_bbox_fig = legend_bbox.transformed(fig.transFigure.inverted())
        legend_y_mid = 0.5 * (legend_bbox_fig.y0 + legend_bbox_fig.y1)

        # Check rendered label boxes against the legend box. A y-only check can
        # falsely trigger from annotations in neighboring subplots.
        overlapping_label_centers = []
        for ax in all_axes:
            for txt in ax.texts:
                s = txt.get_text()
                if "*" in s or s == "ns" or re.fullmatch(r"\d+", s):
                    try:
                        text_bbox_fig = txt.get_window_extent(
                            renderer=fig.canvas.renderer
                        ).transformed(fig.transFigure.inverted())
                    except Exception:
                        continue
                    if text_bbox_fig.overlaps(legend_bbox_fig):
                        overlapping_label_centers.append(
                            0.5 * (text_bbox_fig.y0 + text_bbox_fig.y1)
                        )

        # Compute all axes’ y-lims
        ylim_vals = [ax.get_ylim() for ax in all_axes]
        y_spans = [y1 - y0 for (y0, y1) in ylim_vals]
        mean_span = np.mean(y_spans)
        med_span = np.median(y_spans)

        if not rpi and overlapping_label_centers and max(overlapping_label_centers) >= legend_y_mid:
            # Legend overlaps top labels → expand upward
            delta_y_global = min(0.2 * mean_span, 0.3 * med_span)
            ymin_global = min(y0 for (y0, _) in ylim_vals)
            ymax_global = max(y1 for (_, y1) in ylim_vals) + delta_y_global
            for ax in all_axes:
                ax.set_ylim(ymin_global, ymax_global)
            ylim[0], ylim[1] = ymin_global, ymax_global
        elif not rpi and overlapping_label_centers:
            # Legend overlaps bottom labels → shift downward
            delta_y_global = min(0.35 * mean_span, 0.35 * med_span)
            ymin_global = min(y0 for (y0, _) in ylim_vals) - delta_y_global
            ymax_global = max(y1 for (_, y1) in ylim_vals)
            for ax in all_axes:
                ax.set_ylim(ymin_global, ymax_global)
            ylim[0], ylim[1] = ymin_global, ymax_global

        if annotation_texts_by_ax:
            for _ in range(2):
                prev_ymax = float(ylim[1])
                for ax, texts in annotation_texts_by_ax.items():
                    resolve_annotation_text_overlaps(ax, texts, ylim)
                if float(ylim[1]) <= prev_ymax + 1e-12:
                    break
            for ax in all_axes:
                ax.set_ylim(ylim[0], ylim[1])
    if not nrp:
        plt.subplots_adjust(wspace=opts.wspace)
    if tp in ("wall", "agarose") and va.ct is CT.htl:
        if tp == "agarose":
            boundary_orientation = "tb"
        else:
            boundary_orientation = va.wall_orientations[va.wall_orientation_idx]
        plt.gcf().text(
            0.9,
            0.9,
            "contact-event thresholds:\nlower: %.2fmm horiz, %.2fmm vert"
            "\nupper: %.2fmm horiz, %.2fmm vert"
            % (
                getattr(
                    va.trx[0],
                    "%s_%s_event_start_dist_threshold_horiz"
                    % (tp, boundary_orientation),
                ),
                getattr(
                    va.trx[0],
                    "%s_%s_event_start_dist_threshold_vert"
                    % (tp, boundary_orientation),
                ),
                getattr(
                    va.trx[0],
                    "%s_%s_event_end_dist_threshold_horiz" % (tp, boundary_orientation),
                ),
                getattr(
                    va.trx[0],
                    "%s_%s_event_end_dist_threshold_vert" % (tp, boundary_orientation),
                ),
            ),
        )
    if tp == "wall":
        boundary_orientation = va.wall_orientations[va.wall_orientation_idx]
        if boundary_orientation == "all":
            wall_txt = "all"
        elif boundary_orientation == "tb":
            wall_txt = "top & bot."
        elif boundary_orientation == "lr":
            wall_txt = "left & right"
        elif boundary_orientation == "agarose_adj":
            wall_txt = "agarose-adjacent"
        plt.gcf().text(0.1, 0.95, "walls analyzed for contact events: %s" % wall_txt)
    imgFiles = dict(
        nrpp=REWARDS_IMG_FILE,
        pcm=CIRCULAR_MOTION_IMG_FILE,
        turn=TURN_RADIUS_IMG_FILE,
        rpi=REWARD_PI_IMG_FILE,
        rpid=REWARD_PI_DIFF_IMG_FILE,
        rpipd=REWARD_PI_POST_DIFF_IMG_FILE,
        rpip=REWARD_PI_POST_IMG_FILE,
        pivot=PIVOT_IMG_FILE,
        dbr=DIST_BTWN_REWARDS_FILE % "",
        dbr_no_contact=DIST_BTWN_REWARDS_FILE % "contactless_",
        max_ctr_d_no_contact=MAX_DIST_REWARDS_FILE,
        psc_conc=PSC_CONC_IMG_FILE,
        psc_shift=PSC_SHIFT_IMG_FILE,
        rpd=RPD_IMG_FILE % "",
        rpd_exp_min_yok=RPD_IMG_FILE % "_exp_min_yok",
        agarose_dual_circle=AGAROSE_AVOID_IMG_FILE % "",
        agarose_dual_circle_exp_min_yok=AGAROSE_AVOID_IMG_FILE % "_exp_min_yok",
        turnback_dual_circle=TURNBACK_TURN_IMG_FILE % "",
        turnback_dual_circle_exp_min_yok=TURNBACK_TURN_IMG_FILE % "_exp_min_yok",
        rrd_mean_dist=RRD_MEAN_DIST_IMG_FILE,
        meddist=MED_DIST_TO_REWARD_FILE % "",
        meddist_exp_min_yok=MED_DIST_TO_REWARD_FILE % "_exp_min_yok",
        commag=COM_DIST_TO_REWARD_FILE % "",
        commag_exp_min_yok=COM_DIST_TO_REWARD_FILE % "_exp_min_yok",
    )

    if opts.turn:
        for boundary_tp in opts.turn:
            for ellipse_ref_pt in ("edge", "ctr"):
                for variant in ("", "_exp_min_yok"):
                    imgFiles[
                        "%s_%s_turn%s" % (ellipse_ref_pt, boundary_tp, variant)
                    ] = TURN_IMG_FILE % (
                        f"{ellipse_ref_pt}_",
                        boundary_tp,
                        "",
                        variant,
                    )
                    imgFiles[
                        "%s_%s_turn_duration%s" % (ellipse_ref_pt, boundary_tp, variant)
                    ] = TURN_IMG_FILE % (
                        f"{ellipse_ref_pt}_",
                        boundary_tp,
                        "_duration_",
                        variant,
                    )
                    for turn_tp in ("inside_line_", "outside_line_"):
                        imgFiles["%s%s_turn%s" % (turn_tp, boundary_tp, variant)] = (
                            TURN_IMG_FILE % (turn_tp, boundary_tp, "", variant)
                        )
                        imgFiles[
                            "%s%s_turn_duration%s" % (turn_tp, boundary_tp, variant)
                        ] = TURN_IMG_FILE % (
                            turn_tp,
                            boundary_tp,
                            "_duration_",
                            variant,
                        )
    for boundary_orientation in ("agarose_adj", "all"):
        imgFiles["r_no_contact_%s" % boundary_orientation] = (
            CONTACTLESS_RWDS_IMG_FILE % ("%s_walls" % boundary_orientation)
        )

    for bnd in (
        "agarose",
        "boundary",
        "wall",
    ):
        for ellipse_ref_pt in ("edge", "ctr"):
            imgFiles[bnd] = CONTACT_EVENT_IMG_FILE % (ellipse_ref_pt, bnd)
            if bnd in ("agarose", "boundary"):
                imgFiles[f"{bnd}_dur_{ellipse_ref_pt}"] = (
                    CONTACT_EVENT_DURATION_IMG_FILE % (ellipse_ref_pt, bnd)
                )
                imgFiles[f"{bnd}_pct_{ellipse_ref_pt}"] = (
                    CONTACT_EVENT_PCT_TIME_IMG_FILE % (ellipse_ref_pt, bnd)
                )
    imgFiles["agarose_per_rwd"] = CONTACT_EVENT_PER_RWD_IMG_FILE % ("edge", "agarose")
    if customizer.font_size_customized:
        wrap_x_axis_labels = True
        try:
            wrap_x_axis_labels = float(customizer.font_size) < 20.0
        except (TypeError, ValueError):
            pass
        customizer.adjust_padding_proportionally(
            compact_horizontal_spacing=nc > 1,
            wrap_legend_labels=False,
            wrap_x_axis_labels=wrap_x_axis_labels,
        )

    if legend is not None:
        apply_adaptive_legend_axes_edge_inset(legend.axes, legend)

    if sli_axis is not None and sli_axis.fixed:
        plotted_bounds = [v for v in (mci_min, mci_max) if v is not None]
        warn_if_sli_values_clipped(
            plotted_bounds, sli_axis.limits, context=f"{tp} plot"
        )
        customizer.set_fixed_y_axes(plt.gcf().get_axes(), sli_axis.limits)

    apply_sync_bucket_ytick_spacing(
        plt.gcf().get_axes(),
        getattr(opts, "sync_bucket_y_tick_spacing", None),
    )

    # RI has the same bounded scale in training and post-training plots.
    # Apply after layout/tick overrides so decorations cannot expand the range.
    if rpi:
        customizer.set_fixed_y_axes(plt.gcf().get_axes(), (-1.0, 1.0))

    # Earlier passes measure physical label gaps on provisional axes. Font
    # padding and restoring a fixed range change the data-to-display scale,
    # so reflow count/star stacks on the final axes without expanding them.
    # AUC blocks have their own placement pass below and must not lift stars.
    if rpi or (sli_axis is not None and sli_axis.fixed):
        for ax, texts in annotation_texts_by_ax.items():
            auc_texts = set(auc_texts_by_ax.get(ax, ()))
            resolve_annotation_text_overlaps(
                ax,
                [text for text in texts if text not in auc_texts],
                list(ax.get_ylim()),
            )

    if rpi:
        if getattr(opts, "reward_pi_zero_line", True) and getattr(
            opts, "reward_pi_zero_line_alpha", 1.0
        ) > 0:
            for ax, texts in annotation_texts_by_ax.items():
                dodge_annotation_reference_line(ax, texts)

    # Recheck the legend after the final count/star pass: compacting those
    # stacks can move stars into a legend that was clear on provisional axes.
    # Settle its position before AUC blocks are fitted around it.
    if sli_axis is not None and sli_axis.fixed:
        if ng == 2 and legend is not None:
            legend = move_two_group_legend_below_data_if_annotation_overlap(
                legend.axes,
                legend,
                annotation_texts_by_ax.get(legend.axes, ()),
            )

    # Fit and place complete AUC/ABC blocks after padding, legend placement
    # and fixed-axis handling have established the final axes rectangle.
    for ax, texts in auc_texts_by_ax.items():
        for text in texts:
            place_auc_annotation(ax, text, upper_only=post and rpi)

    for ax, texts in annotation_texts_by_ax.items():
        pad_sample_size_labels_over_markers(ax, texts)

    base, ext = os.path.splitext(imgFiles[tp] % blf)
    suffix_parts = []
    if sli_extremes:
        if sli_extremes == "bottom":
            suffix_parts.append(f"_bottom{_pct_tag(sli_bottom_fraction)}")
        elif sli_extremes == "top":
            suffix_parts.append(f"_top{_pct_tag(sli_top_fraction)}")
        elif sli_extremes == "both":
            suffix_parts.append(
                f"_bottom{_pct_tag(sli_bottom_fraction)}_top{_pct_tag(sli_top_fraction)}"
            )

    if (
        sli_custom_selection is not None
        and _tp_supports_sli_defined_subsets(tp)
        and getattr(opts, "sli_set_op", None)
    ):
        op_tag = opts.sli_set_op
        op_slug = op_tag.replace("_", "-")

        bits = [op_slug]

        if getattr(opts, "sli_pos", None):
            trn_str, bkt_str = opts.sli_pos.split(",")
            bits.append(f"posT{trn_str}B{bkt_str}")

        if getattr(opts, "sli_neg", None):
            trn_str, bkt_str = opts.sli_neg.split(",")
            bits.append(f"negT{trn_str}B{bkt_str}")

        suffix_parts.append("_sli_" + "_".join(bits))

    suffix = "".join(suffix_parts)
    if output_suffix:
        suffix += str(output_suffix)
    outfile = f"{base}{suffix}{ext}"
    writeImage(outfile, format=opts.imageFormat)
    plt.close()


# - - -


# plot turn angles and run lengths
def plotRdpStats(vas, gls, tpTa=True):
    if tpTa:
        binW = 10
        bins = np.arange(-180, 180.1, binW)
        cntr, barW, barO = (bins[:-1] + bins[1:]) / 2, 0.35 * binW, 0.4 * binW
    else:
        cntr, barW, barO = np.array([0]), 0.35, 0.4
    nb, nf, flies = len(cntr), [], vas[0].flies
    plt.figure(figsize=(15 if tpTa else 4, 6))
    for f in flies:
        if gls and f == 1:
            continue
        for g in range(len(gls) if gls else 1):  # group
            byFly = []
            for va in vas:
                if gls and va.gidx != g:
                    continue
                if tpTa:
                    ta = va.rdpTA[f]
                    rdpTA = np.concatenate(ta if ta else [[]]) * 180 / np.pi
                    if len(rdpTA) >= RDP_MIN_TURNS:
                        hist, edg = np.histogram(rdpTA, bins=bins, density=True)
                        byFly.append(hist * binW)
                else:
                    mll = va.rdpAvgLL[f]
                    if not np.isnan(mll):
                        byFly.append(mll)
            nf.append(len(byFly))
            byFly = np.array(byFly)
            mci = np.array([util.meanConfInt(byFly[:, b]) for b in range(nb)]).T
            # 4 rows: see plotRewards()
            assert util.isClose(mci[0, :], np.mean(byFly, axis=0))
            bars = plt.bar(
                cntr + barO * (f + g - 0.5),
                mci[0],
                align="center",
                width=barW,
                color=FLY_COLS[f],
                edgecolor=FLY_COLS[f],
                linewidth=1,
                fill=False if g else True,
                yerr=[mci[0] - mci[1], mci[2] - mci[0]],
                ecolor=".6",
                capsize=0,
                error_kw=dict(elinewidth=2),
            )
            if gls:
                bars.set_label(gls[g])

    # labels etc.
    plt.title(va.rdpInterval)
    plt.xlabel("turn angle [degrees]" if tpTa else "")
    plt.ylabel("relative frequency" if tpTa else "average run length [pixels]")
    if not tpTa:
        plt.xlim(-2, 2)
        plt.ylim(0, plt.ylim()[1] * 1.2)
        plt.xticks([])
    tf = plt.gca().transAxes
    if gls:
        plt.legend(loc=1, prop=dict(size="medium", style="italic"))
        plt.text(
            0.9 if tpTa else 0.72,
            0.75,
            "n=%d,%d" % tuple(nf),
            size="small",
            color=".2",
            transform=tf,
        )
    else:
        for f in flies:
            yt = (0.85 if tpTa else 0.9) - f * 0.06
            plt.text(
                0.86 if tpTa else 0.6,
                yt,
                "fly %d" % (f + 1),
                color=FLY_COLS[f],
                transform=tf,
            )
            plt.text(
                0.915 if tpTa else 0.8,
                yt,
                "n=%d" % nf[f],
                size="small",
                color=".2",
                transform=tf,
            )

    writeImage(TURN_ANGLES_IMG_FILE if tpTa else RUN_LENGTHS_IMG_FILE)


# plot heatmaps
def plotHeatmaps(vas):
    cache_path = getattr(opts, "hm_map_export", None)
    if cache_path and opts.bg is not None:
        raise ValueError("--hm-map-export does not support chamber backgrounds (--bg)")
    cache_rows = []
    pairing_active = bool(
        getattr(opts, "hm_pair_export", None) or getattr(opts, "hm_pair_manifest", None)
    )
    if max(va.gidx for va in vas) > 0:
        if pairing_active:
            raise ValueError("Heatmap pairing requires a single video group per run")
        return
    prob = True  # show probabilities (preferred)
    cmap = util.mplColormap()  # alternatives: inferno, gray, etc.
    usesb = False  # Seaborn heatmaps have lines for alpha < 1
    va0, alpha = vas[0], 1 if opts.bg is None else opts.bg
    trns, lin, flies = va0.trns, opts.hm == OP_LIN, va0.flies
    heatmap_text_size = float(pch(12, opts.fontSize))
    hm_sync_bucket = getattr(opts, "hm_sync_bucket", None)
    hm_head_minutes = getattr(opts, "hm_sync_bucket_head_minutes", None)
    hm_tail_minutes = getattr(opts, "hm_sync_bucket_tail_minutes", None)
    if hm_head_minutes is not None:
        hm_bucket_portion = (
            f", first {util.formatFloat(hm_head_minutes, 1)} min"
        )
    elif hm_tail_minutes is not None:
        hm_bucket_portion = f", last {util.formatFloat(hm_tail_minutes, 1)} min"
    else:
        hm_bucket_portion = ""
    periods = tuple(getattr(opts, "hm_periods", ("training", "post")))
    if P and F2T:
        trns = trns[:2]
    train_indices = _resolve_heatmap_training_indices(trns, opts.num_trainings)
    vas, eligibility_only = prepare_paired_heatmaps(vas, opts, train_indices)
    if eligibility_only:
        return
    if pairing_active:
        # Pair selection is based on the experimental fly, but the retained
        # recordings still render their experimental and yoked-control maps.
        va0 = vas[0]
        trns = va0.trns
    trns = [trns[i] for i in train_indices]
    has_training_panels = any(period != "pre" for period in periods)
    nc = max(1, len(trns) if has_training_panels else 1)
    imgs, nsc = [], 2 if va0.ct is CT.regular else 1
    nsr, nf = 1 if va0.noyc else 3 - nsc, len(flies)
    if va0.ct is CT.regular:
        fig = plt.figure(figsize=(4 * nc, 3 * len(periods)))
    elif va0.ct is CT.htl:
        fig = plt.figure(figsize=(3.1 * nc, 3 * len(periods) * nsr))
    elif va0.ct is CT.large:
        fig = plt.figure(figsize=(3.1 * nc, 3 * len(periods) * nsr))
    elif va0.ct is CT.large2:
        fig = plt.figure(figsize=(3.1 * nc, 3 * len(periods) * nsr))
    gs = mpl.gridspec.GridSpec(
        len(periods),
        nc + 1,
        wspace=0.2,
        hspace=0.2 / nsr,
        width_ratios=[1] * nc + [0.07],
        top=0.9,
        bottom=0.05,
        left=0.05,
        right=0.95,
    )

    try:
        hm_vmax_pre, hm_vmax_main, hm_vmax_post = _parse_hm_bounds_arg(
            getattr(opts, "hm_vmax", None), "--pltHmVmax"
        )
    except Exception as e:
        raise ValueError(f"Invalid --pltHmVmax: {e}") from e

    try:
        hm_vmin_pre, hm_vmin_main, hm_vmin_post = _parse_hm_bounds_arg(
            getattr(opts, "hm_vmin", None), "--pltHmVmin"
        )
    except Exception as e:
        raise ValueError(f"Invalid --pltHmVmin: {e}") from e

    vmax_overrides = {
        "pre": hm_vmax_pre,
        "training": hm_vmax_main,
        "post": hm_vmax_post,
    }
    vmin_overrides = {
        "pre": hm_vmin_pre,
        "training": hm_vmin_main,
        "post": hm_vmin_post,
    }

    def hm(va, period, f, i_src=None):
        if period == "pre":
            return va.heatmapPre[f]
        maps = va.heatmapPost if period == "post" else va.heatmap
        return maps[f][i_src]

    for row_idx, period in enumerate(periods):
        cache_row = []
        panels = (
            [(None, va0.trns[0])]
            if period == "pre"
            else list(zip(train_indices, trns))
        )
        cbar_ax = fig.add_subplot(gs[row_idx, nc])
        row_heatmap_axes, row_title_pairs = [], []
        mpms, nfs, vmins = [], [], []
        for i_src, t in panels:
            for f in flies:
                mps = []
                for va in vas:
                    mp, length = hm(va, period, f, i_src)[:2]
                    if mp is not None and np.sum(mp) > 0:
                        mps.append(mp / length if prob else mp)
                if not mps:
                    if period == "pre":
                        panel_desc = (
                            f"final {util.formatFloat(opts.hm_pre_minutes, 1)} min "
                            "of pre-training"
                        )
                    elif period == "training":
                        bucket_msg = (
                            f" sync bucket {hm_sync_bucket}{hm_bucket_portion}"
                            if hm_sync_bucket is not None
                            else ""
                        )
                        panel_desc = f"{t.name()}{bucket_msg}"
                    else:
                        panel_desc = f"post-training after {t.name()}"
                    raise ValueError(
                        f"No usable heatmap data for {panel_desc}, fly {f + 1}, "
                        f"row={'main' if period == 'training' else period}"
                    )
                mpm = np.mean(mps, axis=0)
                mpms.append(mpm)
                nfs.append(len(mps))
                vmins.append(np.amin(mpm[mpm > 0]))

        vmin = np.amin(vmins)
        vmax_computed = float(np.amax(mpms))
        vmax_override = vmax_overrides[period]
        vmax_used = float(vmax_override) if vmax_override is not None else vmax_computed
        row_name = "main" if period == "training" else period

        if lin:
            vmin1_default = 0.0
        else:
            vmin1_default = vmin / (vmax_used / vmin) ** 0.05

        vmin1_override = vmin_overrides[period]
        vmin1_used = (
            float(vmin1_override) if vmin1_override is not None else vmin1_default
        )

        if not lin and vmax_used <= vmin1_used:
            raise ValueError(
                f"Heatmap vmax ({vmax_used}) must be > vmin ({vmin1_used}) for log scaling "
                f"(row={row_name})"
            )
        print(
            f"[heatmaps v2] row={row_name} "
            f"vmin_used={vmin1_used:.6g} vmax_used={vmax_used:.6g} "
            f"(vmin_default={vmin1_default:.6g} vmax_computed={vmax_computed:.6g})"
        )
        for panel_idx, (i_src, t) in enumerate(panels):
            imgs1 = []
            gs1 = mpl.gridspec.GridSpecFromSubplotSpec(
                nsr,
                nsc,
                subplot_spec=gs[row_idx, panel_idx],
                wspace=0.06 if nsc > 1 else 0.0,
                hspace=0.045 if nsr > 1 else 0.0,
            )
            if period == "pre":
                ttl = pcap(
                    "pre %s min" % util.formatFloat(opts.hm_pre_minutes, 1)
                )
            elif period == "post":
                ttl = pcap(
                    "post %s min%s"
                    % (
                        util.formatFloat(opts.rpiPostBucketLenMin, 1),
                        "" if POST_SYNC is ST.fixed else " sync",
                    )
                )
            else:
                ttl = pcap(
                    f"{t.sname().upper()} SB{hm_sync_bucket}{hm_bucket_portion}"
                    if hm_sync_bucket is not None
                    else t.name()
                )
            for f in flies:
                map_idx = panel_idx * nf + f
                mp = mpms[map_idx]
                if not lin:
                    mp = np.maximum(mp, vmin1_used)
                if f == 0:
                    ttln = "n=%d" % nfs[map_idx]
                img = cv2.resize(
                    util.heatmap(mp, xform=None if lin else np.log),
                    (0, 0),
                    fx=HEATMAP_DIV,
                    fy=HEATMAP_DIV,
                )
                ax = fig.add_subplot(gs1[f])
                if usesb:
                    sns.heatmap(
                        mp,
                        ax=ax,
                        alpha=alpha,
                        square=True,
                        xticklabels=False,
                        yticklabels=False,
                        cmap=cmap,
                        vmax=vmax_used,
                        vmin=vmin1_used,
                        norm=(
                            None
                            if lin
                            else mpl.colors.LogNorm(vmin=vmin1_used, vmax=vmax_used)
                        ),
                        cbar=panel_idx == 0 and f == 0,
                        cbar_kws=(
                            None
                            if lin
                            else dict(
                                ticks=mpl.ticker.LogLocator(subs=(1.0, 3.0)),
                                format=heatmap_log_formatter(),
                            )
                        ),
                        cbar_ax=None if panel_idx or f else cbar_ax,
                    )
                else:
                    ai = ax.imshow(
                        mp,
                        alpha=alpha,
                        cmap=cmap,
                        vmin=(vmin1_used if lin else None),
                        vmax=(vmax_used if lin else None),
                        norm=(
                            None
                            if lin
                            else mpl.colors.LogNorm(
                                vmax=vmax_used,
                                vmin=vmin1_used,
                            )
                        ),
                        extent=[0, mp.shape[1], mp.shape[0], 0],
                    )
                    ax.set(xticks=[], yticks=[], aspect="equal")
                    ax.axis("off")
                    if panel_idx == 0 and f == 0:
                        kws = (
                            {}
                            if lin
                            else dict(
                                ticks=mpl.ticker.LogLocator(subs=(1.0, 3.0)),
                                format=heatmap_log_formatter(),
                            )
                        )
                        cb = ax.figure.colorbar(ai, cbar_ax, ax, **kws)
                        cb.outline.set_linewidth(0)
                        cb.solids.set_alpha(1)
                        cb.solids.set_cmap(util.alphaBlend(cmap, alpha))
                row_heatmap_axes.append(ax)
                xym = hm(va0, period, f, i_src)[2]
                if opts.bg is not None:  # add chamber background
                    wh = util.tupleMul(mp.shape[::-1], HEATMAP_DIV)
                    tl, br = (va0.xf.t2f(*xy) for xy in (xym, util.tupleAdd(xym, wh)))
                    ax.imshow(
                        va0.background()[tl[1] : br[1], tl[0] : br[0]],
                        extent=ax.get_xlim() + ax.get_ylim(),
                        cmap="gray",
                        vmin=0,
                        vmax=255,
                        zorder=-1,
                    )
                header_title = None
                sample_size_title = None
                if f == 0:
                    header_title = ax.set_title(ttl, loc="left")
                if (f == 0) == (nsc == 1):
                    sample_size_title = ax.set_title(ttln, loc="right")
                row_title_pairs.append((header_title, sample_size_title))
                if period == "training" and f == 0 and t.circles(f):
                    cx, cy, r = t.circles(f)[0]
                    if va0.ct is CT.htl:
                        cxy = util.tupleSub(va0.xf.f2t(cx, cy, f=va0.trxf[f]), xym)
                    else:
                        cxy = util.tupleSub(va0.mirror(va0.xf.f2t(cx, cy)), xym)
                    cv2.circle(img, util.intR(cxy), r, COL_W if lin else COL_BK, 1)
                    ax.add_artist(
                        mpl.patches.Circle(
                            util.tupleMul(cxy, 1.0 / HEATMAP_DIV),
                            r / HEATMAP_DIV,
                            color="w" if lin else "k",
                            fill=False,
                            linewidth=0.8,
                        )
                    )
                if cache_path:
                    circles = [
                        patch for patch in ax.patches
                        if isinstance(patch, mpl.patches.Circle)
                    ]
                    circle = circles[0] if circles else None
                    cache_row.append({
                        "probability": mpms[map_idx],
                        "column": panel_idx,
                        "fly": int(f),
                        "header": header_title.get_text() if header_title is not None else None,
                        "sample": sample_size_title.get_text() if sample_size_title is not None else None,
                        "circle": (
                            [float(circle.center[0]), float(circle.center[1]), float(circle.radius)]
                            if circle is not None else None
                        ),
                    })
                imgs1.append(img)
            imgs.append((util.combineImgs(imgs1, nc=nsc, d=5)[0], ttl + " (%s)" % ttln))
        apply_heatmap_text_layout(
            row_heatmap_axes,
            row_title_pairs,
            cbar_ax,
            heatmap_text_size,
        )
        imgs.extend([(None, "")] * (nc - len(panels)))
        cache_rows.append(cache_row)
    if cache_path:
        from src.plotting.heatmap_cache import save_heatmap_cache

        save_heatmap_cache(cache_path, cache_rows, {
            "figsize": fig.get_size_inches().tolist(), "nc": nc, "nsr": nsr, "nsc": nsc,
        }, cmap)
        print(f"[heatmaps v2] saved aggregate probability maps: {cache_path}")
    img = util.combineImgs(imgs, nc=nc)[0]
    writeImage(HEATMAPS_IMG_FILE % "", img)
    writeImage(HEATMAPS_IMG_FILE % 2, format=opts.imageFormat)
    oob = [util.basename(va.fn) for va in vas if va.heatmapOOB]
    if oob:
        warn("heatmaps out of bounds for %s" % util.commaAndJoin(oob))
    if False:  # for showing mean distance
        for f in flies:
            print(
                ">>> fly %d: %.3g"
                % (
                    f + 1,
                    np.mean([va.trx[f].mean_d for va in vas if not va.trx[f].bad()]),
                )
            )


def tlenVaVarForTp(va, tp):
    if tp == "combined":
        return va.t_lengths_for_plot
    elif tp == "contactless":
        return va.t_lengths_for_plot[va.t_length_contactless_mask]
    elif tp == "with_contact":
        return va.t_lengths_for_plot[~va.t_length_contactless_mask]


def tlenUpperBoundForTp(tp):
    combined, contactless, with_contact = [
        int(el) for el in opts.tlen_hist_ubound.split(",")
    ]
    return {
        "combined": combined,
        "contactless": contactless,
        "with_contact": with_contact,
    }[tp]


def tlenPlotTitleForTp(tp):
    return {
        "combined": "",
        "contactless": " \n(no contact between rewards)",
        "with_contact": " \n(only with contact between rewards)",
    }[tp]


def tlenPngFileForTp(tp):
    if tp == "combined":
        return ""
    return "_" + tp


def plot_angle_field_by_segment(vas, n_bins=10, data_type="velocity", gls=None):
    epsilon = 1e-10
    # note: no multi-group label support yet
    if gls is not None:
        gl = gls[0]
    else:
        gl = ""
    for i in range(2):  # Experimental and Control
        for j in range(len(vas[0].trns)):
            x = []
            y = []
            angles = []
            magnitudes = []
            circle = vas[0].trns[j].circles(i)[0]
            circle_ctr = vas[0].xf.f2t(circle[0], circle[1], f=vas[0].ef)
            circle_rad = circle[2]
            for va in vas:
                if not hasattr(va, "trns") or len(va.trns) == 0:
                    continue
                trj = va.trx[i]
                trn = va.trns[j]
                if trj.bad():
                    continue
                start, end = trn.start, trn.stop
                trj_x, trj_y = va.xf.f2t(
                    trj.flt["x"][start:end],
                    trj.flt["y"][start:end],
                    f=va.ef,
                )
                x.extend(trj_x[trj.walking[start:end]])
                y.extend(trj_y[trj.walking[start:end]])
                if data_type == "velocity":
                    angleTp = "vel"
                    magTp = "sp"
                elif data_type == "acceleration":
                    angleTp = "acc"
                    magTp = "accMag"
                angles.extend(
                    getattr(trj, "%sAngles" % angleTp)[start:end][
                        trj.walking[start:end]
                    ]
                )
                magnitudes.extend(
                    getattr(trj, magTp)[start:end][trj.walking[start:end]]
                )

            x_range = [np.nanmin(x), np.nanmax(x)]
            y_range = [np.nanmin(y), np.nanmax(y)]
            angles = np.array(angles)
            magnitudes = np.array(magnitudes)

            margin_x = 0.01 * (x_range[1] - x_range[0])
            margin_y = 0.01 * (y_range[1] - y_range[0])

            # Define spatial bins based on max x, y positions
            bins_x = np.linspace(x_range[0] - margin_x, x_range[1] + margin_x, n_bins)
            bins_y = np.linspace(y_range[0] - margin_y, y_range[1] + margin_y, n_bins)

            # Digitize the data to find the bin indices
            bin_idx_x = np.clip(np.digitize(x, bins_x) - 1, 0, None)
            bin_idx_y = np.clip(np.digitize(y, bins_y) - 1, 0, None)

            U = np.zeros((n_bins - 1, n_bins - 1))
            V = np.zeros((n_bins - 1, n_bins - 1))
            mean_vec_mag = np.zeros((n_bins - 1, n_bins - 1))
            avg_mag = np.zeros((n_bins - 1, n_bins - 1))

            # Use NumPy's unique to identify unique bin pairs
            unique_bins = np.unique(np.vstack([bin_idx_x, bin_idx_y]), axis=1)
            for bin_x, bin_y in unique_bins.T:
                mask = (bin_idx_x == bin_x) & (bin_idx_y == bin_y)
                angles_in_bin = angles[mask]
                if len(angles_in_bin):
                    x_avg = np.mean(np.cos(angles_in_bin))
                    y_avg = np.mean(np.sin(angles_in_bin))

                    mean_vec_mag[bin_y, bin_x] = np.sqrt(x_avg**2 + y_avg**2)
                    avg_mag[bin_y, bin_x] = np.mean(magnitudes[mask])

                    U[bin_y, bin_x] = x_avg
                    V[bin_y, bin_x] = y_avg

            mid_x = 0.5 * (bins_x[:-1] + bins_x[1:])
            mid_y = 0.5 * (bins_y[:-1] + bins_y[1:])
            X, Y = np.meshgrid(mid_x, mid_y)

            # Normalize U and V based on the magnitudes
            U /= mean_vec_mag + epsilon  # Add a small value to prevent division by zero
            V /= mean_vec_mag + epsilon

            plt.figure(figsize=(8, 10))
            plt.quiver(X, Y, U, V, avg_mag, cmap="viridis")
            plt.colorbar(label="Average %s Magnitude" % data_type.capitalize())
            plt.axis([x_range[0], x_range[1], y_range[0], y_range[1]])
            plt.gca().set_aspect("equal", adjustable="box")
            plt.gca().invert_yaxis()
            circle = patches.Circle(
                circle_ctr, circle_rad, fill=False, edgecolor="red", linewidth=2
            )
            plt.gca().add_patch(circle)
            plt.title(
                "%s Trajectories, Training %i" % (("Experimental", "Control")[i], j + 1)
            )
            plt.savefig(
                "imgs/htl_%s_%s_%s_vec_fld__t%i.png"
                % (gl, ("exp", "ctl")[i], data_type[:3], j)
            )


class LgTurnPlotter:
    PATCH_PALETTE = ["tomato", "forestgreen"]
    EDGE_PALETTE = ["darkred", "darkgreen"]

    def __init__(self, vas, gls):
        """
        Initializes the LgTurnPlotter instance with necessary data for plotting large turn
        distances.

        Parameters:
        - vas (list[VideoAnalysis]): A list of VideoAnalysis instances, each containing
          trajectory data (`trx`) and a group index (`gidx`) for the flies observed.
        - gls (list[str] or None): Group labels specifying the names of each group involved in
          the analysis. If `None`, groups will not be distinguished by label.

        Attributes:
        - nf (int): The number of frames in the first video analysis instance's trajectory,
          used as a reference for processing.
        - n_bins (int): The number of bins to use when calculating histograms for turn
          distances, derived from global options.
        - bins (numpy.ndarray): An array representing the bin edges for histogram
          calculations, spanning from 0 to 60.
        - num_plot_failures (int): Counter to track the number of plots skipped due to
          insufficient data.

        """
        self.nf = len(vas[0].trx)
        self.vas = vas
        self.gls = gls
        self.n_bins = opts.lg_turn_nbins
        self.bins = np.linspace(0, 8, self.n_bins + 1)
        self.num_plot_failures = 0

    def report_plot_failures(self):
        """
        Reports the number of plot failures due to insufficient sample size after attempting
        to plot large-turn distance histograms.

        Notes:
        - This method should be called after all plotting attempts have been made to provide a
          summary of any data limitations encountered.
        - It advises on possible solutions, such as including more data or adjusting the
          `minNumLT` threshold.
        """
        if self.num_plot_failures == 0:
            return
        print(
            "\nWarning: skipped plotting of %i large-turn distance histograms"
            " due to insufficient sample size." % self.num_plot_failures
        )
        print(
            "Either include more experimental data or reduce minNumLT"
            " (current value: %i)." % opts.minNumLT
        )

    def plt_turn_dists(self, tp):
        """
        Plots histograms of turn distances for each turn captured in the video analysis data.

        Parameters:
        - tp (str): Indicates the phase of the turn being analyzed, either "start" or "end",
          to focus on the relevant part of the trajectory data.

        Notes:
        - This method generates plots for individual turns as well as comparative plots
          between different types of turns (e.g., first vs third turn).
        - It is designed to provide insights into the distribution of turn distances across
          different experimental conditions or time points.
        """
        if self.gls is None:
            gis = np.array([0 for _ in range(len(self.vas))])
        else:
            gis = np.array([v.gidx for v in self.vas])
        for i in range(len(self.vas[0].trns)):
            self.plot_turn_dist_for_trn(i, tp, gis)
            self.plot_turn_dist_for_trn(i, tp, gis, exp_only=True)

        self.plot_turn_dist_trn1_vs_trn2(gis)
        self.plot_turn_dist_trn1_vs_trn3(gis)

    def calculate_histograms(self, fly_data):
        """
        Calculates histograms for turn distances, grouping data by experimental condition or
        fly type.

        Parameters:
        - fly_data (pandas.DataFrame): A data frame containing turn distance data and
                                       metadata for a single fly or group of flies.

        Returns:
        - (int, numpy.ndarray): A tuple containing the group index and the histogram of turn
                                distances, adjusted for bin width.

        """
        if len(self.t_idxs) > 1:
            group_idx = fly_data["trn"].iloc[0]
        else:
            if self.exp_only:
                group_idx = self.gls.index(fly_data["grp_lbl"].iloc[0])
            else:
                group_idx = fly_data["fly_tp"].iloc[0]
        hist, bin_edges = np.histogram(
            fly_data["distance"], bins=self.bins, density=True
        )
        bin_widths = np.diff(bin_edges)
        hist *= bin_widths
        return group_idx, hist

    def collect_raw_turns(self, t_idxs, gi=None, f=None, reset=False):
        """
        Collects raw turn data for specified turns, optionally filtering by group index and
        resetting the data collection.

        Parameters:
        - t_idxs (list[int]): Indices of turns to be collected.
        - gi (int, optional): Group index to filter the flies by their experimental group. If
                              `None`, no filtering is applied.
        - f (int, optional): Specifies the focus of the data collection, e.g., experimental
                             (0) or control (1) flies.
        - reset (bool, optional): If `True`, resets the current turn data storage before
                                  collecting new data.

        Notes:
        - This method is designed to aggregate turn data from multiple flies, considering
          their group and experimental condition.
        - It facilitates the detailed analysis of turn dynamics by collecting and organizing
          raw data for further processing.
        """
        if reset:
            self.turn_data = {
                "fly_id": [],
                "fly_tp": [],  # 0 for exp, 1 for ctrl
                "distance": [],
                "grp_lbl": [],
                "trn": [],
            }
        for va in self.vas:
            if va.gidx != gi:
                continue
            if len(self.turn_data["fly_id"]) == 0:
                fly_id = 0
            else:
                fly_id = self.turn_data["fly_id"][-1] + 1
            for i in t_idxs:
                ds = np.array(va.lg_turn_dists[f or 0][self.tp][i + 1])
                num_exits = len(ds)
                ds = ds[~np.isnan(ds)]
                num_turns = len(ds)
                if len(ds) < opts.minNumLT:
                    print(
                        "skipping fly",
                        f,
                        "in",
                        va.fn,
                        "-- too few turns for training",
                        i + 1,
                    )
                    continue
                if (
                    self.tp == "start"
                    and not hasattr(self, "cts_by_trn_df")
                    and not self.exp_only
                ):
                    self.cts_by_trn["fly_id"].append(fly_id)
                    self.cts_by_trn["fly_tp"].append(["exp", "yok"][f or 0])
                    self.cts_by_trn["Training"].append(i + 1)
                    self.cts_by_trn["grp_lbl"].append(
                        self.gls[gi] if self.gls is not None else None
                    )
                    self.cts_by_trn["n_exits"].append(num_exits)
                    self.cts_by_trn["n_turns"].append(num_turns)

                self.turn_data["fly_id"].extend([fly_id for _ in range(num_turns)])
                self.turn_data["fly_tp"].extend([f or 0 for _ in range(num_turns)])
                self.turn_data["distance"].extend(ds)
                self.turn_data["grp_lbl"].extend(
                    [
                        self.gls[gi] if self.gls is not None else None
                        for _ in range(num_turns)
                    ]
                )
                self.turn_data["trn"].extend([i for _ in range(num_turns)])

    def draw_dist_hist(self, t_idxs, gi=None):
        """
        Draws and saves histograms comparing the distribution of distances from the reward
        circle center during specified turns.

        This method performs a series of statistical analyses and visualizes the results in
        the form of histograms. It compares the average distance from the reward center for
        different turns or groups, calculates the statistical significance of differences
        observed, and visualizes overlap and confidence intervals.

        Parameters:
        - t_idxs (list[int]): Indices of turns to analyze. The method supports analyzing up to
                              two turns simultaneously.
        - gi (int, optional): Group index to filter the data by a specific experimental group.
                              This parameter is used when the data includes multiple groups
                              and only one group's data should be visualized.

        Notes:
        - This method handles data grouping, statistical testing (including t-tests and
          Mann-Whitney U tests), and visualization in one comprehensive procedure.
        - It dynamically adjusts the analysis based on the number of turns specified, whether
          the data pertains exclusively to experimental or control flies, and whether group
          labels are available.
        - It also incorporates error handling for unsupported turn index lengths and ensures
          data is appropriately filtered and categorized before analysis.
        - Visualization aspects include plotting histograms with error bars, indicating
          statistical significance directly on the plots, and generating a descriptive title
          and legend tailored to the specifics of the analysis being performed.
        - The method concludes by saving the generated figure to a designated directory with a
          filename reflecting the analysis details.

        Raises:
        - ValueError: If more than two turn indices are provided, indicating an attempt to
                      analyze more than is supported by the method's design.

        Example Usage:
        ```python
        plotter = LgTurnPlotter(vas=my_vas, gls=my_gls)
        plotter.draw_dist_hist(t_idxs=[0, 1], gi=0)
        ```

        This example would generate histograms comparing the first and second turns for flies
        in the first group, analyzing their distance from the reward circle center and saving
        the resulting plot.
        """
        if len(t_idxs) > 2:
            error("t_idx max allowed length: 2")
        self.turn_data = pd.DataFrame(self.turn_data)
        self.t_idxs = t_idxs
        if len(t_idxs) > 1:
            fixed_effect_var = "trn"
        else:
            if self.exp_only:
                fixed_effect_var = "grp_lbl"
            else:
                fixed_effect_var = "fly_tp"
        if self.gls is not None:
            self.turn_data["grp_lbl"] = pd.Categorical(self.turn_data["grp_lbl"])
        if len(t_idxs) > 1:
            self.labels = ["T%i" % (idx + 1) for idx in t_idxs]
        else:
            if self.exp_only:
                self.labels = self.gls
            else:
                self.labels = ["exp", "ctrl"][: self.nf]
        if len(self.labels) == 2 and (
            "t" in opts.rc_turn_tests or "mwu" in opts.rc_turn_tests
        ):
            if len(self.t_idxs) > 1:
                distinct_trn_counts = self.turn_data.groupby("fly_id")["trn"].nunique()
                self.turn_data = self.turn_data[
                    self.turn_data["fly_id"].map(distinct_trn_counts) >= 2
                ]
            average_distance_by_fly = self.turn_data.groupby(
                ["fly_id", "trn"], as_index=False
            ).agg(
                average_distance=("distance", "mean"),
                fly_tp=("fly_tp", "first"),
                grp_lbl=("grp_lbl", "first"),
            )
            if len(t_idxs) > 1:
                grp1_key = t_idxs[0]
                grp2_key = t_idxs[1]
            else:
                if self.exp_only:
                    grp1_key = self.gls[0]
                    grp2_key = self.gls[1]
                else:
                    grp1_key = 0
                    grp2_key = 1
            dist_grps = []
            samp_sizes = []
            for key in (grp1_key, grp2_key):
                dist_grps.append(
                    average_distance_by_fly[
                        average_distance_by_fly[fixed_effect_var] == key
                    ]
                )
                samp_sizes.append(len(dist_grps[-1].index))
            samp_sizes = np.array(samp_sizes)
            if not np.all(samp_sizes > 1):
                self.num_plot_failures += 1
                return
            if "t" in opts.rc_turn_tests:
                if len(t_idxs) > 1:
                    pivoted_data = average_distance_by_fly.pivot(
                        index="fly_id", columns="trn", values="average_distance"
                    )
                    pivoted_data = pivoted_data.dropna()
                    _, avg_dist_pvalue = st.ttest_rel(
                        pivoted_data[t_idxs[0]], pivoted_data[t_idxs[1]]
                    )
                else:
                    _, avg_dist_pvalue = st.ttest_ind(
                        dist_grps[0]["average_distance"],
                        dist_grps[1]["average_distance"],
                    )
            if "mwu" in opts.rc_turn_tests:
                mw_result = st.mannwhitneyu(
                    dist_grps[0]["average_distance"],
                    dist_grps[1]["average_distance"],
                )

        normalized_hist_data = [[] for _ in range(len(self.labels))]
        bin_centers = (self.bins[1:] + self.bins[:-1]) / 2
        hists_by_fly = (
            self.turn_data.groupby(["fly_id", "trn"])
            .apply(self.calculate_histograms)
            .tolist()
        )
        if len(t_idxs) > 1:
            for group_idx, hist in hists_by_fly:
                if group_idx in self.t_idxs:
                    pos = self.t_idxs.index(group_idx)
                    normalized_hist_data[pos].append(hist)
        else:
            group_count = -1
            added_groups = []
            for group_idx, hist in hists_by_fly:
                if group_idx not in added_groups:
                    added_groups.append(group_idx)
                    group_count += 1
                normalized_hist_data[added_groups.index(group_idx)].append(hist)
        normalized_hist_data = [np.array(hd) for hd in normalized_hist_data]
        mean_distributions = [np.mean(hd, axis=0) for hd in normalized_hist_data]
        cis = []
        for i, hd in enumerate(normalized_hist_data):
            st_sem = st.sem(hd)
            zero_scale_indices = st_sem == 0
            conf_int_lo_final = np.zeros(st_sem.shape)
            conf_int_hi_final = np.zeros(st_sem.shape)
            ci_l, ci_h = st.t.interval(
                0.95,
                len(hd) - 1,
                loc=mean_distributions[i][~zero_scale_indices],
                scale=st.sem(hd)[~zero_scale_indices],
            )
            conf_int_lo_final[~zero_scale_indices] = ci_l
            conf_int_hi_final[~zero_scale_indices] = ci_h
            cis.append((conf_int_lo_final, conf_int_hi_final))
        p_values = []
        if len(self.labels) > 1 and np.all(samp_sizes > 0):
            if len(self.t_idxs) > 1:
                test_func = ttest_rel
            else:
                test_func = ttest_ind
            for i in range(len(bin_centers)):
                p_val = test_func(
                    normalized_hist_data[0][:, i], normalized_hist_data[1][:, i]
                )[1]
                p_values.append(p_val)
            p_values = np.array(p_values)
            numeric_ps = ~np.isnan(p_values)
            if np.count_nonzero(numeric_ps):
                p_values[numeric_ps] = multipletests(
                    p_values[numeric_ps], method="bonferroni"
                )[1]
            overlap = np.minimum(mean_distributions[0], mean_distributions[1])
        fig = plt.figure(figsize=(9, 6))
        colors = (("tomato", "darkred"), ("forestgreen", "darkgreen"))[
            : len(self.labels)
        ]
        for i, colorset in enumerate(colors):
            plt.bar(
                self.bins[:-1],
                mean_distributions[i],
                width=np.diff(self.bins),
                align="edge",
                color=colorset[0],
                alpha=0.5,
                label=f"{self.labels[i]} (n={samp_sizes[i]})",
                edgecolor=colorset[1],
                linewidth=0.5,
            )
            plt.errorbar(
                bin_centers,
                mean_distributions[i],
                yerr=(
                    np.maximum(mean_distributions[i] - cis[i][0], 0),
                    np.maximum(cis[i][1] - mean_distributions[i], 0),
                ),
                fmt="none",
                ecolor=colorset[0],
                alpha=0.3,
                capsize=2,
            )
        if len(self.labels) > 1:
            plt.bar(
                self.bins[:-1],
                overlap,
                width=np.diff(self.bins),
                align="edge",
                color=(0.525, 0.647, 0.718),
                alpha=1.0,
                label="overlap",
                edgecolor="mediumblue",
                linewidth=0.5,
            )
        legend = plt.legend(prop={"style": "italic"}, loc="upper right")
        plt.xlabel("Distance from chamber center (mm)")
        plt.ylabel("Frequency")
        plt.xlim((0, 8))
        current_ylim = plt.ylim()
        plt.ylim((current_ylim[0], current_ylim[1] * 2))
        star_spacing = 0.05 * (plt.ylim()[1] - plt.ylim()[0])
        star_tops = []
        for i, p_val in enumerate(p_values):
            star_y = (
                max(mean_distributions[0][i], mean_distributions[1][i]) + star_spacing
            )
            plt.text(
                bin_centers[i],
                star_y,
                util.p2stars(p_val),
                ha="center",
                size=customizer.in_plot_font_size,
            )
            star_tops.append(star_y)
        title = "Mean normalized distribution"
        descriptors = ["%s of turn" % self.tp]

        if len(t_idxs) == 1:
            descriptors.append("T%s" % str(t_idxs[0] + 1))
        else:
            descriptors.append("training %i vs %i" % (t_idxs[0] + 1, t_idxs[1] + 1))
        if fixed_effect_var != "grp_lbl" and self.gls is not None:
            descriptors.append("Group: %s" % self.gls[gi])
        if self.exp_only:
            descriptors.append("experimental flies")
        elif not self.exp_only and len(t_idxs) > 1:
            descriptors.append("control flies")
        if len(descriptors) > 0:
            title += ",\n" + (", ".join(descriptors))
        # keep variable for title, but don't display it for now.
        fig.tight_layout()
        renderer = fig.canvas.get_renderer()
        bbox = legend.get_window_extent(renderer=renderer).transformed(
            plt.gca().transAxes.inverted()
        )
        if not self.exp_only or len(self.labels) == 2:
            ttest_txt = ""
            if "t" in opts.rc_turn_tests:
                ttest_txt += "\n%st-test, mean distance from chamber center: %s" % (
                    ("Welch's " if len(self.t_idxs) == 1 else "paired "),
                    util.p2stars(avg_dist_pvalue),
                )
            if "mwu" in opts.rc_turn_tests:
                ttest_txt += "\nMann-Whitney U test: %s" % (
                    util.p2stars(mw_result.pvalue)
                )

        # Determine the highest plotted data point (upper CI or mean)
        all_upper_bounds = []
        for i in range(len(mean_distributions)):
            upper_vals = np.maximum(mean_distributions[i], cis[i][1])
            all_upper_bounds.append(upper_vals)

        ax = plt.gca()
        ylim = ax.get_ylim()
        max_ci_y = np.max(all_upper_bounds)
        max_star_y = np.max(star_tops) if star_tops else 0
        max_y = max(max_ci_y, max_star_y)
        padding = 0.05 * (ylim[1] - ylim[0])
        y_text = max_y + padding

        plt.gca().text(
            0.5 * (ax.get_xlim()[1] - ax.get_xlim()[0]) + ax.get_xlim()[0],
            y_text,
            ttest_txt,
            verticalalignment="bottom",
            horizontalalignment="center",
            transform=plt.gca().transData,
            fontsize=customizer.in_plot_font_size,
        )
        suffix = ""
        if self.exp_only:
            suffix += "_exp"
        if not self.exp_only and len(t_idxs) > 1:
            suffix += "_ctrl"
        if not self.exp_only or len(t_idxs) > 1:
            suffix += ("_%s" % self.gls[gi]) if self.gls is not None else ""
        if len(t_idxs) > 1:
            suffix += "_T%ivsT%i" % (t_idxs[0] + 1, t_idxs[1] + 1)
        save_path = "turn_%s_dist_from_rwd_ctr" % self.tp
        if len(t_idxs) == 1:
            save_path += "_T%i" % (t_idxs[0] + 1)
        writeImage(
            os.path.join(
                "imgs",
                util.get_valid_filename("%s%s.png" % (save_path, suffix)),
            ),
            format=opts.imageFormat,
        )
        plt.close("all")

    def plot_turn_dist_trn1_vs_trn2(self, gis):
        """
        Plots comparison of turn distance histograms between training 1 and training 2.
        Mirrors `plot_turn_dist_trn1_vs_trn3` but for the first two trainings.
        """
        self.turn_data = {}
        range_len = len(self.gls) if ~np.all(gis == 0) else 1
        for exp_only in (True, False):
            self.exp_only = exp_only
            for i in range(range_len):
                self.collect_raw_turns((1, 0), i, reset=True, f=int(not exp_only))
                self.draw_dist_hist(t_idxs=(1, 0), gi=i)

    def plot_turn_dist_trn1_vs_trn3(self, gis):
        """
        Plots the comparison of turn distance histograms between the first and third turns
        across experimental groups.

        This method orchestrates the collection and plotting of turn distance data
        specifically for the first and third turns. It supports analyzing the data separately
        for experimental and control flies within each specified group.

        Parameters:
        - gis (numpy.ndarray): An array of group indices for the flies. This array helps
                               determine the number of groups to iterate over during the
                               plotting process.

        Notes:
        - The method resets the turn data storage before each new collection to ensure data
          integrity.
        - It leverages the `collect_raw_turns` method for data aggregation and the
          `draw_dist_hist` method for histogram plotting, performing these operations for both
          experimental only and combined (experimental and control) scenarios.
        """
        self.turn_data = {}
        range_len = len(self.gls) if ~np.all(gis == 0) else 1
        for exp_only in (True, False):
            self.exp_only = exp_only
            for i in range(range_len):
                self.collect_raw_turns((2, 0), i, reset=True, f=int(not exp_only))
                self.draw_dist_hist(t_idxs=(2, 0), gi=i)

    def _initialize_cts_by_trn(self):
        """
        Initializes the container for counts by training session data with empty lists for
        various metrics.

        This method sets up a dictionary to track metrics related to fly behavior and outcomes
        across different training sessions. It includes the fly ID, type, specific training
        session, group label, number of exits, and number of turns made. This structure
        supports the organization and analysis of data based on the training conditions
        experienced by the flies.

        The initialization facilitates subsequent operations that populate these lists with
        actual data, enabling detailed analysis and comparison of fly behavior across
        different training sessions.
        """
        self.cts_by_trn = {
            "fly_id": [],
            "fly_tp": [],
            "Training": [],
            "grp_lbl": [],
            "n_exits": [],
            "n_turns": [],
        }

    @staticmethod
    def annotate_sample_size(ax, dataset, hue_label, keys):
        """
        Annotates a plot with the sample sizes for the groups being compared.

        This static method adds a text annotation to a plot indicating the number of
        observations (sample size) for each group involved in the comparison. It's designed to
        enhance plot interpretability by providing context on the dataset size.

        Parameters:
        - ax (matplotlib.axes.Axes): The matplotlib Axes object to annotate.
        - dataset (pandas.DataFrame): The dataset from which sample sizes are calculated.
        - hue_label (str): The column name in `dataset` used to distinguish between groups.
        - keys (list[str]): The labels of the groups to display sample sizes for. Supports
          annotating one or two groups.

        Notes:
        - The method assumes `dataset` contains at least one group identified by `hue_label`
          and `keys`.
        - It places the annotation in the upper left corner of the plot by default, with a
          small margin from the edges.
        """
        group1_size = len(dataset[dataset[hue_label] == keys[0]])
        sample_size_txt = f"{keys[0]} (n={group1_size})"
        if len(keys) > 1:
            group2_size = len(dataset[dataset[hue_label] == keys[1]])
            sample_size_txt += f" vs {keys[1]} (n={group2_size})"
        else:
            group2_size = 0

        margin = 0.015
        ax.text(
            margin,
            1 - margin,
            sample_size_txt,
            fontsize=customizer.in_plot_font_size,
            verticalalignment="top",
            horizontalalignment="left",
            transform=ax.transAxes,
        )

    @staticmethod
    def style_swarmplot_edges(swarm, custom_palette, edge_palette):
        """
        Styles the edges of each point in a seaborn swarm plot according to a custom palette.

        This method iterates over the collections in a swarm plot and sets the edge colors of
        each point based on a matching color from the custom palette. If a matching color is
        found in the custom palette, the corresponding edge color from `edge_palette` is
        applied; otherwise, the edge color is set to 'none'.

        Parameters:
        - swarm (sns.categorical._SwarmPlotter): The swarm plotter instance containing the
          plotted data points.
        - custom_palette (dict): A dictionary mapping group keys to colors, used to determine
          the face color of each point in the plot.
        - edge_palette (dict): A dictionary mapping the same group keys to edge colors, used
          to style the edges of the points.

        Notes:
        - This method is particularly useful for distinguishing between groups in a swarm plot
          by using different edge colors, enhancing the plot's readability and aesthetic
          appeal.
        """
        for path_collection in swarm.collections:
            colors = path_collection.get_facecolors()
            edge_colors = []

            for color in colors:
                matching_key = next(
                    (
                        k
                        for k, v in custom_palette.items()
                        if np.allclose(color[:3], mcolors.to_rgb(v))
                    ),
                    None,
                )
                if matching_key:
                    edge_color = edge_palette[matching_key]
                    edge_colors.append(edge_color)
                else:
                    edge_colors.append("none")

            path_collection.set_edgecolors(edge_colors)

    @staticmethod
    def adjust_barplot_colors(ax, custom_palette, edge_palette):
        """
        Adjusts the edge colors of bars in a matplotlib bar plot to match a custom palette.

        After plotting, this method matches each bar's face color to the closest color in the
        custom palette and sets the bar's edge color accordingly from the `edge_palette`. It
        also adjusts the colors of associated lines (e.g., error bars) to match the edge
        colors.

        Parameters:
        - ax (matplotlib.axes.Axes): The Axes object containing the bar plot.
        - custom_palette (dict): A dictionary mapping categories to face colors for the bars.
        - edge_palette (dict): A dictionary mapping the same categories to edge colors for
                               styling the bars' edges.

        Notes:
        - The method ensures that both the bars and their corresponding error bars (or other
          line markers) are styled consistently according to the specified palettes.
        """
        bars_colors = [mcolors.to_rgba(v) for v in custom_palette.values()]
        line_index = 0
        line_range = 1 if len(ax.patches) == len(ax.lines) else 3
        for patch in ax.patches:
            face_color = patch.get_facecolor()

            closest_color = min(
                bars_colors,
                key=lambda col: np.linalg.norm(np.array(face_color) - np.array(col)),
            )
            matching_key = next(
                k
                for k, v in custom_palette.items()
                if np.allclose(closest_color, mcolors.to_rgba(v))
            )

            if matching_key:
                edge_color = edge_palette[matching_key]
                patch.set_edgecolor(edge_color)

            for _ in range(line_range):
                line = ax.lines[line_index]
                line.set_color(edge_color)
                line.set_mfc(edge_color)
                line.set_mec(edge_color)
                line_index += 1

    @staticmethod
    def annotate_ttest_results(ax, dataset, hue_label, keys):
        """
        Annotates a plot with the results of independent t-tests comparing two groups across
        different trainings.

        For each unique training session in the dataset, this method performs an independent
        t-test between the two specified groups (identified by `keys`) and annotates the plot
        with the p-value significance level (converted to asterisks) above the compared
        groups.

        Parameters:
        - ax (matplotlib.axes.Axes): The Axes object to annotate with t-test results.
        - dataset (pandas.DataFrame): The data containing the groups, training sessions, and
                                      measurements to be compared.
        - hue_label (str): The column name in `dataset` used to distinguish between the groups
                           for comparison.
        - keys (list[str]): The labels of the two groups to compare in the t-test.

        Notes:
        - This method is designed to visually summarize the statistical significance of
          differences between two groups across various training sessions directly on the
          plot.
        - It dynamically calculates the appropriate y-axis position for each annotation to
          avoid overlapping with the plotted data while ensuring visibility.
        """
        trainings = dataset["Training"].unique()
        for training in trainings:
            data_subsets = [
                dataset[
                    (dataset["Training"] == training) & (dataset[hue_label] == key)
                ]["proportion"].values
                for key in keys
            ]
            if len(data_subsets) != 2:
                continue

            p_value = ttest_ind(data_subsets[0], data_subsets[1])[1]

            y_max = max(
                dataset[dataset["Training"] == training]["proportion"].max(),
                ax.get_ylim()[1],
            )
            y_bracket = y_max + 0.02
            x_values = [
                i for i, x in enumerate(dataset["Training"].unique()) if x == training
            ]

            bracket_height = 0.015
            bracket_width = 0.45
            x_start = x_values[0] - bracket_width / 2
            x_end = x_values[-1] + bracket_width / 2

            ax.plot([x_start, x_end], [y_bracket, y_bracket], color="black")

            ax.plot(
                [x_start, x_start],
                [y_bracket - bracket_height, y_bracket],
                color="black",
            )

            ax.plot(
                [x_end, x_end], [y_bracket - bracket_height, y_bracket], color="black"
            )

            significance = util.p2stars(p_value)
            ax.text(
                sum(x_values) / len(x_values),
                y_bracket + 0.01,
                significance,
                ha="center",
                va="bottom",
                fontweight="bold",
            )

    @staticmethod
    def adjust_legend(ax):
        """
        Adjusts the legend of a plot to include only the first half of the handles and labels.

        This method can be used when a plot automatically generates a redundant or overly
        detailed legend. It simplifies the legend by keeping only the first half of the
        entries, which can be particularly useful in plots where the same categories are
        represented multiple times.

        Parameters:
        - ax (matplotlib.axes.Axes): The Axes object whose legend is to be adjusted.

        Notes:
        - This method is especially useful in seaborn plots where the legend includes entries
          for both the main plot and any additional elements like confidence intervals or
          subsets, leading to duplication.
        """
        handles, labels = ax.get_legend_handles_labels()
        l = len(handles) // 2
        ax.legend(handles[:l], labels[:l], loc="upper right")

    @staticmethod
    def save_figure(fig, filename, directory="imgs"):
        """
        Saves a figure to a specified directory with a given filename.

        If the target directory does not exist, it is created. The figure is then saved using
        the full path constructed from the directory and filename.

        Parameters:
        - fig (matplotlib.figure.Figure): The Figure object to save.
        - filename (str): The name of the file to save the figure as. Should include the file extension, e.g., '.png'.
        - directory (str, optional): The directory path where the figure should be saved. Defaults to 'imgs'.

        Notes:
        - This method streamlines the process of saving figures by handling directory creation
          and using a consistent saving routine.
        """
        if not os.path.exists(directory):
            os.makedirs(directory)
        writeImage(os.path.join(directory, filename), format=opts.imageFormat)

    def plot_turn_dist_for_trn(self, t_idx, tp, gis=None, exp_only=False):
        """
        Plots the distribution of turn distances for specified training indices and group
        indices.

        This method can plot the distribution for either the start ('start') or end ('end') of
        turns, and it can focus on experimental flies only or include control flies for
        comparison. The method supports analyzing multiple groups and provides options for
        detailed comparison across training sessions.

        Parameters:
        - t_idx (int or tuple): Training index or indices to plot.
        - tp (str): Specifies whether to analyze the 'start' or 'end' of turns.
        - gis (numpy.array, optional): Array of group indices to include in the analysis. If
                                       not provided or if all values are 0, the analysis
                                       defaults to a single group.
        - exp_only (bool): If True, plots only experimental flies, comparing across multiple
                           groups. If False, compares experimental and control flies within
                           each group.

        Notes:
        - This method dynamically adjusts its behavior based on the provided arguments to
          offer flexible analysis of turn distributions across different conditions and
          groups.
        - It initializes necessary data structures and performs calculations to plot
          histograms and scatter plots summarizing the proportion of large turns to exits.
        """
        if not hasattr(self, "cts_by_trn"):
            self._initialize_cts_by_trn()
        self.turn_data = {}
        self.exp_only = exp_only
        self.tp = tp
        if not hasattr(self, "scatter_drawn"):
            self.scatter_drawn = set()
        range_len = len(self.gls) if ~np.all(gis == 0) else 1
        if exp_only:
            if self.gls is None:
                return
            for i in range(range_len):
                self.collect_raw_turns((t_idx,), i, reset=i == 0)
            self.draw_dist_hist(t_idxs=(t_idx,))
            if t_idx + 1 == len(self.vas[0].trns):
                if exp_only not in self.scatter_drawn:
                    self.draw_turn_ratio_scatter()
                    self.scatter_drawn.add(exp_only)
        else:
            for i in range(range_len):
                for j in range(len(self.vas[0].trx)):
                    self.collect_raw_turns((t_idx,), gi=i, f=j, reset=j == 0)
                self.draw_dist_hist(t_idxs=(t_idx,), gi=i)
            if t_idx + 1 == len(self.vas[0].trns):
                self.cts_by_trn_df = pd.DataFrame(self.cts_by_trn)
                self.cts_by_trn_df["proportion"] = (
                    self.cts_by_trn_df["n_turns"] / self.cts_by_trn_df["n_exits"]
                )
                self._initialize_cts_by_trn()
                if exp_only not in self.scatter_drawn:
                    for i in range(range_len):
                        self.draw_turn_ratio_scatter(gi=i)
                    self.scatter_drawn.add(exp_only)

    def draw_turn_ratio_scatter(self, gi=None):
        """
        Draws a scatter plot illustrating the ratio of large turns to exits for flies.

        This method plots data for a specified group index (if provided) and adjusts the plot
        based on whether only experimental flies are included. It annotates the plot with
        statistical test results and adjusts aesthetics for clarity and readability.

        Parameters:
        - gi (int, optional): Group index to filter the dataset for a specific group's data
                              before plotting. If None, the plot includes all available
                              groups.

        Notes:
        - The method applies custom color palettes for bars and points, adjusts edge colors
          for clarity, and annotates the plot with statistical significance markers.
        - It dynamically adjusts the plot's title and y-axis limits based on the data being
          visualized and the groups included in the analysis.
        - This method is designed to visually convey the proportion of large turns relative to
          exits, facilitating comparisons across conditions or groups.
        """
        fig, ax = plt.subplots()
        dataset = self.cts_by_trn_df
        if gi is not None and self.gls is not None:
            dataset = dataset[dataset["grp_lbl"] == self.gls[gi]]

        hue_label = "grp_lbl" if self.exp_only else "fly_tp"
        fig.set_size_inches(9, 7)
        if self.exp_only:
            keys = self.gls
        else:
            keys = dataset[hue_label].unique()

        LgTurnPlotter.annotate_sample_size(ax, dataset, hue_label, keys)

        custom_palette = dict(zip(keys, self.PATCH_PALETTE))
        edge_palette = dict(zip(keys, self.EDGE_PALETTE))

        sns.barplot(
            x="Training",
            hue=hue_label,
            y="proportion",
            data=dataset,
            palette=custom_palette,
            ax=ax,
            alpha=0.5,
            capsize=0.06,
        )

        swarm = sns.swarmplot(
            x="Training",
            hue=hue_label,
            y="proportion",
            data=dataset,
            dodge=True,
            size=5,
            zorder=3,
            palette=custom_palette,
            linewidth=2,
            ax=ax,
        )

        LgTurnPlotter.style_swarmplot_edges(swarm, custom_palette, edge_palette)
        LgTurnPlotter.adjust_barplot_colors(ax, custom_palette, edge_palette)
        LgTurnPlotter.annotate_ttest_results(ax, dataset, hue_label, keys)

        plt.ylabel("Proportion of Large Turns to Exits")
        if gi is not None and self.gls is not None:
            title_suffix = f", {self.gls[gi]}"
        else:
            title_suffix = ""
        plt.title("Turn Ratios" + title_suffix)
        current_ylim = plt.ylim()
        plt.ylim((current_ylim[0], current_ylim[1] * 1.2))

        LgTurnPlotter.adjust_legend(ax)

        plt.tight_layout()

        if self.exp_only:
            suffix = "_exp"
        else:
            suffix = (
                "_%s" % self.gls[gi] if gi is not None and self.gls is not None else ""
            )
        save_path = "turn_to_exit_ratio"
        LgTurnPlotter.save_figure(
            fig, util.get_valid_filename("%s%s.png" % (save_path, suffix))
        )


def plotTlenDist(vas, gis, gls, tp):
    fcs = [(0.0, 0.0, 1.0, 0.5), (0, 0.5, 0.5, 0.5)]
    n_bins = opts.tlen_nbins
    upper_bound = tlenUpperBoundForTp(tp)
    bin_width = upper_bound / opts.tlen_nbins
    upper_bound += bin_width
    n_bins += 1
    hist_bins = np.linspace(0, upper_bound, num=n_bins + 1)
    cts = [
        np.zeros((n_bins, len([va for va in vas if va.gidx == gi]))) for gi in set(gis)
    ]
    plt.figure(1, figsize=(9, 6))
    highest_cts = np.zeros((n_bins))
    combined_t_lengths = []
    for gi in set(gis):
        combined_t_lengths.append([])
        va_count = 0
        for i, va in enumerate(vas):
            if va.gidx == gi:
                data = tlenVaVarForTp(va, tp)
                if len(data) < opts.tlen_mincts:
                    continue
                plt.figure(2)
                cts_to_add, _, _ = plt.hist(
                    np.clip(data, hist_bins[0], hist_bins[-1]),
                    bins=hist_bins,
                    density=True,
                )
                plt.close(2)
                cts[gi][:, va_count] = cts_to_add
                va_count += 1

                combined_t_lengths[-1].extend(va.t_lengths_for_plot)
        plt.figure(1)
        normalized_means = np.nanmean(cts[gi], axis=1)
        normalized_means = normalized_means / np.sum(normalized_means)
        plt.figure(1)
        if gls is not None:
            label = gls[gi]
        else:
            label = None
        cts_for_grp, _, _ = plt.hist(
            hist_bins[:-1],
            weights=normalized_means,
            bins=hist_bins,
            density=False,
            label=label,
            linewidth=1,
            edgecolor="black",
            fc=fcs[gi],
        )
        highest_cts = np.where(cts_for_grp > highest_cts, cts_for_grp, highest_cts)

    max_cts = max(highest_cts)
    if len(set(gis)) > 1:
        p_vals_by_bin = np.zeros((n_bins))
        for i in range(n_bins):
            p_vals_by_bin[i] = ttest_ind(cts[0][i, :], cts[1][i, :])[1]
            star_txt = util.p2stars(p_vals_by_bin[i])
            if star_txt != "ns" and star_txt is not None:
                util.pltText(
                    0.5 * (hist_bins[i] + hist_bins[i + 1]),
                    min(highest_cts[i] + 0.05 * max_cts, max_cts),
                    star_txt,
                    fontsize="x-small",
                    ha="center",
                )

    plt.title("Trajectory length distribution, T3%s" % (tlenPlotTitleForTp(tp)))
    plt.xlabel("Trajectory length (px)")
    plt.ylabel("Proportion of trajectories")
    if gls is not None:
        plt.legend()
    writeImage(
        DIST_BTWN_REWARDS_HIST_FILE % tlenPngFileForTp(tp), format=opts.imageFormat
    )
    plt.close()


# "post analyze" the given VideoAnalysis objects
def _sli_bracket_dirnames(va_idx, saved_bottom, saved_top, opts):
    dirnames = []
    top_fraction = getattr(opts, "top_sli_fraction", None)
    bottom_fraction = getattr(opts, "bottom_sli_fraction", None)

    def _pct_str(frac):
        return str(int(round(float(frac) * 100)))

    if saved_top is not None and va_idx in saved_top and top_fraction is not None:
        dirnames.append(f"top_{_pct_str(top_fraction)}pct_learners")
    if (
        saved_bottom is not None
        and va_idx in saved_bottom
        and bottom_fraction is not None
    ):
        dirnames.append(f"bottom_{_pct_str(bottom_fraction)}pct_learners")
    return dirnames


def _generate_between_reward_plots(vas, *, saved_bottom=None, saved_top=None):
    if not getattr(opts, "btw_rwd_plots", False):
        return
    if getattr(opts, "btw_rwd_trn", None) is None:
        return

    trn_index = int(opts.btw_rwd_trn) - 1
    btw_rwd_mode = str(getattr(opts, "btw_rwd_mode", "bucket_random"))
    bucket_index = (
        int(opts.btw_rwd_bkt) - 1
        if getattr(opts, "btw_rwd_bkt", None) is not None
        else None
    )
    if btw_rwd_mode == "bucket_random" and bucket_index is None:
        print(
            "[btw_rwd_plots] --btw-rwd-bkt is required when "
            "--btw-rwd-mode=bucket_random"
        )
        return

    num_examples = int(getattr(opts, "btw_rwd_num", 1) or 1)
    schematic_metric = str(getattr(opts, "btw_rwd_schematic", "none") or "none").lower()
    saved_top = set(saved_top or [])
    saved_bottom = set(saved_bottom or [])

    training_window_modes = {
        "first_n_training": "first",
        "last_n_training": "last",
        "first_last_n_training": "first_last",
    }
    if btw_rwd_mode in training_window_modes and schematic_metric != "none":
        print(
            "[btw_rwd_plots] --btw-rwd-schematic currently supports "
            "--btw-rwd-mode=bucket_random only; ignoring schematic overlay."
        )
        schematic_metric = "none"

    for va_idx, va in enumerate(vas):
        dirnames = _sli_bracket_dirnames(va_idx, saved_bottom, saved_top, opts)
        out_dirs = (
            [os.path.join("imgs", "between_rewards", dn) for dn in dirnames]
            if dirnames
            else [os.path.join("imgs", "between_rewards")]
        )

        for trj in va.trx:
            if va._bad(trj.f):
                continue

            plotter = EventChainPlotter(
                trj,
                va,
                y_bounds=None,
                image_format=opts.imageFormat,
            )

            try:
                role_idx = va.flies.index(trj.f)
            except Exception:
                role_idx = int(trj.f)

            if btw_rwd_mode in training_window_modes and role_idx != 0:
                continue

            for out_dir in out_dirs:
                if btw_rwd_mode in training_window_modes:
                    plotter.plot_first_n_between_reward_training_segments(
                        trn_index=trn_index,
                        first_n=num_examples,
                        segment_window=training_window_modes[btw_rwd_mode],
                        image_format=opts.imageFormat,
                        role_idx=role_idx,
                        zoom=bool(getattr(opts, "btw_rwd_zoom", False)),
                        zoom_radius_mm=getattr(opts, "btw_rwd_zoom_radius_mm", None),
                        zoom_radius_mult=float(
                            getattr(opts, "btw_rwd_zoom_radius_mult", 3.0) or 3.0
                        ),
                        out_dir=out_dir,
                    )
                else:
                    plotter.plot_between_reward_chain(
                        trn_index=trn_index,
                        bucket_index=bucket_index,
                        seed=opts.btw_rwd_seed,
                        image_format=opts.imageFormat,
                        role_idx=role_idx,
                        num_examples=num_examples,
                        max_dist_mm=getattr(opts, "btw_rwd_max_dist_mm", None),
                        short_strict=bool(getattr(opts, "btw_rwd_short_strict", False)),
                        zoom=bool(getattr(opts, "btw_rwd_zoom", False)),
                        zoom_radius_mm=getattr(opts, "btw_rwd_zoom_radius_mm", None),
                        zoom_radius_mult=float(
                            getattr(opts, "btw_rwd_zoom_radius_mult", 3.0) or 3.0
                        ),
                        schematic_metric=(
                            None if schematic_metric == "none" else schematic_metric
                        ),
                        out_dir=out_dir,
                    )


def _generate_behavior_state_plots(vas):
    if not getattr(opts, "behavior_state_plots", False):
        return

    trn_index = (
        int(opts.behavior_state_plot_trn) - 1
        if getattr(opts, "behavior_state_plot_trn", None) is not None
        else None
    )
    start_frame = getattr(opts, "behavior_state_plot_start_frame", None)
    stop_frame = getattr(opts, "behavior_state_plot_stop_frame", None)
    out_dir = getattr(opts, "behavior_state_plot_out_dir", "imgs/behavior_states")
    random_samples = getattr(opts, "behavior_state_plot_random_samples", None)
    random_seed = getattr(opts, "behavior_state_plot_random_seed", None)
    random_window_value = getattr(opts, "behavior_state_plot_random_window", 100)
    random_window = int(100 if random_window_value is None else random_window_value)
    selected_role = str(
        getattr(opts, "behavior_state_plot_fly", "exp") or "exp"
    ).lower()
    selected_role_idx = 0 if selected_role == "exp" else 1
    pad = int(getattr(opts, "behavior_state_plot_pad", 0) or 0)

    if random_samples is not None:
        if start_frame is not None or stop_frame is not None:
            print(
                "[behavior_state_plots] --behavior-state-plot-random-samples "
                "cannot be combined with explicit start/stop frames."
            )
            return
        if random_seed is None:
            print(
                "[behavior_state_plots] --behavior-state-plot-random-seed is "
                "required with --behavior-state-plot-random-samples."
            )
            return
        if int(random_samples) < 1 or random_window < 1:
            print(
                "[behavior_state_plots] random sample count and window span "
                "must both be at least 1."
            )
            return
        rng = np.random.default_rng(int(random_seed))
    else:
        rng = None
        if random_seed is not None:
            print(
                "[behavior_state_plots] --behavior-state-plot-random-seed has "
                "no effect without --behavior-state-plot-random-samples."
            )

    for va in vas:
        found_selected_role = False
        for trj in va.trx:
            if va._bad(trj.f):
                continue

            try:
                role_idx = va.flies.index(trj.f)
            except Exception:
                role_idx = int(trj.f)
            if role_idx != selected_role_idx:
                continue
            found_selected_role = True

            plotter = EventChainPlotter(
                trj,
                va,
                y_bounds=None,
                image_format=opts.imageFormat,
            )
            windows = [(start_frame, stop_frame)]
            window_domains = {}
            if random_samples is not None:
                states = getattr(trj, "behavior_state", None)
                if states is None:
                    print(
                        f"[behavior_state_plots] No behavior states for fly "
                        f"{trj.f}; skipping random sampling."
                    )
                    continue
                states = np.asarray(states, dtype=np.int8)
                n_frames = min(len(plotter.x), len(plotter.y), len(states))
                training_domains = []
                if trn_index is not None:
                    if trn_index < 0 or trn_index >= len(va.trns):
                        print(
                            f"[behavior_state_plots] Invalid training index "
                            f"{trn_index + 1}; valid range is 1..{len(va.trns)}."
                        )
                        continue
                    trn = va.trns[trn_index]
                    training_domains.append(
                        (max(0, int(trn.start)), min(n_frames - 1, int(trn.stop)))
                    )
                else:
                    training_domains.extend(
                        (max(0, int(trn.start)), min(n_frames - 1, int(trn.stop)))
                        for trn in va.trns
                    )

                training_domains = [
                    domain
                    for domain in training_domains
                    if domain[1] >= domain[0]
                ]
                if not training_domains:
                    print(
                        f"[behavior_state_plots] No usable training frame "
                        f"intervals for fly {trj.f}; skipping random sampling."
                    )
                    continue

                try:
                    windows = sample_non_overlapping_frame_windows_from_domains(
                        frame_domains=training_domains,
                        window_span=random_window,
                        count=int(random_samples),
                        rng=rng,
                    )
                except ValueError as exc:
                    print(f"[behavior_state_plots] {exc}; skipping fly {trj.f}.")
                    continue
                window_domains = {
                    (window_start, window_stop): next(
                        domain
                        for domain in training_domains
                        if domain[0] <= window_start and window_stop <= domain[1]
                    )
                    for window_start, window_stop in windows
                }
                print(
                    f"[behavior_state_plots] sampled {len(windows)} base windows for "
                    f"fly {trj.f} ({selected_role}), seed={random_seed}: "
                    + ", ".join(f"{start}-{stop}" for start, stop in windows)
                )

            for window_start, window_stop in windows:
                plotter.plot_behavior_state_trajectory(
                    trn_index=trn_index,
                    start_frame=window_start,
                    stop_frame=window_stop,
                    pad=pad,
                    minimal=bool(
                        getattr(opts, "behavior_state_plot_minimal", False)
                    ),
                    out_dir=out_dir,
                    image_format=opts.imageFormat,
                    role_idx=role_idx,
                    frame_domain=window_domains.get((window_start, window_stop)),
                )

        if not found_selected_role:
            video_name = os.path.basename(getattr(va, "fn", "unknown video"))
            print(
                f"[behavior_state_plots] No usable {selected_role} fly found in "
                f"{video_name}; skipping."
            )


def _iter_group_vas(vas, gis, gls):
    ng = int(gis.max()) + 1 if len(gis) else 0
    for gi in range(ng):
        group_vas = [va for va in vas if int(va.gidx) == gi]
        if not group_vas:
            continue
        if gls and gi < len(gls) and gls[gi]:
            group_label = gls[gi]
        else:
            group_label = f"group_{gi + 1}"
        yield gi, group_label, group_vas


def _copy_opts_with_group_label(opts, group_label):
    group_opts = copy.copy(opts)
    group_opts.export_group_label = group_label
    return group_opts


def _between_reward_sli_default_out_file(metric, group_labels, *, condition="exp"):
    suffix_parts = []
    if condition and condition != "exp":
        suffix_parts.append(util.slugify(condition))
    if len(group_labels) == 1:
        suffix_parts.append(util.slugify(group_labels[0]))
    elif len(group_labels) == 2:
        suffix_parts.append(
            "__vs__".join(util.slugify(label) for label in group_labels)
        )
    suffix = ("__" + "__".join(suffix_parts)) if suffix_parts else ""

    if metric == "commag":
        try:
            bl, _blf = bucketLenForType("commag")
            bl_float = float(bl)
            bucket_len = (
                str(int(round(bl_float))) if bl_float.is_integer() else f"{bl_float:g}"
            )
        except Exception:
            bucket_len = "unknown"
        return COM_DIST_TO_REWARD_FILE % suffix % bucket_len
    if metric == "between_reward_maxdist":
        return BTW_RWD_MAXDIST_SLI_IMG_FILE % suffix
    if metric == "between_reward_return_leg_dist":
        return BTW_RWD_RETURN_LEG_DIST_SLI_IMG_FILE % suffix
    raise ValueError(f"Unsupported metric for default COM-SLI output: {metric}")


def _build_between_reward_sli_plot_bundles_for_metric(vas, gis, gls, metric):
    bundles = []
    for _gi, group_label, group_vas in _iter_group_vas(vas, gis, gls):
        group_opts = _copy_opts_with_group_label(opts, group_label)
        if metric == "between_reward_maxdist":
            bundle = build_between_reward_maxdist_sli_bundle(
                group_vas, group_opts, [group_label]
            )
        elif metric == "commag":
            bundle = build_commag_sli_bundle(group_vas, group_opts, [group_label])
        elif metric == "between_reward_return_leg_dist":
            bundle = build_btw_rwd_return_leg_dist_sli_bundle(
                group_vas, group_opts, [group_label]
            )
        else:
            raise ValueError(f"Unsupported metric for COM-SLI bundle build: {metric}")
        bundles.append(bundle)
    return bundles


def _emit_default_between_reward_sli_plots(vas, gis, gls):
    if not _local_between_reward_sli_plots_enabled():
        return

    group_info = list(_iter_group_vas(vas, gis, gls))
    if not group_info:
        return
    if len(group_info) > 2:
        return

    group_labels = [group_label for _gi, group_label, _group_vas in group_info]
    condition = str(
        getattr(opts, "default_between_reward_sli_condition", "exp") or "exp"
    )
    for metric in (
        "commag",
        "between_reward_maxdist",
        "between_reward_return_leg_dist",
    ):
        try:
            metric_condition = "exp" if metric == "commag" else condition
            bundles = _build_between_reward_sli_plot_bundles_for_metric(
                vas, gis, gls, metric
            )
            out_fn = _between_reward_sli_default_out_file(
                metric, group_labels, condition=metric_condition
            )
            plot_metric_sli_bundle_data(
                bundles,
                out_fn,
                num_trainings=opts.num_trainings,
                opts=opts,
                metric=metric,
                metric_condition=metric_condition,
                y_tick_spacing=getattr(
                    opts, "sync_bucket_y_tick_spacing", None
                ),
            )
        except Exception as exc:
            print(
                f"[postAnalyze] WARNING: failed to generate default {metric} bundle plot: {exc}"
            )

def _turnback_home_vector_alignment_sli_fraction(opts, sli_group: str) -> float:
    if sli_group == "top":
        frac = getattr(opts, "top_sli_fraction", None)
    elif sli_group == "bottom":
        frac = getattr(opts, "bottom_sli_fraction", None)
    else:
        return 1.0

    # For this metric, top/bottom-only exports default to 25% unless the caller
    # explicitly provides --top-sli-fraction or --bottom-sli-fraction.
    if frac is None:
        return 0.25
    return float(frac)

def _select_turnback_home_vector_alignment_vas(vas):
    sli_group = getattr(opts, "turnback_home_vector_alignment_sli_group", "all")
    if sli_group == "all":
        return vas

    if not vas:
        return vas

    va0 = vas[0]
    if getattr(va0, "noyc", False) or getattr(va0, "choice", False):
        raise RuntimeError(
            "--turnback-home-vector-alignment-sli-group requires ordinary "
            "experimental/yoked SLI data; this run appears to be no-yoked-control "
            "or choice-mode."
        )
    
    sli_training_idx = int(getattr(opts, "best_worst_trn", 2)) - 1
    use_training_mean = bool(getattr(opts, "sli_use_training_mean", False))
    sli_min_valid_buckets = int(getattr(opts, "sli_min_valid_sync_buckets", 3))

    skip_k = _effective_skip_first_sync_buckets_opts_only(opts)
    keep_k = _effective_keep_first_sync_buckets_opts_only(opts)

    raw_sel_skip = getattr(opts, "sli_select_skip_first_sync_buckets", None)
    raw_sel_keep = getattr(opts, "sli_select_keep_first_sync_buckets", None)
    sel_skip_k = skip_k if raw_sel_skip is None else max(0, int(raw_sel_skip))
    sel_keep_k = keep_k if raw_sel_keep is None else max(0, int(raw_sel_keep))

    tp_sli, calc_sli = typeCalc("rpid")
    trns_sli = trnsForType(va0, tp_sli)
    if not trns_sli:
        raise RuntimeError(
            "Could not compute SLI subset for turnback home-vector alignment: "
            "no SLI trainings were available."
        )

    a_sli = np.array([vaVarForType(va_, tp_sli, calc_sli) for va_ in vas])
    a_sli = a_sli.reshape((len(vas), len(trns_sli), -1))

    n_videos = len(vas)
    n_trains = len(trns_sli)
    n_flies = len(va0.flies)
    nb_sli = a_sli.shape[2] // n_flies
    raw_4 = a_sli.reshape((n_videos, n_trains, n_flies, nb_sli))

    sel_bucket_idx = _resolve_sli_select_bucket_idx(
        opts,
        nb=nb_sli,
        skip_first_sync_buckets=sel_skip_k,
        keep_first_sync_buckets=sel_keep_k,
        average_over_buckets=use_training_mean
    )

    sli_ser = compute_sli_per_fly(
        raw_4,
        sli_training_idx,
        bucket_idx=sel_bucket_idx,
        average_over_buckets=use_training_mean,
        skip_first_sync_buckets=sel_skip_k,
        keep_first_sync_buckets=sel_keep_k,
        min_valid_buckets=sli_min_valid_buckets,
    )

    top_fraction = None
    bottom_fraction = None
    if sli_group == "top":
        top_fraction = _turnback_home_vector_alignment_sli_fraction(opts, sli_group)
    elif sli_group == "bottom":
        bottom_fraction = _turnback_home_vector_alignment_sli_fraction(opts, sli_group)
    else:
        raise ValueError(
            f"Unknown turnback_home_vector_alignment_sli_group: {sli_group!r}"
        )
    
    saved_bottom, saved_top = select_fractional_groups(
        sli_ser,
        top_fraction=top_fraction,
        bottom_fraction=bottom_fraction,
    )

    if sli_group == "top":
        selected = [] if saved_top is None else list(saved_top)
    else:
        selected = [] if saved_bottom is None else list(saved_bottom)

    if not selected:
        raise RuntimeError(
            "SLI subset selection for turnback home-vector alignment selected no flies "
            f"(sli_group={sli_group!r}, top_fraction={top_fraction}, "
            f"bottom_fraction={bottom_fraction})."
        )

    print(
        "[turnback-home-vector-alignment] restricting export to "
        f"{len(selected)} {sli_group}-SLI flies "
        f"(top_fraction={top_fraction}, bottom_fraction={bottom_fraction}, "
        f"T{int(sli_training_idx) + 1}, skip={sel_skip_k}, keep={sel_keep_k}, "
        f"use_training_mean={use_training_mean}, "
        f"min_valid_buckets={sli_min_valid_buckets})"
    )

    return [vas[i] for i in selected]

def _turn_home_vector_alignment_sli_fraction(opts, sli_group: str) -> float:
    if sli_group == "top":
        frac = getattr(opts, "top_sli_fraction", None)
    elif sli_group == "bottom":
        frac = getattr(opts, "bottom_sli_fraction", None)
    else:
        return 1.0

    if frac is None:
        return 0.25
    return float(frac)


def _parse_turn_home_vector_alignment_sli_groups(opts) -> list[str]:
    raw = getattr(opts, "turn_home_vector_alignment_sli_groups", None)
    if raw is None or not str(raw).strip():
        return [str(getattr(opts, "turn_home_vector_alignment_sli_group", "all"))]

    groups = []
    for part in str(raw).split(","):
        group = part.strip()
        if not group:
            continue
        if group not in {"all", "top", "bottom"}:
            raise ValueError(
                "--turn-home-vector-alignment-sli-groups entries must be one of "
                f"'all', 'top', or 'bottom'; got {group!r}"
            )
        if group not in groups:
            groups.append(group)

    if not groups:
        raise ValueError(
            "--turn-home-vector-alignment-sli-groups must contain at least one group."
        )
    return groups


def _turn_home_vector_alignment_sli_group_slug(opts, sli_group: str) -> str:
    if sli_group == "all":
        return ""
    fraction = _turn_home_vector_alignment_sli_fraction(opts, sli_group)
    frac_slug = f"{float(fraction) * 100.0:g}".replace(".", "p")
    prefix = "top" if sli_group == "top" else "bottom"
    trn = int(getattr(opts, "best_worst_trn", 2) or 2)
    skip = int(getattr(opts, "sli_select_skip_first_sync_buckets", 0) or 0)
    keep = int(getattr(opts, "sli_select_keep_first_sync_buckets", 0) or 0)
    if keep > 0:
        bucket_part = f"Sb{skip + 1}-{skip + keep}"
    else:
        bucket_part = f"Sb{skip + 1}+"
    return f"{prefix}{frac_slug}_sliT{trn}{bucket_part}"


def _suffix_npz_path(path: str, suffix: str) -> str:
    if not suffix:
        return path
    root, ext = os.path.splitext(path)
    ext = ext or ".npz"
    return f"{root}_{suffix}{ext}"


def _select_turn_home_vector_alignment_vas(vas, export_opts=None):
    if export_opts is None:
        export_opts = opts
    sli_group = getattr(export_opts, "turn_home_vector_alignment_sli_group", "all")
    if sli_group == "all":
        return vas

    if not vas:
        return vas

    va0 = vas[0]
    if getattr(va0, "noyc", False) or getattr(va0, "choice", False):
        raise RuntimeError(
            "--turn-home-vector-alignment-sli-group requires ordinary "
            "experimental/yoked SLI data; this run appears to be no-yoked-control "
            "or choice-mode."
        )

    sli_training_idx = int(getattr(export_opts, "best_worst_trn", 2)) - 1
    use_training_mean = bool(getattr(export_opts, "sli_use_training_mean", False))
    sli_min_valid_buckets = int(
        getattr(export_opts, "sli_min_valid_sync_buckets", 3)
    )

    skip_k = _effective_skip_first_sync_buckets_opts_only(export_opts)
    keep_k = _effective_keep_first_sync_buckets_opts_only(export_opts)

    raw_sel_skip = getattr(export_opts, "sli_select_skip_first_sync_buckets", None)
    raw_sel_keep = getattr(export_opts, "sli_select_keep_first_sync_buckets", None)
    sel_skip_k = skip_k if raw_sel_skip is None else max(0, int(raw_sel_skip))
    sel_keep_k = keep_k if raw_sel_keep is None else max(0, int(raw_sel_keep))

    tp_sli, calc_sli = typeCalc("rpid")
    trns_sli = trnsForType(va0, tp_sli)
    if not trns_sli:
        raise RuntimeError(
            "Could not compute SLI subset for turn home-vector alignment: "
            "no SLI trainings were available."
        )

    a_sli = np.array([vaVarForType(va_, tp_sli, calc_sli) for va_ in vas])
    a_sli = a_sli.reshape((len(vas), len(trns_sli), -1))

    n_videos = len(vas)
    n_trains = len(trns_sli)
    n_flies = len(va0.flies)
    nb_sli = a_sli.shape[2] // n_flies
    raw_4 = a_sli.reshape((n_videos, n_trains, n_flies, nb_sli))

    sel_bucket_idx = _resolve_sli_select_bucket_idx(
        export_opts,
        nb=nb_sli,
        skip_first_sync_buckets=sel_skip_k,
        keep_first_sync_buckets=sel_keep_k,
        average_over_buckets=use_training_mean,
    )

    sli_ser = compute_sli_per_fly(
        raw_4,
        sli_training_idx,
        bucket_idx=sel_bucket_idx,
        average_over_buckets=use_training_mean,
        skip_first_sync_buckets=sel_skip_k,
        keep_first_sync_buckets=sel_keep_k,
        min_valid_buckets=sli_min_valid_buckets,
    )

    top_fraction = None
    bottom_fraction = None
    if sli_group == "top":
        top_fraction = _turn_home_vector_alignment_sli_fraction(export_opts, sli_group)
    elif sli_group == "bottom":
        bottom_fraction = _turn_home_vector_alignment_sli_fraction(
            export_opts, sli_group
        )
    else:
        raise ValueError(f"Unknown turn_home_vector_alignment_sli_group: {sli_group!r}")

    saved_bottom, saved_top = select_fractional_groups(
        sli_ser,
        top_fraction=top_fraction,
        bottom_fraction=bottom_fraction,
    )

    if sli_group == "top":
        selected = [] if saved_top is None else list(saved_top)
    else:
        selected = [] if saved_bottom is None else list(saved_bottom)

    if not selected:
        raise RuntimeError(
            "SLI subset selection for turn home-vector alignment selected no flies "
            f"(sli_group={sli_group!r}, top_fraction={top_fraction}, "
            f"bottom_fraction={bottom_fraction})."
        )

    print(
        "[turn-home-vector-alignment] restricting export to "
        f"{len(selected)} {sli_group}-SLI flies "
        f"(top_fraction={top_fraction}, bottom_fraction={bottom_fraction}, "
        f"T{int(sli_training_idx) + 1}, skip={sel_skip_k}, keep={sel_keep_k}, "
        f"use_training_mean={use_training_mean}, "
        f"min_valid_buckets={sli_min_valid_buckets})"
    )

    return [vas[i] for i in selected]

def _export_post_analyze_bundles(vas, gls) -> int:
    num_exports = 0
    if getattr(opts, "export_learner_metric_table", None):
        export_learner_metric_table(
            vas, opts, gls, opts.export_learner_metric_table
        )
        num_exports += 1

    if getattr(opts, "export_commag_sli_bundle", None):
        export_commag_sli_bundle(vas, opts, gls, opts.export_commag_sli_bundle)
        num_exports += 1

    if getattr(opts, "export_cum_rewards_sli_bundle", None):
        export_cum_rewards_sli_bundle(
            vas, opts, gls, opts.export_cum_rewards_sli_bundle
        )
        num_exports += 1

    if getattr(opts, "export_between_reward_maxdist_sli_bundle", None):
        export_between_reward_maxdist_sli_bundle(
            vas, opts, gls, opts.export_between_reward_maxdist_sli_bundle
        )
        num_exports += 1

    if getattr(opts, "export_btw_rwd_return_leg_dist_sli_bundle", None):
        export_btw_rwd_return_leg_dist_sli_bundle(
            vas, opts, gls, opts.export_btw_rwd_return_leg_dist_sli_bundle
        )
        num_exports += 1

    if getattr(opts, "export_running_pi_sli_bundle", None):
        if getattr(opts, "cum_reward_sli_group", None) is not None:
            print(
                "[running_pi_sli] NOTE: --cum-reward-sli-group is ignored during export; "
                "use --sli-extremes with scripts/plot_running_pi_sli_bundles.py instead."
            )
        export_running_pi_sli_bundle(vas, opts, gls, opts.export_running_pi_sli_bundle)
        num_exports += 1

    if getattr(opts, "export_wallpct_sli_bundle", None):
        export_wallpct_sli_bundle(vas, opts, gls, opts.export_wallpct_sli_bundle)
        num_exports += 1

    if getattr(opts, "export_turnback_sli_bundle", None):
        export_turnback_sli_bundle(vas, opts, gls, opts.export_turnback_sli_bundle)
        num_exports += 1

    if getattr(opts, "export_turnback_outer_radius_sli_bundle", None):
        export_turnback_outer_radius_sli_bundle(
            vas, opts, gls, opts.export_turnback_outer_radius_sli_bundle
        )
        num_exports += 1

    if getattr(opts, "export_turn_prob_dist_sli_bundle", None):
        export_turn_prob_dist_sli_bundle(
            vas, opts, gls, opts.export_turn_prob_dist_sli_bundle
        )
        num_exports += 1

    if getattr(opts, "export_return_prob_outer_radius_sli_bundle", None):
        export_return_prob_outer_radius_sli_bundle(
            vas, opts, gls, opts.export_return_prob_outer_radius_sli_bundle
        )
        num_exports += 1

    if getattr(opts, "export_return_prob_excursion_bin_sli_bundle", None):
        export_return_prob_excursion_bin_sli_bundle(
            vas, opts, gls, opts.export_return_prob_excursion_bin_sli_bundle
        )
        num_exports += 1

    if getattr(opts, "export_return_leg_tortuosity_excursion_bin_sli_bundle", None):
        export_return_leg_tortuosity_excursion_bin_sli_bundle(
            vas,
            opts,
            gls,
            opts.export_return_leg_tortuosity_excursion_bin_sli_bundle,
        )
        num_exports += 1

    if getattr(opts, "export_return_leg_tortuosity_excursion_bin_examples", None):
        export_return_leg_tortuosity_excursion_bin_examples(
            vas,
            opts,
            gls,
            opts.export_return_leg_tortuosity_excursion_bin_examples,
        )
        num_exports += 1

    if getattr(opts, "export_post_wall_departure_tortuosity_sli_bundle", None):
        export_post_wall_departure_tortuosity_sli_bundle(
            vas,
            opts,
            gls,
            opts.export_post_wall_departure_tortuosity_sli_bundle,
        )
        num_exports += 1

    if getattr(opts, "export_post_wall_departure_tortuosity_examples", None):
        export_post_wall_departure_tortuosity_examples(
            vas,
            opts,
            gls,
            opts.export_post_wall_departure_tortuosity_examples,
        )
        num_exports += 1

    if getattr(opts, "export_turnback_excursion_bin_sli_bundle", None):
        export_turnback_excursion_bin_sli_bundle(
            vas, opts, gls, opts.export_turnback_excursion_bin_sli_bundle
        )
        num_exports += 1

    if getattr(opts, "export_turnback_home_vector_alignment_sli_bundle", None) or getattr(
        opts, "export_turnback_home_vector_alignment_examples", None
    ):
        vas_for_home_vector = _select_turnback_home_vector_alignment_vas(vas)

        if getattr(opts, "export_turnback_home_vector_alignment_sli_bundle", None):
            export_turnback_home_vector_alignment_sli_bundle(
                vas_for_home_vector,
                opts,
                gls,
                opts.export_turnback_home_vector_alignment_sli_bundle,
            )
            num_exports += 1

        if getattr(opts, "export_turnback_home_vector_alignment_examples", None):
            export_turnback_home_vector_alignment_examples(
                vas_for_home_vector,
                opts,
                gls,
                opts.export_turnback_home_vector_alignment_examples,
            )
            num_exports += 1

    if getattr(opts, "export_turn_home_vector_alignment_sli_bundle", None):
        sli_groups = _parse_turn_home_vector_alignment_sli_groups(opts)
        radius_ranges_raw = getattr(
            opts, "turn_home_vector_alignment_radius_ranges_mm", None
        )
        if radius_ranges_raw is not None and str(radius_ranges_raw).strip() and getattr(
            opts, "turn_home_vector_alignment_radius_range_mm", None
        ):
            raise ValueError(
                "Use either --turn-home-vector-alignment-radius-range-mm or "
                "--turn-home-vector-alignment-radius-ranges-mm, not both."
            )

        radius_ranges = []
        if radius_ranges_raw is not None and str(radius_ranges_raw).strip():
            radius_ranges = parse_turn_home_vector_alignment_radius_ranges_mm(
                radius_ranges_raw
            )

        base_out = opts.export_turn_home_vector_alignment_sli_bundle
        for sli_group in sli_groups:
            group_opts = copy.copy(opts)
            group_opts.turn_home_vector_alignment_sli_group = sli_group
            group_slug = _turn_home_vector_alignment_sli_group_slug(
                group_opts, sli_group
            )
            group_out = _suffix_npz_path(base_out, group_slug)
            vas_for_turn_home_vector = _select_turn_home_vector_alignment_vas(
                vas, group_opts
            )

            value_modes = [
                item.strip()
                for item in str(group_opts.turn_home_vector_alignment_value_modes).split(",")
                if item.strip()
            ]
            invalid_value_modes = set(value_modes) - {"exp", "exp_minus_yok"}
            if not value_modes or invalid_value_modes:
                raise ValueError(
                    "--turn-home-vector-alignment-value-modes must contain exp "
                    "and/or exp_minus_yok; got "
                    f"{group_opts.turn_home_vector_alignment_value_modes!r}"
                )

            for value_mode in value_modes:
                value_opts = copy.copy(group_opts)
                value_opts.turn_home_vector_alignment_value_mode = value_mode
                if radius_ranges:
                    for radius_range in radius_ranges:
                        export_opts = copy.copy(value_opts)
                        export_opts.turn_home_vector_alignment_radius_range_mm = (
                            f"{radius_range[0]:g}-{radius_range[1]:g}"
                        )
                        radius_slug = turn_home_vector_alignment_radius_range_slug(
                            radius_range
                        )
                        radius_out = _suffix_npz_path(group_out, radius_slug)
                        if value_mode == "exp_minus_yok":
                            radius_out = _suffix_npz_path(radius_out, "expMinusYok")
                        if (
                            group_opts.turn_home_vector_alignment_skip_existing
                            and os.path.exists(radius_out)
                        ):
                            print(f"[export] Reusing existing bundle: {radius_out}")
                        else:
                            export_turn_home_vector_alignment_sli_bundle(
                                vas_for_turn_home_vector,
                                export_opts,
                                gls,
                                radius_out,
                            )
                            num_exports += 1
                else:
                    value_out = (
                        group_out
                        if value_mode == "exp"
                        else _suffix_npz_path(group_out, "expMinusYok")
                    )
                    if (
                        group_opts.turn_home_vector_alignment_skip_existing
                        and os.path.exists(value_out)
                    ):
                        print(f"[export] Reusing existing bundle: {value_out}")
                    else:
                        export_turn_home_vector_alignment_sli_bundle(
                            vas_for_turn_home_vector,
                            value_opts,
                            gls,
                            value_out,
                        )
                        num_exports += 1

    if getattr(opts, "export_weaving_sli_bundle", None):
        export_weaving_sli_bundle(vas, opts, gls, opts.export_weaving_sli_bundle)
        num_exports += 1

    if getattr(opts, "export_lgturn_startdist_sli_bundle", None):
        export_lgturn_startdist_sli_bundle(
            vas, opts, gls, opts.export_lgturn_startdist_sli_bundle
        )
        num_exports += 1

    if getattr(opts, "export_reward_lgturn_pathlen_sli_bundle", None):
        export_reward_lgturn_pathlen_sli_bundle(
            vas, opts, gls, opts.export_reward_lgturn_pathlen_sli_bundle
        )
        num_exports += 1

    if getattr(opts, "export_reward_lv_sli_bundle", None):
        export_reward_lv_sli_bundle(vas, opts, gls, opts.export_reward_lv_sli_bundle)
        num_exports += 1

    if getattr(opts, "export_speed_sli_bundle", None):
        export_speed_sli_bundle(vas, opts, gls, opts.export_speed_sli_bundle)
        num_exports += 1

    if getattr(opts, "export_agarose_sli_bundle", None):
        export_agarose_sli_bundle(vas, opts, gls, opts.export_agarose_sli_bundle)
        num_exports += 1

    if getattr(opts, "btw_rwd_shortest_tail_export_npz", None):
        export_btw_rwd_shortest_tail_bundle(
            vas, opts, gls, opts.btw_rwd_shortest_tail_export_npz
        )
        num_exports += 1

    return num_exports


def postAnalyze(vas):
    if getattr(opts, "cross_experiment_open_loop_export", None):
        export_open_loop_preference_csv(
            vas, opts.cross_experiment_open_loop_export
        )

    if len(vas) <= 1:
        _generate_behavior_state_plots(vas)
        _generate_between_reward_plots(vas)
        return

    run_turn_prob = (
        opts.contact_geometry == "horizontal" and opts.turn_prob_by_dist
    ) or (opts.contact_geometry == "circular" and opts.outside_circle_radii)

    print("\n\n=== all video analysis (%d videos) ===" % len(vas))
    print("\ntotal rewards training: %d" % sum(va.totalTrainingNOn for va in vas))

    n, va = opts.numRewardsCompare, vas[0]
    gis = np.array([va.gidx for va in vas])
    gls = opts.groupLabels and opts.groupLabels.split("|")
    ng = gis.max() + 1
    if gls and len(gls) != ng:
        error("numbers of groups and group labels differ")

    num_bundle_exports = _export_post_analyze_bundles(vas, gls)
    if num_bundle_exports and getattr(opts, "export_bundle_exit_early", False):
        print(
            f"[postAnalyze] exiting early after {num_bundle_exports} bundle export"
            f"{'' if num_bundle_exports == 1 else 's'}."
        )
        return

    _emit_default_between_reward_sli_plots(vas, gis, gls)

    using_sli_set_op = bool(getattr(opts, "sli_set_op", None))
    if opts.wall:
        plotTlenDist(vas, gis, gls, "contactless")
        plotTlenDist(vas, gis, gls, "with_contact")
    if opts.cTurnAnlyz:
        lg_turn_plotter = LgTurnPlotter(vas=vas, gls=gls)
        lg_turn_plotter.plt_turn_dists("start")
        lg_turn_plotter.plt_turn_dists("end")
        lg_turn_plotter.report_plot_failures()
    if opts.outside_circle_radii:
        # Integrate the new OutsideCircleDurationPlotter here
        outside_circle_plotter = OutsideCircleDurationPlotter(
            vas=vas, opts=opts, gls=gls
        )
        outside_circle_plotter.plot_distributions(normalized=opts.outside_circle_norm)
    if va.circle:
        plotTlenDist(vas, gis, gls, "combined")

    if opts.turn_dir:
        turn_dir_plotter = TurnDirectionalityPlotter(vas, gls, customizer, opts)
        turn_dir_plotter.plot_turn_directionality()

    if run_turn_prob:
        turn_prob_plotter = TurnProbabilityByDistancePlotter(vas, gls, opts, customizer)
        turn_prob_plotter.average_turn_probabilities()
        turn_prob_plotter.plot_turn_probabilities()

    if not (va.circle or va.choice):
        return

    report_turnback_sensitivity(vas, opts)

    tcs = (
        ("bysb2",)
        if va.choice
        else (
            "atb",
            "atb-c",
            "adb",
            "adb-c",
            "nr",
            "nr-c",
            "ppi",
            "rpi",
            "rpip",
            "nrp-c",
            "nrpp-c",
            "rdp",
            "bysb2",
            "spd",
            "stp",
            "rpm",
            "dbr",
            "meddist",
            "meddist_exp_min_yok",
            "commag",
            "commag_exp_min_yok",
        )
    )
    if opts.circle:
        tcs += (
            "pcm",
            "turn",
            "pivot",
        )
    if opts.prefCircleSlideRad:
        tcs += ("psc_conc", "psc_shift")
    if opts.rpd:
        tcs += ("rpd-c",)
        # The exp-minus-yoked trace is meaningful whenever this cohort has a
        # paired yoked control, including analyses with only one video group.
        if (not va.noyc) and (len(va.flies) > 1):
            tcs += ("rpd_exp_min_yok-c",)
    if getattr(opts, "agarose_dual_circle", False):
        tcs += ("agarose_dual_circle",)

        # Only meaningful when exp+yoked are both present
        if (not va.noyc) and (len(va.flies) > 1):
            tcs += ("agarose_dual_circle_exp_min_yok",)
    if getattr(opts, "turnback_dual_circle", False):
        tcs += ("turnback_dual_circle",)

        # Only meaningful when exp+yoked are both present
        if (not va.noyc) and (len(va.flies) > 1):
            tcs += ("turnback_dual_circle_exp_min_yok",)
    if getattr(opts, "reward_return_distance", False):
        tcs += ("rrd_mean_dist",)
    if not va.noyc and not va.choice:
        tcs += ("rpid", "rpipd")
    for opt in ("wall", "agarose", "boundary", "turn"):
        if getattr(opts, opt):
            if opt == "turn":
                for boundary_tp in getattr(opts, opt):
                    for variant in ("", "_exp_min_yok"):
                        for turn_tp in ("inside_line", "outside_line"):
                            tcs += ("%s_%s_turn%s" % (turn_tp, boundary_tp, variant),)
                            tcs += (
                                "%s_%s_turn_duration%s"
                                % (turn_tp, boundary_tp, variant),
                            )
                    ellipse_ref_pts = ["edge"] + (
                        ["ctr"] if boundary_tp != "wall" else []
                    )
                    for ref_pt in ellipse_ref_pts:
                        tcs += (
                            "%s_%s_turn_duration%s" % (ref_pt, boundary_tp, variant),
                        )
                        tcs += ("%s_%s_turn%s" % (ref_pt, boundary_tp, variant),)
            else:
                tcs += (opt,)
            if opt == "wall":
                tcs += ("dbr_no_contact", "max_ctr_d_no_contact")
                for boundary_orientation in ("all", "agarose_adj"):
                    tcs += ("r_no_contact_%s" % boundary_orientation,)
            elif opt == "agarose":
                tcs += (
                    "agarose_dur_edge",
                    "agarose_dur_ctr",
                    "agarose_per_rwd",
                    "agarose_pct_edge",
                    "agarose_pct_ctr",
                )

    saved_bottom = saved_top = None
    saved_custom_selection = None
    custom_label = None
    sli_ser = None
    sli_exp_component_ser = None
    sli_ctrl_component_ser = None
    sli_total_sync_buckets = None
    reward_pi_first_bucket = None
    cross_experiment_sli_exported = False
    sli_core_cohorts_dumped = False
    sli_training_idx = getattr(opts, "best_worst_trn", 1) - 1
    use_training_mean = bool(getattr(opts, "sli_use_training_mean", False))
    sli_min_valid_buckets = int(getattr(opts, "sli_min_valid_sync_buckets", 3))
    skip_k = _effective_skip_first_sync_buckets_opts_only(opts)
    keep_k = _effective_keep_first_sync_buckets_opts_only(opts)

    raw_sel_skip = getattr(opts, "sli_select_skip_first_sync_buckets", None)
    raw_sel_keep = getattr(opts, "sli_select_keep_first_sync_buckets", None)
    sel_skip_k = skip_k if raw_sel_skip is None else max(0, int(raw_sel_skip))
    sel_keep_k = keep_k if raw_sel_keep is None else max(0, int(raw_sel_keep))

    def _sli_component_series(raw_4, training_idx, bucket_idx):
        if training_idx < 0 or training_idx >= raw_4.shape[1]:
            return None, None
        nb = raw_4.shape[3]
        start = max(0, min(int(sel_skip_k or 0), nb))
        keep = max(0, int(sel_keep_k or 0))
        end = nb if keep == 0 else min(nb, start + keep)
        if end <= start:
            return None, None
        if use_training_mean:
            exp_vals = np.nanmean(raw_4[:, training_idx, 0, start:end], axis=1)
            ctrl_vals = np.nanmean(raw_4[:, training_idx, 1, start:end], axis=1)
        else:
            b_idx = bucket_idx
            if b_idx is None:
                b_idx = max(start, end - 2)
            if b_idx < start or b_idx >= end:
                return None, None
            exp_vals = raw_4[:, training_idx, 0, b_idx]
            ctrl_vals = raw_4[:, training_idx, 1, b_idx]
        return (
            pd.Series(exp_vals, name="SLI_exp_component").astype(float),
            pd.Series(ctrl_vals, name="SLI_ctrl_component").astype(float),
        )

    need_reward_raster_sli_group = getattr(opts, "reward_raster_sli_group", None) in (
        "top",
        "bottom",
    )
    need_reward_raster_sli_sort = (
        getattr(opts, "reward_raster_sort", "none") == "sli"
    )
    need_first_n_reward_diagnostics = bool(
        getattr(opts, "first_n_reward_diagnostics", False)
    )
    need_first_n_reward_sli_comparison = bool(
        getattr(opts, "first_n_reward_sli_comparison", False)
    )

    if (
        opts.best_worst_sli
        or using_sli_set_op
        or need_reward_raster_sli_group
        or need_reward_raster_sli_sort
        or need_first_n_reward_diagnostics
        or need_first_n_reward_sli_comparison
    ) and (not va.noyc) and (not va.choice):
        tp_sli, calc_sli = typeCalc("rpid")
        trns_sli = trnsForType(va, tp_sli)
        if trns_sli:
            a_sli = np.array([vaVarForType(va_, tp_sli, calc_sli) for va_ in vas])
            a_sli = a_sli.reshape((len(vas), len(trns_sli), -1))

            raw_perf = a_sli.copy()
            n_videos = len(vas)
            n_trains = len(trns_sli)
            n_flies = len(va.flies)
            nb_sli = raw_perf.shape[2] // n_flies
            sli_total_sync_buckets = int(nb_sli)
            raw_4 = raw_perf.reshape((n_videos, n_trains, n_flies, nb_sli))
            sel_bucket_idx = _resolve_sli_select_bucket_idx(
                opts,
                nb=nb_sli,
                skip_first_sync_buckets=sel_skip_k,
                keep_first_sync_buckets=sel_keep_k,
                average_over_buckets=use_training_mean,
            )

            sli_ser = compute_sli_per_fly(
                raw_4,
                sli_training_idx,
                bucket_idx=sel_bucket_idx,
                average_over_buckets=use_training_mean,
                skip_first_sync_buckets=sel_skip_k,
                keep_first_sync_buckets=sel_keep_k,
                min_valid_buckets=sli_min_valid_buckets,
            )
            sli_exp_component_ser, sli_ctrl_component_ser = _sli_component_series(
                raw_4,
                sli_training_idx,
                sel_bucket_idx,
            )

            if (
                opts.best_worst_sli
                or need_reward_raster_sli_group
                or need_first_n_reward_diagnostics
                or need_first_n_reward_sli_comparison
            ):
                top_fraction = getattr(opts, "top_sli_fraction", None)
                bottom_fraction = getattr(opts, "bottom_sli_fraction", None)
                if (
                    (
                        need_reward_raster_sli_group
                        or need_first_n_reward_diagnostics
                        or need_first_n_reward_sli_comparison
                    )
                    and not opts.best_worst_sli
                    and top_fraction is None
                    and bottom_fraction is None
                ):
                    if (
                        need_first_n_reward_diagnostics
                        or need_first_n_reward_sli_comparison
                    ):
                        top_fraction = 0.1
                        bottom_fraction = 0.1
                    elif getattr(opts, "reward_raster_sli_group", None) == "top":
                        top_fraction = 0.1
                    elif getattr(opts, "reward_raster_sli_group", None) == "bottom":
                        bottom_fraction = 0.1

                saved_bottom, saved_top = select_fractional_groups(
                    sli_ser,
                    top_fraction=top_fraction,
                    bottom_fraction=bottom_fraction,
                )

                if saved_bottom is not None and saved_top is not None:
                    overlap = sorted(set(saved_bottom) & set(saved_top))
                    if overlap:
                        print(
                            "[SLI] WARNING: top and bottom selections overlap for "
                            f"{len(overlap)} flies "
                            f"(top_fraction={top_fraction}, "
                            f"bottom_fraction={bottom_fraction})."
                        )

            if using_sli_set_op:
                frac = getattr(opts, "best_worst_fraction", 0.1)

                def _parse_spec(name: str) -> Optional[SLISelectionSpec]:
                    val = getattr(opts, name, None)
                    if not val:
                        return None
                    try:
                        trn_str, bkt_str = val.split(",")
                        trn = int(trn_str) - 1
                        bkt = int(bkt_str) - 1
                        return SLISelectionSpec(
                            training_idx=trn,
                            bucket_idx=bkt,
                            average_over_buckets=use_training_mean,
                        )
                    except Exception:
                        print(f"[SLI] WARNING: could not parse --{name}='{val}'")
                        return None

                pos_spec = _parse_spec("sli_pos")
                neg_spec = _parse_spec("sli_neg")

                if pos_spec is None:
                    print(
                        "[SLI] WARNING: --sli-set-op used without --sli-pos; "
                        "ignoring composite selection."
                    )
                else:
                    groups = compute_sli_set_groups(
                        raw_4,
                        pos_spec=pos_spec,
                        neg_spec=neg_spec,
                        fraction=frac,
                        skip_first_sync_buckets=sel_skip_k,
                        keep_first_sync_buckets=sel_keep_k,
                        min_valid_buckets=sli_min_valid_buckets,
                    )
                    op = opts.sli_set_op
                    if op == "pos":
                        saved_custom_selection = groups.get("pos_top", [])
                        custom_label = "Positive SLI selection"
                    elif op == "neg":
                        saved_custom_selection = groups.get("neg_top", [])
                        custom_label = "Negative SLI selection"
                    elif op == "pos_minus_neg":
                        saved_custom_selection = groups.get("pos_minus_neg", [])
                        custom_label = "Pos − Neg (top)"
                    elif op == "neg_minus_pos":
                        saved_custom_selection = groups.get("neg_minus_pos", [])
                        custom_label = "Neg − Pos (top)"
                    elif op == "intersect":
                        saved_custom_selection = groups.get("intersection", [])
                        custom_label = "Intersection (top)"
                    elif op == "union":
                        saved_custom_selection = groups.get("union", [])
                        custom_label = "Union (top)"

    _generate_between_reward_plots(
        vas,
        saved_bottom=saved_bottom,
        saved_top=saved_top,
    )
    _generate_behavior_state_plots(vas)

    for tc in tcs:
        tp, calc = typeCalc(tc)
        hdr = headerForType(va, tp, calc)
        if hdr is None:
            continue
        print(hdr)
        cns = columnNamesForType(va, tp, calc, n)
        nf = len(fliesForType(va, tp, calc))
        if cns:
            nb = int(len(cns) / nf)
        trns = trnsForType(va, tp)
        if not trns:
            print("skipped")
            continue

        va_values = [vaVarForType(va, tp, calc) for va in vas]
        _raise_if_mixed_control_conditions(vas, va_values, tp, calc)
        a = np.array(va_values)
        a = a.reshape((len(vas), len(trns), -1))

        if tp in ("rpid", "rpipd") or "exp_min_yok" in tp:
            raw_perf = a.copy()
            n_videos = len(vas)
            n_trains = len(trns)
            n_flies = len(va.flies)
            logging.debug("raw perf shape: %s", raw_perf.shape)
            logging.debug("n flies: %d", n_flies)
            nb = raw_perf.shape[2] // n_flies
            raw_4 = raw_perf.reshape((n_videos, n_trains, n_flies, nb))

            # exp - yoked along fly axis
            a = np.array(
                [
                    np.subtract(
                        a[i, :, 0 : int(a.shape[2] / 2)],
                        a[i, :, int(a.shape[2] / 2) :],
                    )
                    for i in range(a.shape[0])
                ]
            )

            if (
                tp == "rpid"
                and getattr(opts, "dump_sli_cohorts", None)
                and not sli_core_cohorts_dumped
            ):
                cohort_dir = Path(opts.dump_sli_cohorts)
                t2_sb5_mask = (
                    np.isfinite(a[:, 1, 4])
                    if a.shape[1] > 1 and a.shape[2] > 4
                    else np.zeros(len(vas), dtype=bool)
                )
                t2_auc_mask = (
                    np.isfinite(signed_auc_values(a[:, 1, :]))
                    if a.shape[1] > 1 and a.shape[2] > 0
                    else np.zeros(len(vas), dtype=bool)
                )
                write_sorted_fly_list(
                    cohort_dir / "training2_sync_bucket5_sli_flies.txt",
                    t2_sb5_mask,
                    vas,
                )
                write_sorted_fly_list(
                    cohort_dir / "training2_sli_auc_flies.txt",
                    t2_auc_mask,
                    vas,
                )
                sli_core_cohorts_dumped = True

            if tp == "rpid":
                if (
                    getattr(opts, "cross_experiment_sli_export", None)
                    and not cross_experiment_sli_exported
                ):
                    export_closed_loop_sli_csv(
                        vas,
                        raw_4,
                        opts.cross_experiment_sli_export,
                        min_valid_sync_buckets=int(
                            getattr(opts, "sli_min_valid_sync_buckets", 3)
                        ),
                    )
                    cross_experiment_sli_exported = True
                if sli_ser is None:
                    sli_total_sync_buckets = int(nb)
                    sel_bucket_idx = _resolve_sli_select_bucket_idx(
                        opts,
                        nb=nb,
                        skip_first_sync_buckets=sel_skip_k,
                        keep_first_sync_buckets=sel_keep_k,
                        average_over_buckets=use_training_mean,
                    )
                    sli_ser = compute_sli_per_fly(
                        raw_4,
                        sli_training_idx,
                        bucket_idx=sel_bucket_idx,
                        average_over_buckets=use_training_mean,
                        skip_first_sync_buckets=sel_skip_k,
                        keep_first_sync_buckets=sel_keep_k,
                        min_valid_buckets=sli_min_valid_buckets,
                    )

                # Reward index (exp − yoked) for T1, SB1.
                reward_pi_first_bucket = None
                try:
                    if (
                        raw_4.shape[1] > 0  # at least one training
                        and raw_4.shape[2] > 1  # exp + yoked present
                        and raw_4.shape[3] > 0  # at least one sync bucket
                    ):
                        if skip_k:
                            print(
                                "[correlations] NOTE: --skip-first-sync-buckets does not affect "
                                "reward_pi_first_bucket (always T1, SB1)."
                            )
                        b0 = 0
                        reward_pi_first_bucket = raw_4[:, 0, 0, b0] - raw_4[:, 0, 1, b0]
                    else:
                        print(
                            "[correlations] WARNING: raw_4 too small to extract "
                            "reward PI for T1, bucket 1"
                        )
                except Exception as e:
                    print(
                        "[correlations] WARNING: error computing reward PI for "
                        f"T1, bucket 1: {e}"
                    )

        if using_sli_set_op and _tp_supports_sli_defined_subsets(tp):
            composite_group = saved_custom_selection
        else:
            composite_group = None

        if (
            getattr(opts, "log_fly_grps", False)
            and composite_group is not None
            and tp == "rpid"
        ):
            op = opts.sli_set_op
            log_fly_group("SLI_CUSTOM_" + op.upper(), composite_group, vas)

        # Fetch SLI groups based on best/worst percentiles
        selected_bottom = selected_top = None
        if opts.best_worst_sli and _tp_supports_sli_defined_subsets(tp):
            selected_bottom, selected_top = saved_bottom, saved_top

        # now call the plotting function for either training or post
        should_plot = False
        if opts.best_worst_sli:
            best_worst_extreme = getattr(opts, "best_worst_extreme", "both")
            if best_worst_extreme == "top":
                should_plot = bool(selected_top)
            elif best_worst_extreme == "bottom":
                should_plot = bool(selected_bottom)
            else:
                should_plot = bool(selected_bottom) or bool(selected_top)

        if using_sli_set_op and saved_custom_selection is not None:
            should_plot = True
        if _tp_supports_sli_defined_subsets(tp) and should_plot:
            best_worst_extreme = getattr(opts, "best_worst_extreme", "both")
            sli_extremes = None
            sli_selected_arg = None
            if (
                opts.best_worst_sli
                and not using_sli_set_op
                and (selected_bottom is not None or selected_top is not None)
            ):
                sli_extremes = best_worst_extreme  # "top"|"bottom"|"both"
                if best_worst_extreme == "top":
                    sli_selected_arg = ([], selected_top or [])
                elif best_worst_extreme == "bottom":
                    sli_selected_arg = (selected_bottom or [], [])
                else:
                    sli_selected_arg = (selected_bottom or [], selected_top or [])

            if sli_selected_arg == ([], []):
                sli_selected_arg = None
                sli_extremes = None

            plotRewards(
                va,
                tp,
                a,
                trns,
                gis,
                gls,
                vas,
                save_auc_types=SAVE_AUC_TYPES,
                sli_extremes=sli_extremes,
                sli_fraction=getattr(
                    opts, "best_worst_fraction", None
                ),  # legacy compatibility
                sli_top_fraction=getattr(opts, "top_sli_fraction", None),
                sli_bottom_fraction=getattr(opts, "bottom_sli_fraction", None),
                sli_training_idx=sli_training_idx,
                sli_selected=sli_selected_arg,
                num_trainings=opts.num_trainings,
                sli_custom_selection=(
                    saved_custom_selection if using_sli_set_op else None
                ),
                sli_custom_label=(custom_label if using_sli_set_op else None),
            )
            if tp == "rpd" and getattr(opts, "rpd_exp_only_plot", False):
                plotRewards(
                    va,
                    tp,
                    a,
                    trns,
                    gis,
                    gls,
                    vas,
                    save_auc_types=None,
                    sli_extremes=sli_extremes,
                    sli_fraction=getattr(opts, "best_worst_fraction", None),
                    sli_top_fraction=getattr(opts, "top_sli_fraction", None),
                    sli_bottom_fraction=getattr(opts, "bottom_sli_fraction", None),
                    sli_training_idx=sli_training_idx,
                    sli_selected=sli_selected_arg,
                    num_trainings=opts.num_trainings,
                    sli_custom_selection=(
                        saved_custom_selection if using_sli_set_op else None
                    ),
                    sli_custom_label=(custom_label if using_sli_set_op else None),
                    plot_fly_roles=(0,),
                    output_suffix="_exp_only",
                )
            if (
                tp == "rpid"
                and opts.best_worst_sli
                and (selected_bottom is not None or selected_top is not None)
            ):
                plot_individual_strategy_overlays(
                    vas=vas,
                    gls=gls,
                    opts=opts,
                    sli_selected=(selected_bottom or [], selected_top or []),
                )

        if tp == "rpid" and sli_ser is not None:
            sli_ctx = SLIContext(
                training_idx=sli_training_idx,
                average_over_buckets=use_training_mean,
                skip_first_sync_buckets=sel_skip_k,
                keep_first_sync_buckets=sel_keep_k,
                explicit_bucket_idx=sel_bucket_idx,
                total_sync_buckets=sli_total_sync_buckets,
            )
            reward_rate_inherits_sli_bucket = (
                getattr(opts, "corr_reward_rate_trn", None) is None
                and getattr(opts, "corr_reward_rate_use_training_mean", None) is None
                and getattr(opts, "corr_reward_rate_skip_first_sync_buckets", None)
                is None
                and getattr(opts, "corr_reward_rate_keep_first_sync_buckets", None)
                is None
            )
            reward_rate_ctx = SLIContext(
                training_idx=(
                    sli_ctx.training_idx
                    if getattr(opts, "corr_reward_rate_trn", None) is None
                    else int(getattr(opts, "corr_reward_rate_trn")) - 1
                ),
                average_over_buckets=(
                    sli_ctx.average_over_buckets
                    if getattr(opts, "corr_reward_rate_use_training_mean", None)
                    is None
                    else bool(getattr(opts, "corr_reward_rate_use_training_mean"))
                ),
                skip_first_sync_buckets=(
                    sli_ctx.skip_first_sync_buckets
                    if getattr(opts, "corr_reward_rate_skip_first_sync_buckets", None)
                    is None
                    else max(
                        0,
                        int(
                            getattr(
                                opts,
                                "corr_reward_rate_skip_first_sync_buckets",
                            )
                        ),
                    )
                ),
                keep_first_sync_buckets=(
                    sli_ctx.keep_first_sync_buckets
                    if getattr(opts, "corr_reward_rate_keep_first_sync_buckets", None)
                    is None
                    else max(
                        0,
                        int(
                            getattr(
                                opts,
                                "corr_reward_rate_keep_first_sync_buckets",
                            )
                        ),
                    )
                ),
                explicit_bucket_idx=(
                    sli_ctx.explicit_bucket_idx
                    if reward_rate_inherits_sli_bucket
                    else None
                ),
                total_sync_buckets=sli_total_sync_buckets,
            )
            sli_selected_for_correlations = None
            sli_extremes_for_correlations = None
            if opts.best_worst_sli and (
                selected_bottom is not None or selected_top is not None
            ):
                sli_selected_for_correlations = (
                    selected_bottom or [],
                    selected_top or [],
                )
                sli_extremes_for_correlations = getattr(
                    opts, "best_worst_extreme", "both"
                )

            if getattr(opts, "memory_saver", False):
                print(
                    '[memory_saver] skipping "cross-fly correlation scatter plots" because '
                    "memory-saver may replace full trajectories with SlimTrajectory stubs; "
                    "these plots can lazily compute metrics that require full reward-entry state."
                )
            else:
                corr_sli_min_valid_raw = getattr(
                    opts, "corr_sli_min_valid_sync_buckets", None
                )
                corr_sli_min_valid_buckets = int(
                    getattr(opts, "sli_min_valid_sync_buckets", 3)
                    if corr_sli_min_valid_raw is None
                    else corr_sli_min_valid_raw
                )
                corr_sli_ser = sli_ser
                if sli_ctx.average_over_buckets:
                    corr_sli_ser = compute_sli_per_fly(
                        raw_4,
                        sli_ctx.training_idx,
                        bucket_idx=sli_ctx.explicit_bucket_idx,
                        average_over_buckets=True,
                        skip_first_sync_buckets=sli_ctx.skip_first_sync_buckets,
                        keep_first_sync_buckets=sli_ctx.keep_first_sync_buckets,
                        min_valid_buckets=corr_sli_min_valid_buckets,
                    )
                sli_t2_sb5_ser = compute_sli_per_fly(
                    raw_4,
                    training_idx=1,
                    bucket_idx=4,
                    average_over_buckets=False,
                )
                sli_t1_sb2_sb5_mean_ser = compute_sli_per_fly(
                    raw_4,
                    training_idx=0,
                    average_over_buckets=True,
                    skip_first_sync_buckets=1,
                    keep_first_sync_buckets=4,
                    min_valid_buckets=corr_sli_min_valid_buckets,
                )
                sli_t2_sb2_sb5_mean_ser = compute_sli_per_fly(
                    raw_4,
                    training_idx=1,
                    average_over_buckets=True,
                    skip_first_sync_buckets=1,
                    keep_first_sync_buckets=4,
                    min_valid_buckets=corr_sli_min_valid_buckets,
                )
                plot_cross_fly_correlations(
                    sli_values=corr_sli_ser,
                    vas=vas,
                    training_idx=sli_training_idx,
                    opts=opts,
                    reward_pi_first_bucket=reward_pi_first_bucket,
                    out_dir="imgs/correlations",
                    plot_customizer=customizer,
                    sli_ctx=sli_ctx,
                    reward_rate_ctx=reward_rate_ctx,
                    sli_t2_sb5_values=sli_t2_sb5_ser,
                    sli_t1_sb2_sb5_mean_values=sli_t1_sb2_sb5_mean_ser,
                    sli_t2_sb2_sb5_mean_values=sli_t2_sb2_sb5_mean_ser,
                    sli_selected=sli_selected_for_correlations,
                    sli_extremes=sli_extremes_for_correlations,
                )

        a_orig = a.copy()

        if (
            not opts.independent_exclusion
            and len(va.flies) > 1
            and (
                tp
                in (
                    "rpi",
                    "rpip",
                    "rpd-c",
                    "dbr",
                    "dbr_no_contact",
                    "agarose",
                    "boundary",
                    "wall",
                    "max_ctr_d_no_contact",
                    "agarose_dual_circle",
                    "turnback_dual_circle",
                )
                or "r_no_contact_" in tp
                or "_turn" in tp
            )
            and not "exp_min_yok" in tp
        ):
            a = propagate_nans(a)
        # a's dimensions: video, training, bucket or fly x bucket
        assert cns is None or a.shape[2] == len(cns)
        checkValues(vas, tp, calc, a)
        if tp == "ppi":
            for i, t in enumerate(trns):
                ttest_1samp(a[:, i, 0], 0, "%s %s" % (t.name(), cns[0]))
        elif tp in ("rpi", "rpid"):
            a_for_ttest = a_orig if tp == "rpi" else a
            for i, t in enumerate(trns):
                if t.hasSymCtrl():
                    for j, cn in enumerate(cns or []):
                        ttest_1samp(a_for_ttest[:, i, j], 0, "%s %s" % (t.name(), cn))
            plotRewards(
                va,
                tp,
                a,
                trns,
                gis,
                gls,
                vas,
                save_auc_types=SAVE_AUC_TYPES,
                num_trainings=opts.num_trainings,
            )
            audit_rpid_auc = getattr(opts, "audit_rpid_auc", None)
            if tp == "rpid" and audit_rpid_auc:
                audit_rows, audit_mismatches = write_rpid_auc_audit_csv(
                    vas,
                    trns,
                    raw_4,
                    out_csv=audit_rpid_auc,
                    sync_bucket_minutes=opts.syncBucketLenMin,
                )
                mismatch_msg = (
                    ""
                    if audit_mismatches == 0
                    else f"; WARNING: {audit_mismatches} AUC mismatches"
                )
                print(
                    f"[rpid AUC audit] wrote {audit_rpid_auc} "
                    f"(rows={audit_rows}{mismatch_msg})"
                )
            if len(trns) > 1 and all(t.hasSymCtrl() for t in trns[:2]):
                test_hdr = "first sync bucket, training 1 vs. 2"
                if tp == "rpid":
                    test_hdr += " (exp - yok)"
                ttest_rel(a_for_ttest[:, 0, 0], a_for_ttest[:, 1, 0], test_hdr)
            for i, t in enumerate(trns):
                lb = nb - 1
                if nf == 1 and not t.hasSymCtrl() or lb == 0:
                    continue
                while True:
                    ab = [
                        (
                            a_for_ttest[:, i, b]
                            if t.hasSymCtrl()
                            else a_for_ttest[:, i, b] - a_for_ttest[:, i, b + nb]
                        )
                        for b in (0, lb)
                    ]
                    nbt = ttest_rel(
                        ab[0],
                        ab[1],
                        "%s, fly %s, bucket #%d vs. #%d"
                        % (t.name(), "1" if t.hasSymCtrl() else "delta", 1, lb + 1),
                    )[3]
                    if nbt < 2 and lb > 1:
                        lb = lb - 1
                    else:
                        break
        elif tp in (
            "meddist",
            "meddist_exp_min_yok",
            "rpd_exp_min_yok",
            "commag",
            "commag_exp_min_yok",
            "agarose_dual_circle_exp_min_yok",
            "turnback_dual_circle_exp_min_yok",
            "rrd_mean_dist",
        ):
            plotRewards(
                va,
                tp,
                a,
                trns,
                gis,
                gls,
                vas,
                save_auc_types=SAVE_AUC_TYPES,
                num_trainings=opts.num_trainings,
            )
        elif tp in ("rpip", "rpipd"):
            plotRewards(
                va, tp, a, trns, gis, gls, vas, num_trainings=opts.num_trainings
            )
        elif tp in (
            "rpd",
            "agarose_per_rwd",
            "agarose_pct_edge",
            "agarose_pct_ctr",
            "agarose_dual_circle",
            "turnback_dual_circle",
        ):
            for i, t in enumerate(trns):
                last_bkt = nb
                a0 = a[:, i, 0]
                a1 = a[:, i, last_bkt - 1]
                if np.all(np.isnan(a1)):
                    last_bkt -= 1
                    a1 = a[:, i, last_bkt - 1]
                ttest_rel(a0, a1, "%s, bucket #%d vs. #%d" % (t.name(), 1, last_bkt))
            plotRewards(
                va,
                tp,
                a,
                trns,
                gis,
                gls,
                vas,
                save_auc_types=SAVE_AUC_TYPES,
                num_trainings=opts.num_trainings,
            )
            if tp == "rpd" and getattr(opts, "rpd_exp_only_plot", False):
                plotRewards(
                    va,
                    tp,
                    a,
                    trns,
                    gis,
                    gls,
                    vas,
                    save_auc_types=None,
                    num_trainings=opts.num_trainings,
                    plot_fly_roles=(0,),
                    output_suffix="_exp_only",
                )
        elif (
            tp
            in (
                "wall",
                "agarose",
                "boundary",
                "dbr",
                "max_ctr_d_no_contact",
                "psc_conc",
                "psc_shift",
            )
            or "_turn" in tp
            or "r_no_contact" in tp
            or "_dur" in tp
        ):
            plotRewards(
                va, tp, a, trns, gis, gls, vas, num_trainings=opts.num_trainings
            )
        elif tp in ["pcm", "turn", "pivot"]:
            if not va.noyc:
                nPts = a.shape[2] // 2
                a = a[:, :, slice(nPts, None) if opts.yoked else slice(None, nPts)]
            plotRewards(
                va, tp, a, trns, gis, gls, vas, num_trainings=opts.num_trainings
            )
        elif tp == "nrp":
            for i, t in enumerate(trns):
                for i1, i2 in ((0, 1), (4, 5), (0, 4), (1, 5), (2, 6), (3, 7)):
                    if i2 < a.shape[2]:
                        ttest_rel(
                            a[:, i, i1],
                            a[:, i, i2],
                            "training %d, %s vs. %s" % (t.n, cns[i1], cns[i2]),
                        )
        elif tp == "nrpp":
            plotRewards(
                va, tp, a, trns, gis, gls, vas, num_trainings=opts.num_trainings
            )
        elif tp == "rdp":
            ttest_rel(a[:, 0, 0], a[:, 0, 1], va.rdpInterval + ", %s vs. %s" % cns[:2])
            plotRdpStats(vas, gls, False)
        elif tp == "bysb2":
            for i, t in enumerate(trns):
                ab = [
                    np.hstack((a[:, i, b], a[:, i, b + nb])) if opts.ol else a[:, i, b]
                    for b in (0, nb - 1)
                ]
                ttest_rel(ab[0], ab[1], "%s, bucket #%d vs. #%d" % (t.name(), 1, nb))
        elif tp in ("spd", "stp", "rpm"):
            spst = tp in ("spd", "stp")
            fm = "{:.1f}" if tp == "rpm" else ("{:.2f}" if tp == "spd" else "{:.1%}")
            if ng == 1 and spst and nf == 2:
                for i, t in enumerate(trns):
                    ttest_rel(
                        a[:, i, 1],
                        a[:, i, 3],
                        "training %d, %s vs. %s" % (t.n, cns[1], cns[3]),
                    )
            print(
                "means with 95%% confidence intervals%s:"
                % (" (pre, training)" if spst else "")
            )
            if (
                tp == "spd"
                and va.ct in (CT.htl, CT.large, CT.large2)
                and SPEED_ON_BOTTOM
            ):
                print("note: sidewall and lid currently included")
            flies, groups = fliesForType(va, tp) if ng == 1 else (0,), list(range(ng))
            mgll = None if ng == 1 else max(len(g) for g in gls)
            ns = [np.count_nonzero(gis == g) for g in groups]
            print('  n = %s  (in "()" below if different)' % util.join(", ", ns))
            for i, t in enumerate(trns):
                for f, g in itertools.product(flies, groups):
                    txt = []
                    for b in range(nb):
                        ci = nb * f + b
                        mcn = util.meanConfInt(
                            a[np.flatnonzero(gis == g), i, ci], asDelta=True
                        )
                        sn = mcn[2] != ns[g]
                        txt.append(
                            ("%s ±%s%s" % (fm, fm, " ({})" if sn else "")).format(
                                *mcn[: 3 if sn else 2]
                            )
                        )
                    print(
                        "  %s %s: %s"
                        % (
                            "t%d," % t.n if f == 0 and g == 0 else " " * 3,
                            "%s fly" % flyDesc(f) if ng == 1 else gls[g].ljust(mgll),
                            ", ".join(txt),
                        )
                    )
            if tp == "rpm":
                report_training_rewards_per_distance(vas, trns, gis, gls)
        # handle "type codes" included in postAnalyze() for checkValues()
        elif tp == None:
            pass
        else:
            adba = tp == "adb" and not calc
            if (calc or adba) and nf == 2:
                assert nb == 2
                for b in range(1 + adba):
                    for i, t in enumerate(trns):
                        ttest_rel(
                            a[:, i, b],
                            a[:, i, b + nb],
                            "training %d, %s vs. %s" % (t.n, cns[b], cns[b + nb]),
                        )
                if not adba:
                    ttest_rel(a[:, 0, 2], a[:, 0, 3], "training 1, %s vs. %s" % cns[2:])
            if not calc:
                ttest_rel(a[:, 0, 0], a[:, 0, 1], "training 1, %s vs. %s" % cns[:2])
                if len(trns) > 1:
                    ttest_rel(a[:, 0, 0], a[:, 1, 0], "%s, training 1 vs. 2" % cns[0])
            if nf == 1 and calc:
                print("skipped")

    if opts.rdp:
        plotRdpStats(vas, gls)
    if opts.circle:
        plotAngularVelocity(vas, opts, gls)
        plotTurnRadiusHist(vas, gls, opts.yoked)

    if getattr(opts, "reward_raster", False):
        vas_for_raster = vas
        raster_sli_group = getattr(opts, "reward_raster_sli_group", None)

        if raster_sli_group == "top":
            if saved_top is None:
                print(
                    "[reward_raster] WARNING: top-SLI restriction requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_raster = [vas[i] for i in saved_top]
                print(
                    f"[reward_raster] restricting to {len(vas_for_raster)} top-SLI flies"
                )
        elif raster_sli_group == "bottom":
            if saved_bottom is None:
                print(
                    "[reward_raster] WARNING: bottom-SLI restriction requested "
                    "but no bottom-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_raster = [vas[i] for i in saved_bottom]
                print(
                    f"[reward_raster] restricting to {len(vas_for_raster)} bottom-SLI flies"
                )

        raster_subset_label = None
        if raster_sli_group == "top" and saved_top is not None:
            frac = getattr(opts, "top_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            raster_subset_label = f"Restricted to top {100*frac:.1f}% SLI flies"
        elif raster_sli_group == "bottom" and saved_bottom is not None:
            frac = getattr(opts, "bottom_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            raster_subset_label = f"Restricted to bottom {100*frac:.1f}% SLI flies"

        raster_sli_values = None
        if sli_ser is not None:
            if raster_sli_group == "top" and saved_top is not None:
                raster_sli_values = [float(sli_ser.iloc[i]) for i in saved_top]
            elif raster_sli_group == "bottom" and saved_bottom is not None:
                raster_sli_values = [float(sli_ser.iloc[i]) for i in saved_bottom]
            else:
                raster_sli_values = [float(x) for x in sli_ser.to_numpy(dtype=float)]

        cfg = RewardRasterConfig(
            out_file=getattr(opts, "reward_raster_out", "imgs/reward_raster.png"),
            nflies=int(getattr(opts, "reward_raster_nflies", 0)),
            seed=getattr(opts, "reward_raster_seed", None),
            per_training=bool(getattr(opts, "reward_raster_per_training", False)),
            marker_size=float(getattr(opts, "reward_raster_marker_size", 6.0)),
            trainings=getattr(opts, "reward_raster_trainings", None),
            skip_first_sync_buckets=_effective_skip_first_sync_buckets_opts_only(opts),
            keep_first_sync_buckets=_effective_keep_first_sync_buckets_opts_only(opts),
            first_n_rewards=int(
                getattr(opts, "reward_raster_first_n_rewards", 0) or 0
            ),
            subset_label=raster_subset_label,
            sort_by=str(getattr(opts, "reward_raster_sort", "none") or "none"),
            sli_values=raster_sli_values,
        )
        rr = RewardRasterPlotter(
            vas=vas_for_raster, opts=opts, gls=gls, cfg=cfg
        )
        rr.plot()

    if getattr(opts, "first_n_reward_diagnostics", False):
        vas_for_diag = vas
        diag_sli_group = getattr(opts, "first_n_reward_diagnostics_sli_group", None)
        if diag_sli_group in (None, ""):
            diag_sli_group = "all"

        if diag_sli_group == "top":
            if saved_top is None:
                print(
                    "[first_n_reward_diag] WARNING: top-SLI restriction requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_diag = [vas[i] for i in saved_top]
                print(
                    f"[first_n_reward_diag] restricting to {len(vas_for_diag)} top-SLI flies"
                )
        elif diag_sli_group == "bottom":
            if saved_bottom is None:
                print(
                    "[first_n_reward_diag] WARNING: bottom-SLI restriction requested "
                    "but no bottom-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_diag = [vas[i] for i in saved_bottom]
                print(
                    f"[first_n_reward_diag] restricting to {len(vas_for_diag)} bottom-SLI flies"
                )

        diag_subset_label = None
        if diag_sli_group == "all":
            diag_subset_label = "All flies"
        elif diag_sli_group == "top" and saved_top is not None:
            frac = getattr(opts, "top_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            diag_subset_label = f"Restricted to top {100*frac:.1f}% SLI flies"
        elif diag_sli_group == "bottom" and saved_bottom is not None:
            frac = getattr(opts, "bottom_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            diag_subset_label = f"Restricted to bottom {100*frac:.1f}% SLI flies"

        diag_sli_values = None
        if sli_ser is not None:
            if diag_sli_group == "top" and saved_top is not None:
                diag_sli_values = [float(sli_ser.iloc[i]) for i in saved_top]
            elif diag_sli_group == "bottom" and saved_bottom is not None:
                diag_sli_values = [float(sli_ser.iloc[i]) for i in saved_bottom]
            else:
                diag_sli_values = [float(x) for x in sli_ser.to_numpy(dtype=float)]

        diag_cfg = FirstNRewardDiagnosticsConfig(
            csv_out=str(
                getattr(
                    opts,
                    "first_n_reward_diagnostics_csv",
                    FIRST_N_REWARD_DIAGNOSTICS_CSV_FILE,
                )
            ),
            npz_out=getattr(opts, "first_n_reward_diagnostics_npz", None),
            plot_out=str(
                getattr(
                    opts,
                    "first_n_reward_diagnostics_plot_out",
                    FIRST_N_REWARD_DIAGNOSTICS_PLOT_FILE,
                )
            ),
            trainings=getattr(opts, "first_n_reward_diagnostics_trainings", None),
            skip_first_sync_buckets=_effective_skip_first_sync_buckets_opts_only(opts),
            keep_first_sync_buckets=_effective_keep_first_sync_buckets_opts_only(opts),
            first_n_rewards=max(
                1, int(getattr(opts, "first_n_reward_diagnostics_n", 10) or 10)
            ),
            subset_label=diag_subset_label,
            sli_values=diag_sli_values,
            pi_threshold=int(
                getattr(opts, "first_n_reward_diagnostics_pi_threshold", 10) or 0
            ),
            max_span_s=getattr(
                opts, "first_n_reward_diagnostics_max_span_s", None
            ),
            max_time_to_nth_s=getattr(
                opts, "first_n_reward_diagnostics_max_time_to_nth_s", None
            ),
            x_by=str(
                getattr(
                    opts,
                    "first_n_reward_diagnostics_x_by",
                    "first_n_reward_span_s",
                )
                or "first_n_reward_span_s"
            ),
            y_by=str(
                getattr(
                    opts,
                    "first_n_reward_diagnostics_y_by",
                    "sli",
                )
                or "sli"
            ),
            color_by=getattr(
                opts,
                "first_n_reward_diagnostics_color_by",
                "control_circle_entry_count_by_cutoff",
            ),
            xlabel=getattr(opts, "first_n_reward_diagnostics_xlabel", None),
            ylabel=getattr(opts, "first_n_reward_diagnostics_ylabel", None),
            label_low_sli_outliers=int(
                getattr(
                    opts,
                    "first_n_reward_diagnostics_label_low_sli_outliers",
                    0,
                )
                or 0
            ),
            reward_event_type=str(
                getattr(
                    opts,
                    "first_n_reward_diagnostics_reward_event_type",
                    "actual",
                )
                or "actual"
            ),
            sli_training_idx=sli_training_idx,
            sli_average_over_buckets=use_training_mean,
            sli_skip_first_sync_buckets=sel_skip_k,
            sli_keep_first_sync_buckets=sel_keep_k,
            sli_explicit_bucket_idx=sel_bucket_idx,
            sli_total_sync_buckets=sli_total_sync_buckets,
            axis_size_inches=getattr(
                opts, "standard_plot_axis_size", DEFAULT_PLOT_AXIS_SIZE_INCHES
            ),
        )
        diag_plotter = FirstNRewardDiagnosticsPlotter(
            vas=vas_for_diag,
            opts=opts,
            gls=gls,
            cfg=diag_cfg,
            customizer=customizer,
        )
        diag_plotter.run()

    if getattr(opts, "first_n_reward_sli_comparison", False):
        if saved_top is None or saved_bottom is None:
            print(
                "[first_n_reward_sli_cmp] WARNING: top/bottom SLI groups are not "
                "available; skipping comparison plot."
            )
        elif len(saved_top) == 0 or len(saved_bottom) == 0:
            print(
                "[first_n_reward_sli_cmp] WARNING: top/bottom SLI groups are empty; "
                "skipping comparison plot."
            )
        else:
            top_fraction = getattr(opts, "top_sli_fraction", None)
            bottom_fraction = getattr(opts, "bottom_sli_fraction", None)
            if top_fraction is None:
                top_fraction = getattr(opts, "best_worst_fraction", 0.1)
            if bottom_fraction is None:
                bottom_fraction = getattr(opts, "best_worst_fraction", 0.1)

            cmp_cfg = FirstNRewardSLIComparisonConfig(
                plot_out=str(
                    getattr(
                        opts,
                        "first_n_reward_sli_comparison_plot_out",
                        FIRST_N_REWARD_SLI_COMPARISON_PLOT_FILE,
                    )
                ),
                csv_out=str(
                    getattr(
                        opts,
                        "first_n_reward_sli_comparison_csv",
                        FIRST_N_REWARD_SLI_COMPARISON_CSV_FILE,
                    )
                ),
                trainings=getattr(
                    opts, "first_n_reward_sli_comparison_trainings", None
                ),
                skip_first_sync_buckets=_effective_skip_first_sync_buckets_opts_only(
                    opts
                ),
                keep_first_sync_buckets=_effective_keep_first_sync_buckets_opts_only(
                    opts
                ),
                first_n_rewards=max(
                    1, int(getattr(opts, "first_n_reward_sli_comparison_n", 10) or 10)
                ),
                pi_threshold=int(
                    getattr(opts, "first_n_reward_sli_comparison_pi_threshold", 10)
                    or 0
                ),
                max_span_s=getattr(
                    opts, "first_n_reward_sli_comparison_max_span_s", None
                ),
                max_time_to_nth_s=getattr(
                    opts, "first_n_reward_sli_comparison_max_time_to_nth_s", None
                ),
                metric=str(
                    getattr(
                        opts,
                        "first_n_reward_sli_comparison_metric",
                        "time_to_nth_actual_reward_s",
                    )
                    or "time_to_nth_actual_reward_s"
                ),
                reward_event_type=str(
                    getattr(
                        opts,
                        "first_n_reward_sli_comparison_reward_event_type",
                        "actual",
                    )
                    or "actual"
                ),
                top_label=f"Top {100*float(top_fraction):.1f}% SLI",
                bottom_label=f"Bottom {100*float(bottom_fraction):.1f}% SLI",
                sli_training_idx=sli_training_idx,
                sli_average_over_buckets=use_training_mean,
                sli_skip_first_sync_buckets=sel_skip_k,
                sli_keep_first_sync_buckets=sel_keep_k,
                sli_explicit_bucket_idx=sel_bucket_idx,
                sli_total_sync_buckets=sli_total_sync_buckets,
            )
            cmp_plotter = FirstNRewardSLIComparisonPlotter(
                vas_top=[vas[i] for i in saved_top],
                vas_bottom=[vas[i] for i in saved_bottom],
                opts=opts,
                gls=gls,
                top_sli_values=(
                    [float(sli_ser.iloc[i]) for i in saved_top]
                    if sli_ser is not None
                    else None
                ),
                bottom_sli_values=(
                    [float(sli_ser.iloc[i]) for i in saved_bottom]
                    if sli_ser is not None
                    else None
                ),
                cfg=cmp_cfg,
            )
            cmp_plotter.run()

    skip_eff = _effective_skip_first_sync_buckets_opts_only(opts)
    keep_eff = _effective_keep_first_sync_buckets_opts_only(opts)

    do_plot = bool(getattr(opts, "reward_count_hist", False))
    do_export = bool(getattr(opts, "reward_count_export_hist", None))

    if va.circle and (do_plot or do_export):
        vas_for_hist = vas

        sli_group = getattr(opts, "reward_count_sli_group", None)

        # Backward compatibility for older top-only flag, if present
        if sli_group is None and getattr(opts, "reward_count_top_sli", False):
            sli_group = "top"

        if sli_group == "top":
            if saved_top is None:
                print(
                    "[reward_count] WARNING: top-SLI restriction requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_hist = [vas[i] for i in saved_top]
                print(
                    f"[reward_count] restricting to {len(vas_for_hist)} top-SLI flies"
                )
        elif sli_group == "bottom":
            if saved_bottom is None:
                print(
                    "[reward_count] WARNING: bottom-SLI restriction requested "
                    "but no bottom-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_hist = [vas[i] for i in saved_bottom]
                print(
                    f"[reward_count] restricting to {len(vas_for_hist)} bottom-SLI flies"
                )

        subset_label = None
        if sli_group == "top" and saved_top is not None:
            frac = getattr(opts, "top_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to top {100*frac:.1f}% SLI flies"
        elif sli_group == "bottom" and saved_bottom is not None:
            frac = getattr(opts, "bottom_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to bottom {100*frac:.1f}% SLI flies"

        rc_cfg = RewardCountHistogramConfig(
            out_file=REWARD_COUNT_HIST_IMG_FILE,  # define a constant path like your others
            bins=getattr(opts, "reward_count_nbins", 25),
            xmax=getattr(opts, "reward_count_max", None),
            bin_edges=_parse_float_csv_or_edge_groups_or_none(
                getattr(opts, "reward_count_bin_edges", None)
            ),
            normalize=getattr(opts, "reward_count_normalize", False),
            pool_trainings=getattr(opts, "reward_count_pool_trainings", False),
            skip_first_sync_buckets=skip_eff,
            keep_first_sync_buckets=keep_eff,
            subset_label=subset_label,
            ymax=getattr(opts, "reward_count_ymax", None),
            per_fly=getattr(opts, "reward_count_per_fly", False),
            trainings=getattr(opts, "reward_count_trainings", None),
            min_segs_per_fly=1,  # reward-count produces 1 value per fly
        )

        rc_plotter = RewardCountHistogramPlotter(
            vas=vas_for_hist, opts=opts, gls=gls, customizer=customizer, cfg=rc_cfg
        )

        out_npz = getattr(opts, "reward_count_export_hist", None)
        if do_export:
            rc_plotter.export_histograms_npz(out_npz)
        if do_plot:
            rc_plotter.plot_histograms()

    do_total_plot = bool(getattr(opts, "reward_count_total_bars", False))
    do_total_export = bool(getattr(opts, "reward_count_total_export", None))

    if va.circle and (do_total_plot or do_total_export):
        vas_for_totals = vas

        sli_group = getattr(opts, "reward_count_total_sli_group", None)

        # Backward compatibility for older top-only flag, if present
        if sli_group is None and getattr(opts, "reward_count_total_top_sli", False):
            sli_group = "top"

        if sli_group == "top":
            if saved_top is None:
                print(
                    "[reward_count_total] WARNING: top-SLI restriction requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_totals = [vas[i] for i in saved_top]
                print(
                    f"[reward_count_total] restricting to {len(vas_for_totals)} top-SLI flies"
                )
        elif sli_group == "bottom":
            if saved_bottom is None:
                print(
                    "[reward_count_total] WARNING: bottom-SLI restriction requested "
                    "but no bottom-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_totals = [vas[i] for i in saved_bottom]
                print(
                    f"[reward_count_total] restricting to {len(vas_for_totals)} bottom-SLI flies"
                )

        subset_label = None
        if sli_group == "top" and saved_top is not None:
            frac = getattr(opts, "top_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to top {100*frac:.1f}% SLI flies"
        elif sli_group == "bottom" and saved_bottom is not None:
            frac = getattr(opts, "bottom_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to bottom {100*frac:.1f}% SLI flies"

        cfg = RewardCountTotalsConfig(
            out_file=REWARD_COUNT_TOTAL_BARS_IMG_FILE,
            pool_trainings=getattr(opts, "reward_count_total_pool_trainings", False),
            trainings=getattr(opts, "reward_count_total_trainings", None),
            skip_first_sync_buckets=skip_eff,
            keep_first_sync_buckets=keep_eff,
            subset_label=subset_label,
            ymax=getattr(opts, "reward_count_total_ymax", None),
            ci=getattr(opts, "reward_count_total_ci", False),
            ci_conf=float(getattr(opts, "reward_count_total_ci_conf", 0.95)),
            show_points=getattr(opts, "reward_count_total_show_points", False),
            # min_segs_per_fly not needed: this is 1 scalar per fly
        )

        plotter = RewardCountTotalsPlotter(
            vas=vas_for_totals, opts=opts, gls=gls, customizer=customizer, cfg=cfg
        )

        out_npz = getattr(opts, "reward_count_total_export", None)
        if do_total_export:
            plotter.export_npz(out_npz)
        if do_total_plot:
            plotter.plot_bars()

    # ---------------- Rewards per distance traveled (pooled-window scalar bars) ----------------
    do_rpd_total_plot = bool(getattr(opts, "rpd_total_bars", False))
    do_rpd_total_export = bool(getattr(opts, "rpd_total_export", None))

    if va.circle and (do_rpd_total_plot or do_rpd_total_export):
        vas_for_totals = vas
        rpd_total_sli_values = None
        rpd_total_sli_exp_values = None
        rpd_total_sli_ctrl_values = None
        rpd_total_selected_indices = list(range(len(vas)))

        sli_group = getattr(opts, "rpd_total_sli_group", None)
        if sli_group == "top":
            if saved_top is None:
                print(
                    "[rpd_total] WARNING: top-SLI restriction requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_totals = [vas[i] for i in saved_top]
                rpd_total_selected_indices = list(saved_top)
                print(
                    f"[rpd_total] restricting to {len(vas_for_totals)} top-SLI flies"
                )
        elif sli_group == "bottom":
            if saved_bottom is None:
                print(
                    "[rpd_total] WARNING: bottom-SLI restriction requested "
                    "but no bottom-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_totals = [vas[i] for i in saved_bottom]
                rpd_total_selected_indices = list(saved_bottom)
                print(
                    f"[rpd_total] restricting to {len(vas_for_totals)} bottom-SLI flies"
                )

        subset_label = None
        if sli_group == "top" and saved_top is not None:
            frac = getattr(opts, "top_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to top {100*float(frac):.1f}% SLI flies"
        elif sli_group == "bottom" and saved_bottom is not None:
            frac = getattr(opts, "bottom_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to bottom {100*float(frac):.1f}% SLI flies"

        if sli_ser is not None:
            rpd_total_sli_values = [
                float(sli_ser.iloc[i]) for i in rpd_total_selected_indices
            ]
        if sli_exp_component_ser is not None:
            rpd_total_sli_exp_values = [
                float(sli_exp_component_ser.iloc[i])
                for i in rpd_total_selected_indices
            ]
        if sli_ctrl_component_ser is not None:
            rpd_total_sli_ctrl_values = [
                float(sli_ctrl_component_ser.iloc[i])
                for i in rpd_total_selected_indices
            ]

        cfg = RewardsPerDistanceTotalsConfig(
            out_file=RPD_TOTAL_BARS_IMG_FILE,
            trainings=getattr(opts, "rpd_total_trainings", None),
            skip_first_sync_buckets=_effective_skip_first_sync_buckets_opts_only(
                opts, "rpd_total_skip_first_sync_buckets"
            ),
            keep_first_sync_buckets=_effective_keep_first_sync_buckets_opts_only(
                opts, "rpd_total_keep_first_sync_buckets"
            ),
            subset_label=subset_label,
            ymax=getattr(opts, "rpd_total_ymax", None),
            ci=bool(getattr(opts, "rpd_total_ci", False)),
            ci_conf=float(getattr(opts, "rpd_total_ci_conf", 0.95)),
            show_points=bool(getattr(opts, "rpd_total_show_points", False)),
            metric_palette_family="rpd",
            value_mode=getattr(opts, "rpd_total_value_mode", "exp"),
            validity_policy=getattr(opts, "rpd_pooled_validity", "window"),
            min_rewards=max(
                0,
                int(getattr(opts, "rpd_pooled_min_rewards", 0) or 0),
            ),
            sli_values=rpd_total_sli_values,
            sli_exp_values=rpd_total_sli_exp_values,
            sli_ctrl_values=rpd_total_sli_ctrl_values,
        )

        plotter = RewardsPerDistanceTotalsPlotter(
            vas=vas_for_totals, opts=opts, gls=gls, customizer=customizer, cfg=cfg
        )

        out_npz = getattr(opts, "rpd_total_export", None)
        if do_rpd_total_export:
            plotter.export_npz(str(out_npz))
        if do_rpd_total_plot:
            plotter.plot_bars()

    # ---------------- Wall contacts per reward interval (scalar bars) ----------------
    import_specs = getattr(
        opts, "wall_contacts_per_reward_interval_total_import_npz", None
    )
    if import_specs:
        if getattr(opts, "wall_contacts_per_reward_interval_total_top_sli", False) or (
            getattr(opts, "wall_contacts_per_reward_interval_total_sli_group", None)
            is not None
        ):
            print(
                "[wall_contacts_per_reward_interval_total] WARNING: "
                "SLI subset flags are not applied in cached import mode. "
                "This overlay plots the exported NPZs exactly as saved. "
                "To compare top/bottom learners, export subset-restricted NPZs first "
                "using --wall-contacts-per-reward-interval-total-top-sli or "
                "--wall-contacts-per-reward-interval-total-sli-group during export."
            )

        labels: list[str] = []
        paths: list[str] = []
        for spec in import_specs:
            spec = str(spec)
            if ":" not in spec:
                print(
                    "[wall_contacts_per_reward_interval_total] WARNING: ignoring "
                    "--wall-contacts-per-reward-interval-total-import-npz entry "
                    f"without LABEL:PATH format: {spec!r}"
                )
                continue
            lab, pth = spec.split(":", 1)
            lab = lab.strip()
            pth = pth.strip()
            if not lab or not pth:
                print(
                    "[wall_contacts_per_reward_interval_total] WARNING: ignoring malformed import spec: "
                    f"{spec!r}"
                )
                continue
            labels.append(lab)
            paths.append(pth)

        loaded_exports = []
        loaded_labels: list[str] = []
        if not paths:
            print(
                "[wall_contacts_per_reward_interval_total] WARNING: no valid cached NPZ specs."
            )
        else:
            for lab, pth in zip(labels, paths):
                try:
                    exp = load_scalar_bar_export_npz(lab, pth)
                except Exception as e:
                    print(
                        "[wall_contacts_per_reward_interval_total] WARNING: failed to load cached NPZ "
                        f"({lab!r} at {pth!r}): {e}"
                    )
                    continue
                loaded_exports.append(exp)
                loaded_labels.append(lab)

        if loaded_exports:
            wall_interval_metric = getattr(
                opts,
                "wall_contacts_per_reward_interval_total_metric",
                "mean_contacts",
            )
            if wall_interval_metric == "contactless_fraction":
                ylabel = "Fraction of trajectories without wall contact"
                title = None
            elif wall_interval_metric == "wall_contact_trajectory_length":
                ylabel = "Length of wall-contact trajectories (mm)"
                title = "Wall-contact trajectory length"
            else:
                ylabel = "Mean wall contacts per reward interval"
                title = None
            out_file = getattr(
                opts, "wall_contacts_per_reward_interval_total_import_out", None
            )
            if not out_file:
                out_file = WALL_CONTACTS_PER_REWARD_INTERVAL_TOTAL_BARS_IMG_FILE

            fig = plot_scalar_bar_overlays(
                loaded_exports,
                title=title,
                xlabel="Training",
                ylabel=ylabel,
                ymax=getattr(
                    opts, "wall_contacts_per_reward_interval_total_ymax", None
                ),
                ytick_step=(
                    0.2 if wall_interval_metric == "contactless_fraction" else None
                ),
                stats=bool(
                    getattr(
                        opts, "wall_contacts_per_reward_interval_total_stats", False
                    )
                ),
                stats_alpha=float(
                    getattr(
                        opts,
                        "wall_contacts_per_reward_interval_total_stats_alpha",
                        0.05,
                    )
                    or 0.05
                ),
                stats_paired=bool(
                    getattr(
                        opts,
                        "wall_contacts_per_reward_interval_total_stats_paired",
                        False,
                    )
                ),
                show_points=bool(
                    getattr(
                        opts,
                        "wall_contacts_per_reward_interval_total_show_points",
                        False,
                    )
                ),
                opts=opts,
            )
            writeImage(str(out_file), format=opts.imageFormat)
            plt.close(fig)
            print(
                "[wall_contacts_per_reward_interval_total] wrote overlay "
                f"{str(out_file)}"
            )
            return

    do_wc_total_plot = bool(
        getattr(opts, "wall_contacts_per_reward_interval_total_bars", False)
    )
    do_wc_total_export = bool(
        getattr(opts, "wall_contacts_per_reward_interval_total_export", None)
    )
    do_wc_episode_export = bool(
        getattr(
            opts,
            "wall_contacts_per_reward_interval_total_episodes_csv",
            None,
        )
    )

    if va.circle and (
        do_wc_total_plot or do_wc_total_export or do_wc_episode_export
    ):
        vas_for_totals = vas

        sli_group = getattr(
            opts, "wall_contacts_per_reward_interval_total_sli_group", None
        )
        if sli_group is None and getattr(
            opts, "wall_contacts_per_reward_interval_total_top_sli", False
        ):
            sli_group = "top"

        if sli_group == "top":
            if saved_top is None:
                print(
                    "[wall_contacts_per_reward_interval_total] WARNING: top-SLI restriction requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_totals = [vas[i] for i in saved_top]
                print(
                    "[wall_contacts_per_reward_interval_total] restricting to "
                    f"{len(vas_for_totals)} top-SLI flies"
                )
        elif sli_group == "bottom":
            if saved_bottom is None:
                print(
                    "[wall_contacts_per_reward_interval_total] WARNING: bottom-SLI restriction requested "
                    "but no bottom-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_totals = [vas[i] for i in saved_bottom]
                print(
                    "[wall_contacts_per_reward_interval_total] restricting to "
                    f"{len(vas_for_totals)} bottom-SLI flies"
                )

        subset_label = None
        if sli_group == "top" and saved_top is not None:
            frac = getattr(opts, "top_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to top {100*frac:.1f}% SLI flies"
        elif sli_group == "bottom" and saved_bottom is not None:
            frac = getattr(opts, "bottom_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to bottom {100*frac:.1f}% SLI flies"

        cfg = WallContactsPerRewardIntervalTotalsConfig(
            out_file=WALL_CONTACTS_PER_REWARD_INTERVAL_TOTAL_BARS_IMG_FILE,
            pool_trainings=bool(
                getattr(
                    opts,
                    "wall_contacts_per_reward_interval_total_pool_trainings",
                    False,
                )
            ),
            trainings=getattr(
                opts, "wall_contacts_per_reward_interval_total_trainings", None
            ),
            skip_first_sync_buckets=_effective_skip_first_sync_buckets_opts_only(opts),
            keep_first_sync_buckets=_effective_keep_first_sync_buckets_opts_only(opts),
            subset_label=subset_label,
            ymax=getattr(
                opts, "wall_contacts_per_reward_interval_total_ymax", None
            ),
            ci=bool(getattr(opts, "wall_contacts_per_reward_interval_total_ci", False)),
            ci_conf=float(
                getattr(opts, "wall_contacts_per_reward_interval_total_ci_conf", 0.95)
            ),
            show_points=bool(
                getattr(
                    opts,
                    "wall_contacts_per_reward_interval_total_show_points",
                    False,
                )
            ),
            metric_palette_family="wall_contacts",
            metric=getattr(
                opts,
                "wall_contacts_per_reward_interval_total_metric",
                "mean_contacts",
            ),
        )

        plotter = WallContactsPerRewardIntervalTotalsPlotter(
            vas=vas_for_totals, opts=opts, gls=gls, customizer=customizer, cfg=cfg
        )

        out_npz = getattr(opts, "wall_contacts_per_reward_interval_total_export", None)
        if do_wc_total_export:
            plotter.export_npz(str(out_npz))
        out_episode_csv = getattr(
            opts,
            "wall_contacts_per_reward_interval_total_episodes_csv",
            None,
        )
        if do_wc_episode_export:
            plotter.export_episode_csv(str(out_episode_csv))
        if do_wc_total_plot:
            plotter.plot_bars()

    # ---------------- Between-reward return-leg distance (scalar bars) ----------------
    do_plot = bool(getattr(opts, "btw_rwd_return_leg_dist", False))
    do_export = bool(getattr(opts, "btw_rwd_return_leg_dist_export", None))

    if va.circle and (do_plot or do_export):
        vas_for_plot = vas

        # Optional top-SLI restriction
        if getattr(opts, "btw_rwd_return_leg_dist_top_sli", False):
            if saved_top is None:
                print(
                    "[btw_rwd_return_leg_dist] WARNING: --btw-rwd-return-leg-dist-top-sli requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_plot = [vas[i] for i in saved_top]
                print(
                    f"[btw_rwd_return_leg_dist] restricting to {len(vas_for_plot)} top-SLI flies"
                )

        subset_label = None
        if (
            getattr(opts, "btw_rwd_return_leg_dist_top_sli", False)
            and saved_top is not None
        ):
            frac = getattr(opts, "top_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to top {100*float(frac):.1f}% SLI flies"

        # ---- map return-leg-specific nonwalk flags into the shared names ----
        _sentinel = object()
        name_excl = "btw_rwd_conditioned_exclude_nonwalking_frames"
        name_minf = "btw_rwd_conditioned_min_walk_frames"

        old_excl = getattr(opts, name_excl, _sentinel)
        old_minf = getattr(opts, name_minf, _sentinel)

        try:
            setattr(
                opts,
                name_excl,
                bool(
                    getattr(
                        opts,
                        "btw_rwd_return_leg_dist_exclude_nonwalking_frames",
                        False,
                    )
                ),
            )
            setattr(
                opts,
                name_minf,
                int(getattr(opts, "btw_rwd_return_leg_dist_min_walk_frames", 2) or 2),
            )

            cfg = ReturnLegDistTotalsConfig(
                out_file=BTW_RWD_RETURN_LEG_DIST_BARS_IMG_FILE,
                pool_trainings=bool(
                    getattr(opts, "btw_rwd_return_leg_dist_pool_trainings", False)
                ),
                trainings=getattr(opts, "btw_rwd_return_leg_dist_trainings", None),
                skip_first_sync_buckets=_effective_skip_first_sync_buckets_opts_only(
                    opts, "btw_rwd_return_leg_dist_skip_first_sync_buckets"
                ),
                keep_first_sync_buckets=_effective_keep_first_sync_buckets_opts_only(
                    opts, "btw_rwd_return_leg_dist_keep_first_sync_buckets"
                ),
                subset_label=subset_label,
                ymax=getattr(opts, "btw_rwd_return_leg_dist_ymax", None),
                ci=bool(getattr(opts, "btw_rwd_return_leg_dist_ci", False)),
                ci_conf=float(getattr(opts, "btw_rwd_return_leg_dist_ci_conf", 0.95)),
                show_points=bool(
                    getattr(opts, "btw_rwd_return_leg_dist_show_points", False)
                ),
            )

            plotter = ReturnLegDistTotalsPlotter(
                vas=vas_for_plot, opts=opts, gls=gls, customizer=customizer, cfg=cfg
            )

            out_npz = getattr(opts, "btw_rwd_return_leg_dist_export", None)
            if do_export:
                plotter.export_npz(str(out_npz))
            if do_plot:
                plotter.plot_bars()
        finally:
            if old_excl is _sentinel:
                if hasattr(opts, name_excl):
                    delattr(opts, name_excl)
            else:
                setattr(opts, name_excl, old_excl)

            if old_minf is _sentinel:
                if hasattr(opts, name_minf):
                    delattr(opts, name_minf)
            else:
                setattr(opts, name_minf, old_minf)

    if va.circle and getattr(opts, "btw_rwd_dist_hist", False):
        # Use all flies by default
        vas_for_hist = vas

        sli_group = getattr(opts, "btw_rwd_dist_sli_group", None)

        # Backward compatibility for older top-only flag, if present
        if sli_group is None and getattr(opts, "btw_rwd_dist_top_sli", False):
            sli_group = "top"

        # Optional SLI restriction
        if sli_group == "top":
            if saved_top is None:
                print(
                    "[btw_rwd_dists] WARNING: top-SLI restriction requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_hist = [vas[i] for i in saved_top]
                print(
                    "[btw_rwd_dists] restricting histograms to "
                    f"{len(vas_for_hist)} top-SLI flies"
                )
        elif sli_group == "bottom":
            if saved_bottom is None:
                print(
                    "[btw_rwd_dists] WARNING: bottom-SLI restriction requested "
                    "but no bottom-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_hist = [vas[i] for i in saved_bottom]
                print(
                    "[btw_rwd_dists] restricting histograms to "
                    f"{len(vas_for_hist)} bottom-SLI flies"
                )

        subset_label = None
        if sli_group == "top" and saved_top is not None:
            frac = getattr(opts, "top_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to top {100*float(frac):.1f}% SLI flies"
        elif sli_group == "bottom" and saved_bottom is not None:
            frac = getattr(opts, "bottom_sli_fraction", None)
            if frac is None:
                frac = getattr(opts, "best_worst_fraction", 0.1)
            subset_label = f"Restricted to bottom {100*float(frac):.1f}% SLI flies"

        br_cfg = BetweenRewardDistanceHistogramConfig(
            out_file=DIST_BTWN_REWARDS_IMG_FILE,
            bins=getattr(opts, "btw_rwd_dist_nbins", 30),
            xmax=getattr(opts, "btw_rwd_dist_max", None),
            bin_edges=_parse_float_csv_or_edge_groups_or_none(
                getattr(opts, "btw_rwd_dist_bin_edges", None)
            ),
            normalize=getattr(opts, "btw_rwd_dist_normalize", False),
            pool_trainings=getattr(opts, "btw_rwd_dist_pool_trainings", False),
            skip_first_sync_buckets=skip_eff,
            keep_first_sync_buckets=keep_eff,
            subset_label=subset_label,
            ymax=getattr(opts, "btw_rwd_dist_ymax", None),
            exclude_wall_contact=getattr(
                opts, "btw_rwd_dist_exclude_wall_contact", False
            ),
            per_fly=getattr(opts, "btw_rwd_dist_per_fly", False),
            min_segs_per_fly=int(getattr(opts, "btw_rwd_dist_min_segs_per_fly", 10)),
            ci=getattr(opts, "btw_rwd_dist_ci", False),
            ci_conf=float(getattr(opts, "btw_rwd_dist_ci_conf", 0.95)),
            trainings=getattr(opts, "btw_rwd_dist_trainings", None),
            show_suptitle=getattr(opts, "btw_rwd_hist_suptitle", False),
        )
        br_plotter = BetweenRewardDistanceHistogramPlotter(
            vas=vas_for_hist, opts=opts, gls=gls, customizer=customizer, cfg=br_cfg
        )
        out_npz = getattr(opts, "btw_rwd_dist_export_hist", None)
        if out_npz:
            br_plotter.export_histograms_npz(out_npz)
        br_plotter.plot_histograms()

    if va.circle and getattr(opts, "btw_rwd_norm_dist_hist", False):
        cfg = BetweenRewardNormalizedDistanceHistogramConfig(
            out_file=BTW_RWD_NORM_DIST_HIST_IMG_FILE,
            bins=getattr(opts, "btw_rwd_norm_dist_nbins", 30),
            xmin=getattr(opts, "btw_rwd_norm_dist_min", None),
            xmax=getattr(opts, "btw_rwd_norm_dist_max", None),
            bin_edges=_parse_float_csv_or_edge_groups_or_none(
                getattr(opts, "btw_rwd_norm_dist_bin_edges", None)
            ),
            normalize=True,
            pool_trainings=getattr(opts, "btw_rwd_norm_dist_pool_trainings", False),
            skip_first_sync_buckets=skip_eff,
            keep_first_sync_buckets=keep_eff,
            ymax=getattr(opts, "btw_rwd_norm_dist_ymax", None),
            per_fly=True,
            min_segs_per_fly=int(
                getattr(opts, "btw_rwd_norm_dist_min_segs_per_fly", 10)
            ),
            ci=True,
            ci_conf=float(getattr(opts, "btw_rwd_norm_dist_ci_conf", 0.95)),
            trainings=getattr(opts, "btw_rwd_norm_dist_trainings", None),
            show_suptitle=getattr(opts, "btw_rwd_hist_suptitle", False),
            normalize_by=str(
                getattr(opts, "btw_rwd_norm_dist_norm_by", "mean") or "mean"
            ),
            transform=str(
                getattr(opts, "btw_rwd_norm_dist_transform", "none") or "none"
            ),
            exclude_wall_contact=bool(
                getattr(opts, "btw_rwd_norm_dist_exclude_wall_contact", False)
            ),
            exclude_nonwalking_frames=bool(
                getattr(opts, "btw_rwd_norm_dist_exclude_nonwalking_frames", False)
            ),
            min_walk_frames=int(
                getattr(opts, "btw_rwd_norm_dist_min_walk_frames", 2) or 2
            ),
        )
        plotter = BetweenRewardNormalizedDistanceHistogramPlotter(
            vas=vas, opts=opts, gls=gls, customizer=customizer, cfg=cfg
        )
        out_npz = getattr(opts, "btw_rwd_norm_dist_export_hist", None)
        if out_npz:
            plotter.export_histograms_npz(out_npz)
        plotter.plot_histograms()

    if va.circle and getattr(opts, "btw_rwd_maxdist_hist", False):
        edges = _parse_float_csv_or_edge_groups_or_none(
            getattr(opts, "btw_rwd_maxdist_bin_edges", None)
        )
        if edges is None:
            edges = DEFAULT_MAX_DISTANCE_BIN_EDGES_MM
        cfg = BetweenRewardMaxDistanceHistogramConfig(
            out_file=BTW_RWD_MAXDIST_HIST_IMG_FILE,
            bin_edges=edges,
            normalize=True,
            pool_trainings=getattr(
                opts, "btw_rwd_maxdist_pool_trainings", False
            ),
            skip_first_sync_buckets=skip_eff,
            keep_first_sync_buckets=keep_eff,
            ymax=getattr(opts, "btw_rwd_maxdist_ymax", None),
            per_fly=True,
            min_segs_per_fly=0,
            ci=True,
            trainings=getattr(opts, "btw_rwd_maxdist_trainings", None),
            show_suptitle=getattr(opts, "btw_rwd_hist_suptitle", False),
        )
        plotter = BetweenRewardMaxDistanceHistogramPlotter(
            vas=vas, opts=opts, gls=gls, customizer=customizer, cfg=cfg
        )
        out_npz = getattr(opts, "btw_rwd_maxdist_export_hist", None)
        if out_npz:
            plotter.export_histograms_npz(out_npz)
        plotter.plot_histograms()

    if va.circle and getattr(opts, "btw_rwd_tortuosity_hist", False):
        cfg = BetweenRewardTortuosityHistogramConfig(
            out_file=BTW_RWD_TORTUOSITY_HIST_IMG_FILE,
            bins=getattr(opts, "btw_rwd_tortuosity_nbins", 30),
            xmin=getattr(opts, "btw_rwd_tortuosity_min", None),
            xmax=getattr(opts, "btw_rwd_tortuosity_max", None),
            bin_edges=_parse_float_csv_or_edge_groups_or_none(
                getattr(opts, "btw_rwd_tortuosity_bin_edges", None)
            ),
            normalize=bool(getattr(opts, "btw_rwd_tortuosity_per_fly", False)),
            pool_trainings=getattr(opts, "btw_rwd_tortuosity_pool_trainings", False),
            skip_first_sync_buckets=skip_eff,
            keep_first_sync_buckets=keep_eff,
            ymax=getattr(opts, "btw_rwd_tortuosity_ymax", None),
            per_fly=bool(getattr(opts, "btw_rwd_tortuosity_per_fly", False)),
            min_segs_per_fly=int(
                getattr(opts, "btw_rwd_tortuosity_min_segs_per_fly", 10)
            ),
            ci=bool(getattr(opts, "btw_rwd_tortuosity_ci", False)),
            ci_conf=float(getattr(opts, "btw_rwd_tortuosity_ci_conf", 0.95)),
            trainings=getattr(opts, "btw_rwd_tortuosity_trainings", None),
            show_suptitle=getattr(opts, "btw_rwd_hist_suptitle", False),
            metric_mode=str(
                getattr(opts, "btw_rwd_tortuosity_mode", "path_over_max_radius")
                or "path_over_max_radius"
            ),
            transform=str(
                getattr(opts, "btw_rwd_tortuosity_transform", "none") or "none"
            ),
            exclude_wall_contact=bool(
                getattr(opts, "btw_rwd_tortuosity_exclude_wall_contact", False)
            ),
            exclude_nonwalking_frames=bool(
                getattr(opts, "btw_rwd_tortuosity_exclude_nonwalking_frames", False)
            ),
            exclude_reward_endpoints=bool(
                getattr(opts, "btw_rwd_tortuosity_exclude_reward_endpoints", False)
            ),
            min_walk_frames=int(
                getattr(opts, "btw_rwd_tortuosity_min_walk_frames", 2) or 2
            ),
            min_displacement_mm=float(
                getattr(opts, "btw_rwd_tortuosity_min_displacement_mm", 0.0) or 0.0
            ),
            min_radius_mm=float(
                getattr(opts, "btw_rwd_tortuosity_min_radius_mm", 0.0) or 0.0
            ),
        )
        plotter = BetweenRewardTortuosityHistogramPlotter(
            vas=vas, opts=opts, gls=gls, customizer=customizer, cfg=cfg
        )
        out_npz = getattr(opts, "btw_rwd_tortuosity_export_hist", None)
        if out_npz:
            plotter.export_histograms_npz(out_npz)
        plotter.plot_histograms()

    do_tort_mean_swarm = bool(
        getattr(opts, "btw_rwd_tortuosity_mean_swarm", False)
    )
    do_tort_mean_swarm_export = bool(
        getattr(opts, "btw_rwd_tortuosity_mean_swarm_export", None)
    )
    if va.circle and (do_tort_mean_swarm or do_tort_mean_swarm_export):
        cfg = BetweenRewardTortuosityMeanSwarmConfig(
            out_file=BTW_RWD_TORTUOSITY_MEAN_SWARM_IMG_FILE,
            pool_trainings=False,
            trainings=getattr(opts, "btw_rwd_tortuosity_mean_swarm_trainings", None),
            skip_first_sync_buckets=skip_eff,
            keep_first_sync_buckets=keep_eff,
            ymax=getattr(opts, "btw_rwd_tortuosity_mean_swarm_ymax", None),
            ci=False,
            show_points=True,
            show_suptitle=bool(
                getattr(opts, "btw_rwd_tortuosity_mean_swarm_suptitle", False)
            ),
            metric_mode=str(
                getattr(
                    opts,
                    "btw_rwd_tortuosity_mean_swarm_mode",
                    "path_over_max_radius",
                )
                or "path_over_max_radius"
            ),
            segment_scope=str(
                getattr(opts, "btw_rwd_tortuosity_mean_swarm_scope", "full")
                or "full"
            ),
            exclude_wall_contact=bool(
                getattr(
                    opts,
                    "btw_rwd_tortuosity_mean_swarm_exclude_wall_contact",
                    False,
                )
            ),
            exclude_nonwalking_frames=bool(
                getattr(
                    opts,
                    "btw_rwd_tortuosity_mean_swarm_exclude_nonwalking_frames",
                    False,
                )
            ),
            exclude_reward_endpoints=bool(
                getattr(
                    opts,
                    "btw_rwd_tortuosity_mean_swarm_exclude_reward_endpoints",
                    False,
                )
            ),
            min_walk_frames=int(
                getattr(opts, "btw_rwd_tortuosity_mean_swarm_min_walk_frames", 2)
                or 2
            ),
            min_segments_per_fly=int(
                getattr(
                    opts,
                    "btw_rwd_tortuosity_mean_swarm_min_segments_per_fly",
                    1,
                )
                or 1
            ),
            min_displacement_mm=float(
                getattr(
                    opts,
                    "btw_rwd_tortuosity_mean_swarm_min_displacement_mm",
                    0.0,
                )
                or 0.0
            ),
            min_radius_mm=float(
                getattr(opts, "btw_rwd_tortuosity_mean_swarm_min_radius_mm", 0.0)
                or 0.0
            ),
        )
        plotter = BetweenRewardTortuosityMeanSwarmPlotter(
            vas=vas, opts=opts, gls=gls, customizer=customizer, cfg=cfg
        )
        out_npz = getattr(opts, "btw_rwd_tortuosity_mean_swarm_export", None)
        if do_tort_mean_swarm_export:
            plotter.export_npz(str(out_npz))
        if do_tort_mean_swarm:
            plotter.plot_swarms()

    out_wall_scatter = getattr(opts, "btw_rwd_tortuosity_wall_scatter_export", None)
    if va.circle and out_wall_scatter:
        training_index = int(
            getattr(opts, "btw_rwd_tortuosity_wall_scatter_training", 1) or 1
        ) - 1
        if training_index < 0:
            training_index = 0
        cfg = BetweenRewardTortuosityWallScatterConfig(
            export_npz=str(out_wall_scatter),
            training_index=training_index,
            skip_first_sync_buckets=skip_eff,
            keep_first_sync_buckets=keep_eff,
            metric_mode=str(
                getattr(
                    opts,
                    "btw_rwd_tortuosity_wall_scatter_mode",
                    "path_over_max_radius",
                )
                or "path_over_max_radius"
            ),
            segment_scope=str(
                getattr(opts, "btw_rwd_tortuosity_wall_scatter_scope", "full")
                or "full"
            ),
            exclude_nonwalking_frames=bool(
                getattr(
                    opts,
                    "btw_rwd_tortuosity_wall_scatter_exclude_nonwalking_frames",
                    False,
                )
            ),
            exclude_reward_endpoints=bool(
                getattr(
                    opts,
                    "btw_rwd_tortuosity_wall_scatter_exclude_reward_endpoints",
                    False,
                )
            ),
            min_walk_frames=int(
                getattr(opts, "btw_rwd_tortuosity_wall_scatter_min_walk_frames", 2)
                or 2
            ),
            min_displacement_mm=float(
                getattr(
                    opts,
                    "btw_rwd_tortuosity_wall_scatter_min_displacement_mm",
                    0.0,
                )
                or 0.0
            ),
            min_radius_mm=float(
                getattr(opts, "btw_rwd_tortuosity_wall_scatter_min_radius_mm", 0.0)
                or 0.0
            ),
        )
        exporter = BetweenRewardTortuosityWallScatterExporter(
            vas=vas, opts=opts, gls=gls, cfg=cfg
        )
        exporter.export_npz(str(out_wall_scatter))

    if va.circle and getattr(opts, "btw_rwd_tortuosity_box", False):
        trainings = getattr(opts, "btw_rwd_tortuosity_box_trainings", None)
        if trainings:
            training_index = int(trainings[0]) - 1
        else:
            training_index = 0
        if training_index < 0:
            training_index = 0

        cfg = BetweenRewardTortuosityDistanceBoxConfig(
            out_file=BTW_RWD_TORTUOSITY_BOX_IMG_FILE,
            export_npz=getattr(opts, "btw_rwd_tortuosity_box_export", None),
            training_index=training_index,
            skip_first_sync_buckets=skip_eff,
            keep_first_sync_buckets=keep_eff,
            x_bin_edges_mm=_parse_float_csv_or_edge_groups_or_none(
                getattr(opts, "btw_rwd_tortuosity_box_bin_edges", None)
            ),
            x_min_mm=float(getattr(opts, "btw_rwd_tortuosity_box_min_mm", 3.0)),
            x_max_mm=float(getattr(opts, "btw_rwd_tortuosity_box_max_mm", 50.0)),
            x_bin_width_mm=float(
                getattr(opts, "btw_rwd_tortuosity_box_bin_width_mm", 3.0)
            ),
            exclude_wall_contact=bool(
                getattr(opts, "btw_rwd_tortuosity_box_exclude_wall_contact", False)
            ),
            exclude_nonwalking_frames=bool(
                getattr(
                    opts, "btw_rwd_tortuosity_box_exclude_nonwalking_frames", False
                )
            ),
            exclude_reward_endpoints=bool(
                getattr(opts, "btw_rwd_tortuosity_box_exclude_reward_endpoints", False)
            ),
            min_walk_frames=int(
                getattr(opts, "btw_rwd_tortuosity_box_min_walk_frames", 2) or 2
            ),
            min_radius_mm=float(
                getattr(opts, "btw_rwd_tortuosity_box_min_radius_mm", 0.0) or 0.0
            ),
            min_segments_per_bin=int(
                getattr(opts, "btw_rwd_tortuosity_box_min_segments_per_bin", 1) or 1
            ),
            unit_stat=str(
                getattr(opts, "btw_rwd_tortuosity_box_unit_stat", "median") or "median"
            ),
            segment_level=bool(
                getattr(opts, "btw_rwd_tortuosity_box_segment_level", False)
            ),
            showfliers=bool(getattr(opts, "btw_rwd_tortuosity_box_showfliers", False)),
            ymax=getattr(opts, "btw_rwd_tortuosity_box_ymax", None),
            show_plot=not bool(getattr(opts, "btw_rwd_tortuosity_box_no_plot", False)),
            segments_tsv=getattr(opts, "btw_rwd_tortuosity_box_segments_tsv", None),
            segments_plot_dir=getattr(
                opts, "btw_rwd_tortuosity_box_segments_plot_dir", None
            ),
            segments_top_k=int(
                getattr(opts, "btw_rwd_tortuosity_box_segments_top_k", 3) or 0
            ),
            segments_median_k=int(
                getattr(opts, "btw_rwd_tortuosity_box_segments_median_k", 3) or 0
            ),
            segments_random_k=int(
                getattr(opts, "btw_rwd_tortuosity_box_segments_random_k", 3) or 0
            ),
            segments_seed=int(
                getattr(opts, "btw_rwd_tortuosity_box_segments_seed", 0) or 0
            ),
            segments_plot_zoom=bool(
                getattr(opts, "btw_rwd_tortuosity_box_segments_plot_zoom", False)
            ),
            segments_plot_zoom_radius_mm=getattr(
                opts, "btw_rwd_tortuosity_box_segments_plot_zoom_radius_mm", None
            ),
            segments_plot_pad=int(
                getattr(opts, "btw_rwd_tortuosity_box_segments_plot_pad", 5) or 5
            ),
        )
        plotter = BetweenRewardTortuosityDistanceBoxPlotter(
            vas=vas, opts=opts, gls=gls, customizer=customizer, cfg=cfg
        )
        out_npz = getattr(opts, "btw_rwd_tortuosity_box_export", None)
        if out_npz:
            plotter.export_npz(str(out_npz))
        if cfg.segments_tsv:
            plotter.write_sampled_segments_tsv(str(cfg.segments_tsv))
        if cfg.segments_plot_dir:
            plotter.plot_sampled_segments(str(cfg.segments_plot_dir))
        if cfg.show_plot:
            plotter.plot_boxplot()

    if getattr(opts, "btw_rwd_com_mag_hist", False) and any(
        getattr(v, "circle", None) for v in vas
    ):
        vas_for_hist = vas

        if getattr(opts, "btw_rwd_com_mag_top_sli", False):
            if saved_top is None:
                print(
                    "[btw_rwd_com_mag] WARNING: --btw-rwd-com-mag-top-sli requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_hist = [vas[i] for i in saved_top]
                print(
                    "[btw_rwd_com_mag] restricting histograms to "
                    f"{len(vas_for_hist)} top-SLI flies"
                )

        subset_label = None
        if getattr(opts, "btw_rwd_com_mag_top_sli", False) and saved_top is not None:
            frac = float(getattr(opts, "best_worst_fraction", 0.1))
            subset_label = f"Restricted to top {100*frac:.1f}% SLI flies"

        cfg = BetweenRewardCOMMagHistogramConfig(
            out_file=BTW_RWD_COM_MAG_HIST_IMG_FILE,
            bins=getattr(opts, "btw_rwd_com_mag_nbins", 30),
            xmax=getattr(opts, "btw_rwd_com_mag_max", None),
            bin_edges=_parse_float_csv_or_edge_groups_or_none(
                getattr(opts, "btw_rwd_com_mag_bin_edges", None)
            ),
            normalize=getattr(opts, "btw_rwd_com_mag_normalize", False),
            pool_trainings=getattr(opts, "btw_rwd_com_mag_pool_trainings", False),
            skip_first_sync_buckets=skip_eff,
            keep_first_sync_buckets=keep_eff,
            subset_label=subset_label,
            ymax=getattr(opts, "btw_rwd_com_mag_ymax", None),
            per_fly=getattr(opts, "btw_rwd_com_mag_per_fly", False),
            min_segs_per_fly=int(getattr(opts, "btw_rwd_com_mag_min_segs_per_fly", 10)),
            ci=getattr(opts, "btw_rwd_com_mag_ci", False),
            ci_conf=float(getattr(opts, "btw_rwd_com_mag_ci_conf", 0.95)),
            trainings=getattr(opts, "btw_rwd_com_mag_trainings", None),
            show_suptitle=getattr(opts, "btw_rwd_hist_suptitle", False),
        )
        plotter = BetweenRewardCOMMagHistogramPlotter(
            vas=vas_for_hist, opts=opts, gls=gls, customizer=customizer, cfg=cfg
        )
        out_npz = getattr(opts, "btw_rwd_com_mag_export_hist", None)
        if out_npz:
            plotter.export_histograms_npz(out_npz)
        plotter.plot_histograms()

    # ---------------- Wall-contact PMF per sync bucket/reward interval ----------------
    # --- Export NPZ (per reward interval) ---
    out_path = getattr(opts, "export_wall_contacts_per_reward_interval_npz", None)
    if out_path:
        payloads = []
        for va in vas:
            p = getattr(va, "wall_contacts_per_reward_interval_payload", None)
            if p is not None:
                payloads.append(p)
        if payloads:
            save_wall_contacts_per_reward_interval_npz(str(out_path), payloads)
        else:
            print(
                "[wall_contacts_export] WARNING: no per-reward-interval payloads found"
            )

    # --- Export NPZ (per sync bucket) ---
    out_npz = getattr(opts, "export_wall_contacts_per_sync_bkt_npz", None)
    if out_npz:
        payloads = []
        for va in vas:
            p = getattr(va, "wall_contacts_per_sync_bkt_payload", None)
            if p is not None:
                payloads.append(p)

        if not payloads:
            print(
                "[wall_contacts_export] WARNING: no payloads collected; not writing NPZ"
            )
        else:
            save_wall_contacts_per_sync_bkt_npz(str(out_npz), payloads)
            print(f"[wall_contacts_export] wrote combined NPZ: {out_npz}")

    # --- Plot from cached NPZ ---
    import_specs = getattr(opts, "wall_contacts_pmf_import_npz", None)
    if import_specs:
        from src.plotting.wall_contacts_pmf import (
            WallContactsPMFResult,
            plot_wall_contacts_pmf_overlay,
        )

        labels: list[str] = []
        paths: list[str] = []
        for spec in import_specs:
            spec = str(spec)
            if ":" not in spec:
                print(
                    "[wall_contacts_pmf] WARNING: ignoring --wall-contacts-pmf-import-npz entry "
                    f"without LABEL:PATH format: {spec!r}"
                )
                continue
            lab, pth = spec.split(":", 1)
            lab = lab.strip()
            pth = pth.strip()
            if not lab or not pth:
                print(
                    "[wall_contacts_pmf] WARNING: ignoring malformed import spec: "
                    f"{spec!r}"
                )
                continue
            labels.append(lab)
            paths.append(pth)

        loaded_results: list[WallContactsPMFResult] = []
        loaded_labels: list[str] = []
        if not paths:
            print("[wall_contacts_pmf] WARNING: no valid cached NPZ specs.")
        else:
            for lab, pth in zip(labels, paths):
                try:
                    res = WallContactsPMFResult.load_npz(pth)
                except Exception as e:
                    print(
                        "[wall_contacts_pmf] WARNING: failed to load cached NPZ "
                        f"({lab!r} at {pth!r}): {e}"
                    )
                    continue
                loaded_results.append(res)
                loaded_labels.append(lab)

        if loaded_results:
            out_file = getattr(opts, "wall_contacts_pmf_import_out", None)
            if not out_file:
                out_file = "wall_contacts_pmf"  # extension added by plotter if absent

            edges = getattr(opts, "wall_contacts_pmf_bin_edges", None)
            if (
                edges is not None
                and isinstance(edges, tuple)
                and edges
                and isinstance(edges[0], tuple)
            ):
                raise ValueError(
                    "--wall-contacts-pmf-bin-edges does not support grouped edges (no '|')."
                )

            plot_wall_contacts_pmf_overlay(
                results=loaded_results,
                labels=loaded_labels,
                out_file=str(out_file),
                opts=opts,
                customizer=customizer,
                log_tag="wall_contacts_pmf",
            )
            return

    # --- Between-reward hexbin density (max distance versus distance traveled) ---
    if getattr(opts, "btw_rwd_hexbin", False):
        t_sel = int(opts.btw_rwd_hexbin_training)
        if t_sel < 1:
            raise ValueError("--btw-rwd-hexbin-training must be >= 1")
        training_index = t_sel - 1
        cfg = BetweenRewardHexbinConfig(
            training_index=training_index,
            skip_first_sync_buckets=_effective_skip_first_sync_buckets_opts_only(opts),
            use_reward_exclusion_mask=bool(
                opts.btw_rwd_hexbin_use_reward_exclusion_mask
            ),
            x_mode=str(opts.btw_rwd_hexbin_x_mode),
            log1p_x=bool(opts.btw_rwd_hexbin_log1p_x),
            log1p_y=bool(opts.btw_rwd_hexbin_log1p_y),
            hex=HexBinGridSpec(
                gridside=int(opts.btw_rwd_hexbin_gridside),
                mincnt=int(opts.btw_rwd_hexbin_mincnt),
            ),
        )

        out_png = opts.btw_rwd_hexbin_out
        out_npz = opts.btw_rwd_hexbin_npz

        run_between_reward_hexbin_density(
            vas,
            cfg=cfg,
            opts=opts,
            out_npz=out_npz,
            out_png=out_png,
            customizer=customizer,
            keep_per_unit=bool(opts.btw_rwd_hexbin_keep_per_unit),
            normalize_per_fly=bool(opts.btw_rwd_hexbin_normalize_per_fly),
            title=opts.btw_rwd_hexbin_title,
            xlabel=opts.btw_rwd_hexbin_xlabel,
            ylabel=opts.btw_rwd_hexbin_ylabel,
            cbar_max=opts.btw_rwd_hexbin_cbar_max,
        )

    # ---------------- Dmax vs distance-traveled (distance-traveled-binned) ----------------
    if getattr(opts, "btw_rwd_conditioned_dmax_vs_disttrav", False) and any(
        getattr(v, "circle", None) for v in vas
    ):
        did_import_overlay = False

        import_specs = getattr(
            opts, "btw_rwd_conditioned_dmax_vs_disttrav_import_npz", None
        )
        if import_specs:
            labels: list[str] = []
            paths: list[str] = []
            for spec in import_specs:
                spec = str(spec)
                if ":" not in spec:
                    print(
                        "[btw_rwd_dmax_vs_disttrav] WARNING: ignoring import spec without LABEL:PATH format: "
                        f"{spec!r}"
                    )
                    continue
                lab, pth = spec.split(":", 1)
                lab = lab.strip()
                pth = pth.strip()
                if not lab or not pth:
                    print(
                        "[btw_rwd_dmax_vs_disttrav] WARNING: ignoring malformed import spec: "
                        f"{spec!r}"
                    )
                    continue
                labels.append(lab)
                paths.append(pth)

            loaded_results: list[BetweenRewardConditionedMaxDistVsDistTravResult] = []
            loaded_labels: list[str] = []
            for lab, pth in zip(labels, paths):
                try:
                    res = BetweenRewardConditionedMaxDistVsDistTravResult.load_npz(pth)
                except Exception as e:
                    print(
                        "[btw_rwd_dmax_vs_disttrav] WARNING: failed to load cached NPZ "
                        f"({lab!r} at {pth!r}): {e}"
                    )
                    continue
                loaded_results.append(res)
                loaded_labels.append(lab)

            if loaded_results:
                out_file = getattr(
                    opts, "btw_rwd_conditioned_dmax_vs_disttrav_import_out", None
                )
                if not out_file:
                    out_file = "imgs/between_reward_dmax_vs_disttrav_overlay.png"

                plot_btw_rwd_conditioned_dmax_vs_disttrav_overlay(
                    results=loaded_results,
                    labels=loaded_labels,
                    out_file=str(out_file),
                    opts=opts,
                    customizer=customizer,
                    log_tag="btw_rwd_dmax_vs_disttrav",
                    do_stats=bool(
                        getattr(
                            opts, "btw_rwd_conditioned_dmax_vs_disttrav_stats", False
                        )
                    ),
                    stats_alpha=float(
                        getattr(
                            opts,
                            "btw_rwd_conditioned_dmax_vs_disttrav_stats_alpha",
                            0.05,
                        )
                        or 0.05
                    ),
                )
                did_import_overlay = True

        if not did_import_overlay:
            # Training index (user is 1-based; internal is 0-based)
            trn_1based = int(
                getattr(opts, "btw_rwd_conditioned_dmax_vs_disttrav_trn", 2)
            )
            if trn_1based < 1:
                raise ValueError(
                    "--btw-rwd-conditioned-dmax-vs-disttrav-trn must be >= 1"
                )
            t_idx = trn_1based - 1

            cfg = BetweenRewardConditionedMaxDistVsDistTravConfig(
                out_file="imgs/between_reward_dmax_vs_disttrav.png",
                training_index=int(t_idx),
                skip_first_sync_buckets=_effective_skip_first_sync_buckets_opts_only(
                    opts,
                ),
                use_reward_exclusion_mask=bool(
                    getattr(
                        opts,
                        "btw_rwd_conditioned_dmax_vs_disttrav_use_reward_exclusion_mask",
                        False,
                    )
                ),
                exclude_wall_contact=bool(
                    getattr(
                        opts,
                        "btw_rwd_conditioned_dmax_vs_disttrav_exclude_wall_contact",
                        False,
                    )
                ),
                exclude_nonwalking_frames=bool(
                    getattr(
                        opts,
                        "btw_rwd_conditioned_dmax_vs_disttrav_exclude_nonwalking_frames",
                        False,
                    )
                ),
                min_walk_frames=int(
                    getattr(
                        opts, "btw_rwd_conditioned_dmax_vs_disttrav_min_walk_frames", 2
                    )
                    or 2
                ),
                per_segment_min_meddist_mm=float(
                    getattr(
                        opts, "btw_rwd_conditioned_dmax_vs_disttrav_min_meddist_mm", 0.0
                    )
                ),
                x_mode=str(
                    getattr(
                        opts, "btw_rwd_conditioned_dmax_vs_disttrav_x_mode", "Ltotal"
                    )
                ),
                x_bin_width_mm=float(
                    getattr(opts, "btw_rwd_conditioned_dmax_vs_disttrav_xbin", 50.0)
                ),
                x_bin_width_log=float(
                    getattr(opts, "btw_rwd_conditioned_dmax_vs_disttrav_xbin_log", 1.0)
                ),
                x_min_mm=float(
                    getattr(opts, "btw_rwd_conditioned_dmax_vs_disttrav_xmin", 0.0)
                ),
                x_max_mm=float(
                    getattr(opts, "btw_rwd_conditioned_dmax_vs_disttrav_xmax", 1600.0)
                ),
                y_max_mm=getattr(
                    opts, "btw_rwd_conditioned_dmax_vs_disttrav_ycap_mm", None
                ),
                log1p_x=bool(
                    getattr(opts, "btw_rwd_conditioned_dmax_vs_disttrav_log1p_x", False)
                ),
                log1p_y=bool(
                    getattr(opts, "btw_rwd_conditioned_dmax_vs_disttrav_log1p_y", False)
                ),
                ci_conf=float(
                    getattr(opts, "btw_rwd_conditioned_dmax_vs_disttrav_ci_conf", 0.95)
                ),
                ymax=getattr(opts, "btw_rwd_conditioned_dmax_vs_disttrav_ymax", None),
            )

            plotter = BetweenRewardConditionedMaxDistVsDistTravPlotter(
                vas=vas, opts=opts, gls=gls, customizer=customizer, cfg=cfg
            )
            plotter.plot()

            # Optional: export cached NPZ
            exp_path = getattr(
                opts, "btw_rwd_conditioned_dmax_vs_disttrav_export_npz", None
            )
            if exp_path:
                try:
                    res = plotter.compute_result()
                    res.save_npz(str(exp_path))
                    print(
                        f"[btw_rwd_dmax_vs_disttrav] wrote cached NPZ: {str(exp_path)}"
                    )
                except Exception as e:
                    print(
                        "[btw_rwd_dmax_vs_disttrav] WARNING: failed to export cached NPZ "
                        f"to {str(exp_path)!r}: {e}"
                    )

    # ---------------- Distance-binned between-reward distance traveled ----------------
    if getattr(opts, "btw_rwd_conditioned_disttrav", False) and any(
        getattr(v, "circle", None) for v in vas
    ):
        did_import_overlay = False

        import_specs = getattr(opts, "btw_rwd_conditioned_disttrav_import_npz", None)
        if import_specs:
            labels: list[str] = []
            paths: list[str] = []
            for spec in import_specs:
                spec = str(spec)
                if ":" not in spec:
                    print(
                        "[btw_rwd_dist_binned_disttrav] WARNING: ignoring --btw-rwd-conditioned-disttrav-import-npz "
                        f"entry without LABEL:PATH format: {spec!r}"
                    )
                    continue
                lab, pth = spec.split(":", 1)
                lab = lab.strip()
                pth = pth.strip()
                if not lab or not pth:
                    print(
                        "[btw_rwd_dist_binned_disttrav] WARNING: ignoring malformed import spec: "
                        f"{spec!r}"
                    )
                    continue
                labels.append(lab)
                paths.append(pth)

            loaded_results: list[BetweenRewardConditionedDistTravResult] = []
            loaded_labels: list[str] = []
            if not paths:
                print(
                    "[btw_rwd_dist_binned_disttrav] WARNING: no valid cached NPZ specs; falling back to computation."
                )
            else:
                for lab, pth in zip(labels, paths):
                    try:
                        res = BetweenRewardConditionedDistTravResult.load_npz(pth)
                    except Exception as e:
                        print(
                            "[btw_rwd_dist_binned_disttrav] WARNING: failed to load cached NPZ "
                            f"({lab!r} at {pth!r}): {e}"
                        )
                        continue
                    loaded_results.append(res)
                    loaded_labels.append(lab)
            if loaded_results:
                out_file = getattr(
                    opts, "btw_rwd_conditioned_disttrav_import_out", None
                )
                if not out_file:
                    out_file = BTW_RWD_DIST_BINNED_DISTTRAV_IMG_FILE
                plot_btw_rwd_conditioned_disttrav_overlay(
                    results=loaded_results,
                    labels=loaded_labels,
                    out_file=str(out_file),
                    opts=opts,
                    customizer=customizer,
                    log_tag="btw_rwd_dist_binned_disttrav",
                )
                did_import_overlay = True

        if not did_import_overlay:
            _sentinel = object()
            name_excl = "btw_rwd_conditioned_exclude_nonwalking_frames"
            name_minf = "btw_rwd_conditioned_min_walk_frames"

            old_excl = getattr(opts, name_excl, _sentinel)
            old_minf = getattr(opts, name_minf, _sentinel)

            # map disttrav-specific flags into the generic names used by shared utilities
            try:
                setattr(
                    opts,
                    name_excl,
                    bool(
                        getattr(
                            opts,
                            "btw_rwd_conditioned_disttrav_exclude_nonwalking_frames",
                            False,
                        )
                    ),
                )
                setattr(
                    opts,
                    name_minf,
                    int(
                        getattr(opts, "btw_rwd_conditioned_disttrav_min_walk_frames", 2)
                        or 2
                    ),
                )

                vas_for_plot = vas

                sli_group = getattr(
                    opts, "btw_rwd_conditioned_disttrav_sli_group", None
                )

                # Backward compatibility for older top-only flag
                if sli_group is None and getattr(
                    opts, "btw_rwd_conditioned_disttrav_top_sli", False
                ):
                    sli_group = "top"

                if sli_group == "top":
                    if saved_top is None:
                        print(
                            "[btw_rwd_dist_binned_disttrav] WARNING: top-SLI restriction requested "
                            "but no top-SLI group is available; falling back to all flies."
                        )
                    else:
                        vas_for_plot = [vas[i] for i in saved_top]
                        print(
                            "[btw_rwd_dist_binned_disttrav] restricting distance-traveled analysis to "
                            f"{len(vas_for_plot)} top-SLI flies"
                        )
                elif sli_group == "bottom":
                    if saved_bottom is None:
                        print(
                            "[btw_rwd_dist_binned_disttrav] WARNING: bottom-SLI restriction requested "
                            "but no bottom-SLI group is available; falling back to all flies."
                        )
                    else:
                        vas_for_plot = [vas[i] for i in saved_bottom]
                        print(
                            "[btw_rwd_dist_binned_disttrav] restricting distance-traveled analysis to "
                            f"{len(vas_for_plot)} bottom-SLI flies"
                        )

                subset_label = None
                if sli_group == "top" and saved_top is not None:
                    frac = getattr(opts, "top_sli_fraction", None)
                    if frac is None:
                        frac = getattr(opts, "best_worst_fraction", 0.1)
                    subset_label = f"Restricted to top {100*float(frac):.1f}% SLI flies"
                elif sli_group == "bottom" and saved_bottom is not None:
                    frac = getattr(opts, "bottom_sli_fraction", None)
                    if frac is None:
                        frac = getattr(opts, "best_worst_fraction", 0.1)
                    subset_label = (
                        f"Restricted to bottom {100*float(frac):.1f}% SLI flies"
                    )

                # Training index (user is 1-based; internal is 0-based)
                trn_1based = int(getattr(opts, "btw_rwd_conditioned_disttrav_trn", 2))
                t_idx = max(0, trn_1based - 1)

                cfg = BetweenRewardConditionedDistTravConfig(
                    out_file=BTW_RWD_DIST_BINNED_DISTTRAV_IMG_FILE,
                    training_index=t_idx,
                    skip_first_sync_buckets=_effective_skip_first_sync_buckets_opts_only(
                        opts, "btw_rwd_conditioned_disttrav_skip_first_sync_buckets"
                    ),
                    keep_first_sync_buckets=_effective_keep_first_sync_buckets_opts_only(
                        opts, "btw_rwd_conditioned_disttrav_keep_first_sync_buckets"
                    ),
                    use_reward_exclusion_mask=bool(
                        getattr(
                            opts,
                            "btw_rwd_conditioned_disttrav_use_reward_exclusion_mask",
                            False,
                        )
                    ),
                    x_bin_width_mm=float(
                        getattr(opts, "btw_rwd_conditioned_disttrav_xbin", 2.0)
                    ),
                    x_min_mm=float(
                        getattr(opts, "btw_rwd_conditioned_disttrav_xmin", 0.0)
                    ),
                    x_max_mm=float(
                        getattr(opts, "btw_rwd_conditioned_disttrav_xmax", 20.0)
                    ),
                    x_bin_edges_mm=_parse_float_csv_or_edge_groups_or_none(
                        getattr(
                            opts,
                            "btw_rwd_conditioned_disttrav_bin_edges",
                            None,
                        )
                    ),
                    ci_conf=float(
                        getattr(opts, "btw_rwd_conditioned_disttrav_ci_conf", 0.95)
                    ),
                    ymax=getattr(opts, "btw_rwd_conditioned_disttrav_ymax", None),
                    subset_label=subset_label,
                )

                plotter = BetweenRewardConditionedDistTravPlotter(
                    vas=vas_for_plot, opts=opts, gls=gls, customizer=customizer, cfg=cfg
                )
                plotter.plot()

                # Optional: export cached NPZ
                exp_path = getattr(
                    opts, "btw_rwd_conditioned_disttrav_export_npz", None
                )
                if exp_path:
                    try:
                        res = plotter.compute_result()
                        res.save_npz(str(exp_path))
                        print(
                            f"[btw_rwd_dist_binned_disttrav] wrote cached NPZ: {str(exp_path)}"
                        )
                    except Exception as e:
                        print(
                            "[btw_rwd_dist_binned_disttrav] WARNING: failed to export cached NPZ "
                            f"to {str(exp_path)!r}: {e}"
                        )

            finally:
                if old_excl is _sentinel:
                    if hasattr(opts, name_excl):
                        delattr(opts, name_excl)
                else:
                    setattr(opts, name_excl, old_excl)

                if old_minf is _sentinel:
                    if hasattr(opts, name_minf):
                        delattr(opts, name_minf)
                else:
                    setattr(opts, name_minf, old_minf)

    # ---------------- Distance-binned between-reward COM ----------------
    if getattr(opts, "btw_rwd_conditioned_com", False) and any(
        getattr(v, "circle", None) for v in vas
    ):
        # If user provided cached results, plot overlay and skip computation.
        import_specs = getattr(opts, "btw_rwd_conditioned_com_import_npz", None)
        if import_specs:
            labels: list[str] = []
            paths: list[str] = []
            for spec in import_specs:
                spec = str(spec)
                if ":" not in spec:
                    print(
                        "[btw_rwd_dist_binned_com] WARNING: ignoring --btw-rwd-conditioned-com-import-npz "
                        f"entry without LABEL:PATH format: {spec!r}"
                    )
                    continue
                lab, pth = spec.split(":", 1)
                lab = lab.strip()
                pth = pth.strip()
                if not lab or not pth:
                    print(
                        "[btw_rwd_dist_binned_com] WARNING: ignoring malformed import spec: "
                        f"{spec!r}"
                    )
                    continue
                labels.append(lab)
                paths.append(pth)

            loaded_results: list[BetweenRewardConditionedCOMResult] = []
            loaded_labels: list[str] = []
            if not paths:
                print(
                    "[btw_rwd_dist_binned_com] WARNING: no valid cached NPZ specs; falling back to computation."
                )
            else:
                for lab, pth in zip(labels, paths):
                    try:
                        res = BetweenRewardConditionedCOMResult.load_npz(pth)
                    except Exception as e:
                        print(
                            "[btw_rwd_dist_binned_com] WARNING: failed to load cached NPZ "
                            f"({lab!r} at {pth!r}): {e}"
                        )
                        continue
                    loaded_results.append(res)
                    loaded_labels.append(lab)

            if loaded_results:
                out_file = getattr(opts, "btw_rwd_conditioned_com_import_out", None)
                if not out_file:
                    out_file = BTW_RWD_DIST_BINNED_COM_IMG_FILE
                plot_btw_rwd_conditioned_com_overlay(
                    results=loaded_results,
                    labels=loaded_labels,
                    out_file=str(out_file),
                    opts=opts,
                    customizer=customizer,
                    log_tag="btw_rwd_dist_binned_com",
                )
                return

        vas_for_plot = vas

        # Optional: mirror the "top SLI" restriction behavior used by other plotters.
        if getattr(opts, "btw_rwd_conditioned_com_top_sli", False):
            if saved_top is None:
                print(
                    "[btw_rwd_dist_binned_com] WARNING: --btw-rwd-conditioned-com-top-sli requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_plot = [vas[i] for i in saved_top]
                print(
                    "[btw_rwd_dist_binned_com] restricting distance-binned COM to "
                    f"{len(vas_for_plot)} top-SLI flies"
                )

        subset_label = None
        if (
            getattr(opts, "btw_rwd_conditioned_com_top_sli", False)
            and saved_top is not None
        ):
            frac = float(getattr(opts, "best_worst_fraction", 0.1))
            subset_label = f"Restricted to top {100*frac:.1f}% SLI flies"

        # Training index (user is 1-based; internal is 0-based)
        trn_1based = int(getattr(opts, "btw_rwd_conditioned_com_trn", 2))
        t_idx = max(0, trn_1based - 1)

        cfg = BetweenRewardConditionedCOMConfig(
            out_file=BTW_RWD_DIST_BINNED_COM_IMG_FILE,
            training_index=t_idx,
            skip_first_sync_buckets=_effective_skip_first_sync_buckets_opts_only(
                opts, "btw_rwd_conditioned_com_skip_first_sync_buckets"
            ),
            use_reward_exclusion_mask=bool(
                getattr(
                    opts, "btw_rwd_conditioned_com_use_reward_exclusion_mask", False
                )
            ),
            cond_stat=str(getattr(opts, "btw_rwd_conditioned_com_cond", "median")),
            x_bin_width_mm=float(getattr(opts, "btw_rwd_conditioned_com_xbin", 2.0)),
            x_min_mm=float(getattr(opts, "btw_rwd_conditioned_com_xmin", 0.0)),
            x_max_mm=float(getattr(opts, "btw_rwd_conditioned_com_xmax", 20.0)),
            ci_conf=float(getattr(opts, "btw_rwd_conditioned_com_ci_conf", 0.95)),
            ymax=getattr(opts, "btw_rwd_conditioned_com_ymax", None),
            subset_label=subset_label,
        )
        plotter = BetweenRewardConditionedCOMPlotter(
            vas=vas_for_plot, opts=opts, gls=gls, customizer=customizer, cfg=cfg
        )
        plotter.plot()

        # Optional: export cached NPZ
        exp_path = getattr(opts, "btw_rwd_conditioned_com_export_npz", None)
        if exp_path:
            try:
                res = plotter.compute_result()
                res.save_npz(str(exp_path))
                print(f"[btw_rwd_dist_binned_com] wrote cached NPZ: {str(exp_path)}")
            except Exception as e:
                print(
                    "[btw_rwd_dist_binned_com] WARNING: failed to export cached NPZ "
                    f"to {str(exp_path)!r}: {e}"
                )
    if getattr(opts, "btw_rwd_polar", False) and any(
        getattr(v, "circle", None) for v in vas
    ):
        vas_for_polar = vas

        if getattr(opts, "btw_rwd_polar_top_sli", False):
            if saved_top is None:
                print(
                    "[btw_rwd_polar] WARNING: --btw-rwd-polar-top-sli requested "
                    "but no top-SLI group is available; falling back to all flies."
                )
            else:
                vas_for_polar = [vas[i] for i in saved_top]
                print(
                    "[btw_rwd_polar] restricting polar plot to "
                    f"{len(vas_for_polar)} top-SLI flies"
                )

        top_sli = bool(
            getattr(opts, "btw_rwd_polar_top_sli", False) and saved_top is not None
        )
        pool_trn = bool(getattr(opts, "btw_rwd_polar_pool_trainings", False))

        subset_label = None
        if top_sli:
            frac = float(getattr(opts, "best_worst_fraction", 0.1))
            subset_label = f"Restricted to top {100*frac:.1f}% SLI flies"

        do_both = bool(getattr(opts, "btw_rwd_polar_both", False))
        do_2d = bool(getattr(opts, "btw_rwd_polar_2d", False))

        mode = "both" if do_both else ("theta_r" if do_2d else "theta")

        def _btw_rwd_polar_outfile(*, top_sli: bool, pool_trainings: bool) -> str:
            base, ext = os.path.splitext(
                BTW_RWD_POLAR_IMG_FILE
            )  # "imgs/btw_rwd_polar", ".png"
            tag = "top_sli" if top_sli else "all"
            pool_tag = "__pooled_trn" if pool_trainings else ""
            return f"{base}__{tag}{pool_tag}{ext}"

        polar_cfg = BetweenRewardPolarOccupancyConfig(
            out_file=_btw_rwd_polar_outfile(top_sli=top_sli, pool_trainings=pool_trn),
            bins=int(getattr(opts, "btw_rwd_polar_bins", 36)),
            normalize=True,
            pool_trainings=pool_trn,
            aggregate=str(
                getattr(opts, "btw_rwd_polar_aggregate", "frames") or "frames"
            ),
            min_frames_per_fly=int(
                getattr(opts, "btw_rwd_polar_min_frames_per_fly", 0) or 0
            ),
            subset_label=subset_label,
            flip_y=not getattr(opts, "btw_rwd_polar_no_flip_y", False),
            rmax=getattr(opts, "btw_rwd_polar_rmax", None),
            # --- 2D theta x r mode (plumbing) ---
            mode=mode,
            r_bins=int(getattr(opts, "btw_rwd_polar_r_bins", 12)),
            r_max=getattr(opts, "btw_rwd_polar_r_max", None),
            theta_r_normalize=str(
                getattr(opts, "btw_rwd_polar_2d_normalize", "global")
            ),
            theta_r_vmax=getattr(opts, "btw_rwd_polar_2d_vmax", None),
            per_fly=bool(getattr(opts, "btw_rwd_polar_per_fly", False)),
            per_fly_out_dir=str(
                getattr(
                    opts, "btw_rwd_polar_per_fly_out_dir", "imgs/btw_rwd_polar_per_fly"
                )
            ),
            max_per_fly_plots=getattr(opts, "btw_rwd_polar_per_fly_max", None),
            only_walking=bool(getattr(opts, "btw_rwd_polar_only_walking", False)),
            exclude_wall_contact=bool(
                getattr(opts, "btw_rwd_polar_exclude_wall_contact", False)
            ),
            debug=bool(getattr(opts, "btw_rwd_polar_debug", False)),
            debug_out_tsv=getattr(opts, "btw_rwd_polar_debug_out", None),
            debug_max_rows=int(getattr(opts, "btw_rwd_polar_debug_max_rows", 20000)),
            debug_stride=int(getattr(opts, "btw_rwd_polar_debug_stride", 1)),
            debug_per_fly=bool(getattr(opts, "btw_rwd_polar_debug_per_fly", False)),
            debug_per_fly_out_dir=str(
                getattr(
                    opts,
                    "btw_rwd_polar_debug_per_fly_out_dir",
                    "imgs/btw_rwd_polar_debug_per_fly",
                )
            ),
            debug_sample_mode=str(
                getattr(opts, "btw_rwd_polar_debug_sample_mode", "first")
            ),
            debug_num_windows=int(getattr(opts, "btw_rwd_polar_debug_num_windows", 50)),
            debug_window_len=int(getattr(opts, "btw_rwd_polar_debug_window_len", 50)),
            debug_seed=int(getattr(opts, "btw_rwd_polar_debug_seed", 0)),
            seg_majority_out_tsv=getattr(opts, "btw_rwd_polar_seg_majority_out", None),
        )
        polar_plotter = BetweenRewardPolarOccupancyPlotter(
            vas=vas_for_polar, opts=opts, gls=gls, customizer=customizer, cfg=polar_cfg
        )
        polar_plotter.plot()


def frmStat(n):
    return "{:.3f}".format(n) if isinstance(n, (float, np.floating)) else str(n)


MIXED_CONTROL_CONDITIONS_FILE = "__mixed_control_conditions.tsv"


def _depth_one_len(values):
    try:
        return len(values)
    except TypeError:
        return None


def _video_analysis_label(va):
    parts = [util.basename(va.fn)]
    if va.f is not None:
        parts.append(f"fly={va.f}")
    if hasattr(va, "gidx"):
        parts.append(f"group={va.gidx}")
    return " ".join(parts)


def _write_mixed_control_conditions_record(vas, depth_lens, tp, calc, out_fn):
    with open(out_fn, "w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(
            [
                "condition",
                "video",
                "fly_arg",
                "group_index",
                "n_flies",
                "depth_one_length",
                "analysis_type",
                "calculated",
            ]
        )
        for va, depth_len in zip(vas, depth_lens):
            writer.writerow(
                [
                    "exp+yoked" if len(va.flies) > 1 else "exp_only",
                    va.fn,
                    "" if va.f is None else va.f,
                    getattr(va, "gidx", ""),
                    len(va.flies),
                    "" if depth_len is None else depth_len,
                    tp,
                    bool(calc),
                ]
            )


def _raise_if_mixed_control_conditions(vas, values, tp, calc):
    depth_lens = [_depth_one_len(v) for v in values]
    finite_depth_lens = sorted({dl for dl in depth_lens if dl is not None})
    fly_counts = sorted({len(va.flies) for va in vas})

    has_factor_two_depths = (
        len(finite_depth_lens) == 2
        and finite_depth_lens[0] > 0
        and finite_depth_lens[1] == 2 * finite_depth_lens[0]
    )
    has_mixed_control_state = len(fly_counts) > 1 and set(fly_counts).issubset({1, 2})
    if not (has_factor_two_depths and has_mixed_control_state):
        return

    _write_mixed_control_conditions_record(
        vas, depth_lens, tp, calc, MIXED_CONTROL_CONDITIONS_FILE
    )
    exp_only = [
        _video_analysis_label(va) for va in vas if len(va.flies) == 1
    ]
    exp_yoked = [
        _video_analysis_label(va) for va in vas if len(va.flies) > 1
    ]
    raise ValueError(
        "Mixed yoked-control conditions detected while aggregating "
        f"analysis type {tp!r} (calculated={bool(calc)}). Some videos have only "
        "experimental flies, while others include experimental+yoked-control flies; "
        f"the per-video row lengths are {finite_depth_lens}, a 2x mismatch. "
        "Analyze these conditions in separate video lists. Wrote the separated "
        f"video lists to {MIXED_CONTROL_CONDITIONS_FILE}. "
        f"Experimental-only: {', '.join(exp_only) or 'none'}. "
        f"Experimental+yoked: {', '.join(exp_yoked) or 'none'}."
    )


def basicStatsCols(va):
    return ("video," if VIDEO_COL else "") + ("fly," if va.f is not None else "")


def vidRow(va):
    return util.basename(va.fn) + "," if VIDEO_COL else ""


# save data to CSV with yoked-control flies on separate rows and with column
# names as given (i.e., columns unmapped to trainings or fly numbers)
def writeStatsOneRowPerFly(vas, cns, tp, calc, sf):
    sf.write(basicStatsCols(vas[0]) + cns + "\n")
    currBasename, byTraining = "", ("pic", "pic_custom", "nrtot", "nrcpp")

    def writeLines(lines):
        linesConcat = util.concat(lines)
        if len(linesConcat) == 0:
            return
        sf.write("\n".join(linesConcat) + "\n")

    for i, va in enumerate(vas):
        if util.basename(va.fn) != currBasename:
            if currBasename:
                writeLines(lines)
            lines = [[], []]
        currBasename, stats = util.basename(va.fn), vaVarForType(va, tp, calc)
        for f in va.flies:
            if va._bad(f):
                if f == va.flies[-1] and i == len(vas) - 1:
                    writeLines(lines)
                continue
            statForF = [st[f] for st in stats] if tp in byTraining else stats[f]
            lines[f].append(
                vidRow(va)
                + ("%i," % (va.f + va.nef * f) if va.f is not None else "")
                + ",".join(map(frmStat, statForF))
            )
            if f == va.flies[-1] and i == len(vas) - 1:
                writeLines(lines)


def duplicateColumnsAcrossTrns(cns, trns):
    return ",".join("%s %s" % (t.name(), cns) for t in trns)


def add_analysis_types_with_boundary_points(
    boundary_tp, analysis_types, incl_direction=False
):
    ellipse_ref_pts = ["edge"] + (["ctr"] if boundary_tp != "wall" else [])
    for ellipse_ref_pt in ellipse_ref_pts:
        analysis_types.append(f"{ellipse_ref_pt}_{boundary_tp}_turn_csv")
        if incl_direction and boundary_tp != "wall":
            analysis_types.append(f"{ellipse_ref_pt}_{boundary_tp}_turn_dir_csv")


def writeStats(vas, sf):
    print("\nwriting %s..." % STATS_FILE)

    def should_apply_pairwise_exclusion(va, tp, col_index=None):
        if tp in ("meddist_auc_csv", "rpd_auc_csv", "rpid_auc_csv", "spd_sb"):
            return False
        if col_index is not None:
            # Skip pairwise exclusion for the first pair in specific tables
            if (
                tp
                in [
                    "agarose_pct_edge",
                    "agarose_pct_ctr",
                    "agarose_pct_edge_csv",
                    "agarose_pct_ctr_csv",
                ]
                and col_index == 0
            ):
                return False
            return True

        return (
            not opts.independent_exclusion
            and len(va.flies) > 1
            and tp in analysis_types_with_training_number_columns
        )

    def should_apply_quadruple_exclusion(va, tp):
        return (
            not opts.independent_exclusion
            and len(va.flies) > 1
            and tp in analysis_types_with_quadruple_exclusion
        )

    def should_apply_even_odd_exclusion(va, tp):
        return (
            not opts.independent_exclusion
            and len(va.flies) > 1
            and tp in analysis_types_with_even_odd_exclusion
        )

    def apply_even_odd_exclusion(values):
        for i in range(0, len(values), 4):
            if i + 3 < len(values):
                if is_nan(values[i]) or is_nan(values[i + 2]):
                    values[i] = values[i + 2] = "nan"
                if is_nan(values[i + 1]) or is_nan(values[i + 3]):
                    values[i + 1] = values[i + 3] = "nan"
        return values

    util.writeCommand(sf, csvStyle=True)

    n, va = opts.numRewardsCompare, vas[0]
    for t in va.trns:
        sf.write('"%s"\n' % t.name(short=False))

    if not (va.circle or va.choice):
        return

    analysis_types = list(
        (
            ("c_pi", "bysb2")
            if va.choice
            else (
                "atb",
                "atb-c",
                "adb",
                "adb_csv-c",
                "nr",
                "nr_all-c",
                "nrc-c",
                "ppi",
                "nrp-c",
                "rdp",
                "bysb2",
                "frc",
                "xmb",
                "spd",
                "spd_sb",
                "rpi_combined-c",
                "pic",
            )
        )
    )
    if va.rectangle:
        analysis_types += ("spd", "nr", "bot_top_cross")
    one_row_per_fly_stats = ("pic", "pic_custom", "nrtot", "nrcpp")
    analysis_types_with_training_number_columns = [
        f"{tp}_csv"
        for tp in (
            "wall",
            "agarose",
            "boundary",
            "lg_turn_rwd",
            "adb",
            "dbr_no_contact",
            "max_ctr_d_no_contact",
        )
    ] + ["rpi_combined", "spd_sb"]

    for boundary_tp in ("wall", "boundary", "agarose"):
        add_analysis_types_with_boundary_points(
            boundary_tp,
            analysis_types_with_training_number_columns,
            incl_direction=opts.turn_dir,
        )

    if opts.wall:
        analysis_types += ("wall_csv", "dbr_no_contact_csv", "max_ctr_d_no_contact_csv")
        for boundary_orientation in ("all", "agarose_adj"):
            key = f"r_no_contact_{boundary_orientation}_csv"
            analysis_types += (key,)
            analysis_types_with_training_number_columns.append(key)

    if opts.agarose:
        analysis_types += (
            "agarose_csv",
            "agarose_pct_edge_csv",
            "agarose_pct_ctr_csv",
            "agarose_dur_edge_csv",
            "agarose_dur_ctr_csv",
        )
        analysis_types_with_training_number_columns.extend(analysis_types[-4:])

    if opts.boundary:
        analysis_types += (
            "boundary_csv",
            "boundary_pct_edge_csv",
            "boundary_pct_ctr_csv",
        )
        analysis_types_with_training_number_columns.extend(analysis_types[-2:])

    if opts.turn:
        for boundary_tp in opts.turn:
            add_analysis_types_with_boundary_points(
                boundary_tp, analysis_types, incl_direction=opts.turn_dir
            )

    if opts.cTurnAnlyz:
        analysis_types += ("lg_turn_rwd_csv",)

    if opts.plotThm:
        analysis_types += ("btwn_rwd_dist_from_ctr",)
    if opts.pctTimeCircleRad:
        analysis_types += ("pic_custom",)

    if opts.prefCircleSlideRad:
        analysis_types += ("psc_conc_csv", "psc_shift_csv")
        # IMPORTANT: do NOT add these to analysis_types_with_training_number_columns
        # so we avoid pairwise/quadruple exclusion rules and let
        # duplicateColumnsAcrossTrns() do the per-training expansion.

    if hasattr(va, "syncMedDist") and va.syncMedDist:
        analysis_types += ("meddist_csv",)
        if "meddist" in SAVE_AUC_TYPES:
            analysis_types += ("meddist_auc_csv",)
            analysis_types_with_training_number_columns.append(analysis_types[-1])

    if opts.rpd:
        analysis_types += ("rpd",)
        if "rpd" in SAVE_AUC_TYPES:
            analysis_types += ("rpd_auc_csv",)
            analysis_types_with_training_number_columns.append(analysis_types[-1])

    if "rpid" in SAVE_AUC_TYPES:
        analysis_types += ("rpid_auc_csv",)
        analysis_types_with_training_number_columns.append(analysis_types[-1])

    analysis_types_with_quadruple_exclusion = [
        tp for tp in analysis_types if "turn_dir_csv" in tp
    ]
    analysis_types_with_quadruple_exclusion.extend(["agarose_csv", "boundary_csv"])

    analysis_types_with_even_odd_exclusion = ["agarose_csv", "boundary_csv"]

    for analysis_type in analysis_types:
        tp, calc = typeCalc(analysis_type)
        assert tp != "nrc" or calc is True
        hdr = headerForType(va, tp, calc)
        if hdr is None:
            continue
        sf.write(hdr + "\n")
        cns = ",".join(columnNamesForType(va, tp, calc, n))
        trns = trnsForType(va, tp)
        if not trns:
            sf.write("skipped\n")
            continue
        if (
            tp
            not in tuple(analysis_types_with_training_number_columns)
            + one_row_per_fly_stats
        ):
            cns = duplicateColumnsAcrossTrns(cns, trns)
        if tp in one_row_per_fly_stats:
            writeStatsOneRowPerFly(vas, cns, tp, calc, sf)
            continue
        sf.write(basicStatsCols(va) + cns + "\n")
        for va in vas:
            values = util.concat(vaVarForType(va, tp, calc), True)
            if should_apply_even_odd_exclusion(va, tp):
                values = apply_even_odd_exclusion(list(values))
            elif should_apply_quadruple_exclusion(va, tp):
                values = list(values)
                for i in range(0, len(values), 4):
                    if i + 3 < len(values):
                        if (
                            is_nan(values[i])
                            or is_nan(values[i + 1])
                            or is_nan(values[i + 2])
                            or is_nan(values[i + 3])
                        ):
                            values[i] = values[i + 1] = values[i + 2] = values[
                                i + 3
                            ] = "nan"
            elif should_apply_pairwise_exclusion(va, tp):
                values = list(values)
                for i in range(0, len(values), 2):
                    if should_apply_pairwise_exclusion(va, tp, col_index=i // 2):
                        if i + 1 < len(values):
                            if is_nan(values[i]) or (is_nan(values[i + 1])):
                                values[i] = values[i + 1] = "nan"
            else:
                values = list(values)

            sf.write(
                vidRow(va)
                + (f"{va.f}," if va.f is not None else "")
                + ",".join(map(frmStat, values))
                + "\n"
            )

    if hasattr(va, "avgMaxDist") and va.avgMaxDist[0]:
        sf.write(
            "\nheatmap analysis (epsilon %.1f; number traj.: %d)\n"
            % (opts.rdp, va.ntrx)
        )
        vs = (
            ("average maximum distance", "avgMaxDist"),
            ("average absolute first turn angle", "avgFirstTA"),
            ("average first run length", "avgFirstRL"),
        )
        ncols, ntrns = len(va.avgMaxDist[0]), len(va.trns)
        cols = "video,fly," + ",".join(
            ",".join(f"t{t+1} b{b+1}" for b in range(int(ncols / ntrns)))
            for t in range(ntrns)
        )
        for hdr, vn in vs:
            sf.write("\n" + hdr + "\n" + cols + "\n")
            for f in va.flies:
                for va in vas:
                    r = getattr(va, vn)[f]
                    assert len(r) == ncols
                    sf.write(
                        util.basename(va.fn) + f",{f+1}," + ",".join(map(str, r)) + "\n"
                    )


def analysisImage(vas):
    util.backup(ANALYSIS_IMG_FILE)
    imgs = [(va.aimg, util.basename(va.fn)) for va in vas if va.aimg is not None]
    img = util.combineImgs(imgs, nc=5)[0]
    writeImage(ANALYSIS_IMG_FILE, img)


_CAM_DATE = re.compile(r"^(c\d+__[\d-]+)")


def openLoopImage(vas):
    imgs = []
    for va in vas:
        if not hasattr(va, "olimg"):
            return
        bn = util.basename(va.fn)
        imgs.append(
            (va.olimg, bn if va.ct is CT.regular else util.firstGroup(_CAM_DATE, bn))
        )
    writeImage(OPEN_LOOP_IMG_FILE, util.combineImgs(imgs, nc=5)[0])


def circularTrxImages(vas):
    for va in vas:
        for trj in va.trx:
            CircularMotionDetector(trj, opts).circularTrxImg()


class BoundaryContactEventAnalyzer:
    def __init__(self, vas, boundary_tp, evt_name, save_imgs=True):
        """
        Initializes a BoundaryContactEventAnalyzer instance.

        This class is designed for analyzing boundary contact events in the context of
        Drosophila's goal-directed tasks in a controlled experimental environment. It
        processes video analysis data to understand the dynamics of walking trajectories and
        interactions with environment boundaries.

        Parameters:
        - vas (list[VideoAnalysis]): A list of VideoAnalysis objects, each representing
          analysis results for a video. These objects contain data on the Drosophila's walking
          trajectories and interactions with designated boundaries within the experimental
          setup.
        - boundary_tp (str): Specifies the type of boundary (e.g., "agarose", "turn") being
          analyzed. This affects how events are categorized and analyzed.
        - evt_name (str): The name of the event being analyzed. This is used to identify
          specific types of boundary contact events and to organize output data and images
          related to these events.
        - save_imgs (bool, optional): A flag indicating whether to save images related to the
          boundary contact events being analyzed. Defaults to True.

        Attributes:
        - num_rows (int): The number of rows of data to process. Default is set to 4.
        - num_imgs_saved (dict): A dictionary tracking the number of images saved for
          different types of events.
        - boundary_orientation (str): Determines the boundary orientation (e.g., "tb" for
          top-bottom) based on the event name, affecting how events are categorized.
        - log_header (str): A header for logging purposes, derived from the event name.
        - images_to_save (list): A list to hold images that are to be saved as part of the
          analysis.
        - image_headers (list): A list of headers corresponding to the images in
          `images_to_save`.
        - evt_key (str): A key representing the event statistics in the analysis results.
        - wall_pi (NoneType): Placeholder for wall position indicator, to be set to 'lr'
          (left-right) or 'tb' (top-bottom) during analysis. Initially None.

        Raises:
        - ValueError: If `evt_name` does not correspond to a recognized event type or if other
          input parameters do not meet required conditions (not explicitly checked in the
          provided code snippet but could be implemented).
        """
        self.vas = vas
        self.boundary_tp = boundary_tp
        self.evt_name = evt_name
        self.save_imgs = save_imgs
        self.num_rows = 4
        self.num_imgs_saved = {"pre_trn": 0, "t3": 0}
        if "agarose" in evt_name or "turn" in evt_name:
            self.boundary_orientation = "tb"
        else:
            self.boundary_orientation = opts.wall_orientation
        if "contact" in evt_name:
            self.log_header = "%s-contact" % evt_name.split("_")[0]
        else:
            self.log_header = evt_name.replace("_", " ")
        self.images_to_save = []
        self.image_headers = []
        self.evt_key = "%s_evt_stats" % evt_name

        # analysis for debugging
        self.wall_pi = None  # set to 'lr' (left-right) or 'tb' (top-bottom)
        # self.calc_contact_event_stats()

    def percent_change_ttests(self):
        """
        Performs t-tests on the percent change in boundary contact events across different
        groups of videos.

        This method calculates the statistical significance of the relative changes in
        boundary contact events between different experimental groups, identified by their
        unique group indexes. It is intended to help understand variations in Drosophila's
        behavior in response to different experimental conditions.

        Assumptions:
        - The method assumes that 'vas' has been populated with VideoAnalysis instances that
          include relevant boundary event data for the analysis.
        - Data for each VideoAnalysis instance includes a group index ('gidx') and boundary
          event relative changes keyed by event name and wall type.

        Outputs:
        - Prints the results of one-sample and independent two-sample t-tests, comparing the
          mean of the relative changes to 0 (null hypothesis) within groups and between
          groups, respectively.
        - Reports on insufficient data or NaN values in the dataset, skipping over those
          cases.

        Notes:
        - This method relies on external variables and settings, such as 'opts.groupLabels',
          for group labels and comparisons. It expects these settings to be predefined and
          relevant to the current analysis context.

        Raises:
        - RuntimeError: If the analysis prerequisites are not met, such as missing data or
          incorrect data formats (not explicitly checked in the provided code snippet but
          could be implemented).
        """
        gis = np.array([va.gidx for va in self.vas])
        combined_data = np.array(
            [
                va.boundary_event_rel_changes[self.evt_name][self.boundary_orientation]
                for va in self.vas
            ]
        )
        if combined_data.shape[0] == 1:
            return
        print(
            (
                "\n%s events, rel. change, %s"
                % (self.log_header, self.vas[0].bnd_contact_range_desc)
            )
        )
        vidx_gps = [np.flatnonzero(gis == gi) for gi in np.unique(gis)]
        if len(gis) > 1:
            gls = opts.groupLabels and opts.groupLabels.split("|")
        else:
            gls = None
        if np.all(np.isnan(combined_data)):
            print("  skipping analysis; insufficient data")
        for i, vidx_gp in enumerate(vidx_gps):
            if gls:
                print("\ngroup: %s" % gls[i])
            va_in_grp = self.vas[vidx_gp[0]]
            data_in_grp = combined_data[vidx_gp, :]
            for f in va_in_grp.flies:
                _, p, _ = ttest_1samp(data_in_grp[:, f], 0, msg=flyDesc(f))
                if np.isnan(p):
                    print("  insufficient data.")
        if gls and len(gls) > 1:
            print()
            for f in va_in_grp.flies:
                ttest_ind(
                    combined_data[vidx_gps[0], f],
                    combined_data[vidx_gps[1], f],
                    msg="comparison, %s vs. %s, %s" % (gls[0], gls[1], flyDesc(f)),
                    conf_int=True,
                )

    def sample_frames_surrounding_evt(
        self, trj, period_name, event_idx, event_len, event_degree, evt_type
    ):
        """
        Samples frames around a specified event to visualize the event's context within a
        trajectory. It marks the event and potentially the preceding event with different
        colors based on their proximity or significance.

        Parameters:
        - trj: Trajectory object containing the trajectory data and video capture object.
        - period_name: String name of the period during which the event occurs.
        - event_idx: The frame index where the event starts.
        - event_len: The length of the event in frames.
        - event_degree: A string indicating the proximity or significance of the event ("near"
          or "true").
        - evt_type: The type of event being sampled (e.g., "turn" or "contact").

        This method handles the visualization of events by marking them and optionally
        the events that preceded them. It also manages the creation and saving of
        images that visualize these events, including handling the spacing and
        organization of these images into a grid for display purposes.
        """

        def evt_color(degree):
            if degree == "near":
                return COL_B
            elif degree == "true":
                return COL_W

        show_evt_hist = hasattr(self, "previous_start_idx")
        if show_evt_hist:
            tween_frame_dist = event_idx - self.previous_start_idx
            tlen = tween_frame_dist
            if tween_frame_dist + 1 <= (self.context_frames - self.context_asymm):
                slice_offset = self.context_frames - tween_frame_dist + 1
                tlen = self.context_frames + 1
            else:
                slice_offset = 0
        else:
            tlen = 30
        for i in range(
            -self.context_frames + self.context_asymm,
            self.context_frames + 1 + self.context_asymm,
        ):
            frame_to_save = util.readFrame(trj.va.cap, event_idx + i)
            flagged_regions = []
            flagged_colors = []
            if (
                hasattr(self, "previous_evt_len")
                and self.previous_start_idx <= event_idx + i
            ):
                flagged_regions.append(
                    slice(0 + slice_offset, 0 + self.previous_evt_len + slice_offset)
                )
                flagged_colors.append(evt_color(self.previous_evt_degree))
            if i >= 1:
                flagged_regions.append(slice(tlen, event_len + tlen))
                flagged_colors.append(evt_color(event_degree))

            trj.annotate(
                frame_to_save,
                event_idx + i,
                tlen=tlen + i,
                boundaries={self.boundary_tp: True},
                flagged_regions=flagged_regions,
                flagged_cols=flagged_colors,
                evt_type=evt_type,
            )
            if event_idx > trj.va.trns[0].start:
                t = Training.get(trj.va.trns, event_idx)
                if t:
                    t.annotate(frame_to_save)
            self.images_to_save.append(
                frame_to_save[
                    self.crop_bounds[0] : self.crop_bounds[1],
                    self.crop_bounds[2] : self.crop_bounds[3],
                ]
            )
        self.image_headers.extend(
            [
                "%s, fly %i %s, fm %i, %s"
                % (
                    util.basename(trj.va.fn),
                    trj.va.ef,
                    "exp" if trj.f == 0 else "ctrl",
                    event_idx,
                    util.s2time((event_idx + i) / trj.va.fps),
                )
            ]
            + [None] * self.context_frames * 2
        )
        if len(self.images_to_save) % self.num_cols != 0:
            self.images_to_save.append(None)
            self.image_headers.append(None)
        if len(self.images_to_save) == self.num_rows * self.num_cols:
            combined = util.combineImgs(
                self.images_to_save,
                nc=self.num_cols,
                hdrs=self.image_headers,
                adjustHS=False,
            )[0]
            img_name = "imgs/%s_%s_examples_%s_%i.png" % (
                self.boundary_tp,
                evt_type,
                period_name,
                self.num_imgs_saved[period_name],
            )
            print(("writing %s..." % img_name))
            cv2.imwrite(img_name, combined)
            self.images_to_save = []
            self.image_headers = []
            self.num_imgs_saved[period_name] += 1

    def sample_all_contact_event_imgs(self, turning=False):
        """
        Initiates the sampling of contact event images for all trajectories within the
        dataset. Adjusts parameters based on whether the events to be sampled are turning
        events or not.

        Parameters:
        - turning: Boolean flag indicating whether the sampling is for turning events (True)
                or for contact events (False).

        This method sets up the context frames, the layout for the image sampling
        (number of columns, context asymmetry), and iterates through all valid
        trajectories to sample images for each.
        """
        self.events_per_row = 1 if turning else 2
        self.context_frames = 8 if turning else 3
        self.context_asymm = 6 if turning else 0
        self.num_cols = self.events_per_row * (self.context_frames * 2 + 2) - 1
        for va in self.vas:
            for trj in va.trx:
                if trj._bad:
                    continue
                self.sample_contact_events_imgs_for_trj(trj, turning)

    def sample_contact_events_imgs_for_trj(self, trj, turning):
        """
        Samples images for contact or turning events within a single trajectory. It adjusts
        the sampling process based on the type of event being visualized.

        Parameters:
        - trj: Trajectory object containing the trajectory data to be visualized.
        - turning: Boolean indicating whether to sample turning events (True) or
          based on the trajectory's position and whether it is in the first row or not.

        It then samples images for either contact or turning events based on the
        specified event type, using the specified temporal and spatial parameters to
        select and annotate the relevant frames.
        """
        in_first_row = trj.va.ef // trj.va.ct.numCols() == 0 and trj.f == 0
        y_ubound = max(trj.bounds_orig["y"][0] - (10 if in_first_row else 20), 0)
        y_lbound = trj.bounds_orig["y"][1] + (20 if in_first_row else 10)
        self.crop_bounds = [
            int(round(idx))
            for idx in (
                max(y_ubound, 0),
                y_lbound,
                max(trj.bounds_orig["x"][0] - 10, 0),
                trj.bounds_orig["x"][1] + 10,
            )
        ]
        near_event_idx = 0
        time_ranges = dict(
            list(
                zip(
                    list(self.num_imgs_saved.keys()),
                    ((trj.va.trns[2].start, trj.va.trns[2].stop),),
                )
            )
        )
        start_idxs = trj.boundary_event_stats[self.boundary_tp][
            self.boundary_orientation
        ]["edge"]["contact_start_idxs"]
        regions = trj.boundary_event_stats[self.boundary_tp][self.boundary_orientation][
            "edge"
        ]["boundary_contact_regions"]
        if turning:
            start_idxs_near = start_idxs[
                trj.boundary_event_stats[self.boundary_tp][self.boundary_orientation][
                    "near_turning_indices"
                ]
            ]
            near_regions = [
                regions[idx]
                for idx in trj.boundary_event_stats[self.boundary_tp][
                    self.boundary_orientation
                ]["near_turning_indices"]
            ]
            start_idxs = start_idxs[
                trj.boundary_event_stats[self.boundary_tp][self.boundary_orientation][
                    "turning_indices"
                ]
            ]
            regions = [
                regions[idx]
                for idx in trj.boundary_event_stats[self.boundary_tp][
                    self.boundary_orientation
                ]["turning_indices"]
            ]
        else:
            start_idxs_near = trj.boundary_event_stats[self.boundary_tp][
                self.boundary_orientation
            ]["near_contact_start_idxs"]
            near_regions = trj.boundary_event_stats[self.boundary_tp][
                self.boundary_orientation
            ]["near_contact_regions"]
        for k in time_ranges:
            if hasattr(self, "previous_start_idx"):
                del self.previous_start_idx
            if hasattr(self, "previous_evt_len"):
                del self.previous_evt_len
            self.images_to_save = []
            self.image_headers = []
            num_near_events_added = 0
            near_contact_event_idxs = []
            events_in_range = (start_idxs >= time_ranges[k][0]) & (
                start_idxs <= time_ranges[k][1]
            )
            if len(events_in_range) == 0:
                continue
            first_event_idx = util.firstTrue(events_in_range)
            events_in_range = start_idxs[events_in_range][:100]
            for i, event_idx in enumerate(events_in_range):
                while start_idxs_near[near_event_idx] < time_ranges[k][0]:
                    near_event_idx += 1
                near_contact_idx = start_idxs_near[near_event_idx]
                if near_contact_idx < event_idx:
                    evt_len = (
                        near_regions[near_event_idx].stop
                        - near_regions[near_event_idx].start
                    )
                    evt_degree = "near"
                    self.sample_frames_surrounding_evt(
                        trj,
                        k,
                        start_idxs_near[near_event_idx],
                        evt_len,
                        evt_degree,
                        "turn" if turning else "contact",
                    )
                    near_contact_event_idxs.append(start_idxs_near[near_event_idx])
                    self.previous_evt_degree = evt_degree
                    self.previous_start_idx = near_regions[near_event_idx].start
                    self.previous_evt_len = evt_len
                    num_near_events_added += 1
                    near_event_idx += 1
                if start_idxs_near[near_event_idx] > event_idx:
                    evt_len = (
                        regions[first_event_idx + i].stop
                        - regions[first_event_idx + i].start
                    )
                    evt_degree = "true"
                    self.sample_frames_surrounding_evt(
                        trj,
                        k,
                        event_idx,
                        evt_len,
                        evt_degree,
                        "turn" if turning else "contact",
                    )
                    self.previous_evt_degree = evt_degree
                    self.previous_start_idx = event_idx
                    self.previous_evt_len = evt_len

    def calc_contact_event_stats(self):
        """
        Calculates statistics for contact events between flies and walls or boundaries,
        generating a CSV file that summarizes the number of events per side (left, right,
        top, bottom) and a preference index (PI) for these interactions. This method also
        triggers the sampling of contact event images if image saving is enabled.

        The preference index (PI) is calculated as (E1 - E2) / (E1 + E2), where E1 and E2
        are the number of events on opposite sides (e.g., left vs. right or top vs. bottom).
        This index helps in understanding the flies' preference or avoidance behavior
        towards specific sides of the enclosure.

        The output CSV file, `wall_contact_stats.csv`, includes columns for video name,
        fly number, number of events for each side, and the preference index. The format
        and included data vary slightly depending on the wall interaction orientation
        (`lr` for left-right, `tb` for top-bottom).

        Note:
        - The calculation and image sampling only proceed for trajectories marked as valid
        (not `_bad`).
        - Events are filtered based on the fly's position in the enclosure, depending on the
        wall preference index orientation (left-right or top-bottom).

        Attributes:
            save_imgs (bool): A flag indicating whether to save images of contact events.
            wall_pi (str): Specifies the orientation for calculating the preference index
                        (`lr` for left-right, `tb` for top-bottom). If not set, the method
                        skips PI calculation.

        Side Effects:
            - Generates a CSV file named `wall_contact_stats.csv` in the current working directory.
            - May save images of contact events if `save_imgs` is True.

        Example Usage:
            >>> analyzer = ContactEventAnalyzer(...)
            >>> analyzer.calc_contact_event_stats()
        This will calculate the contact event statistics and, depending on configuration,
        save relevant images and output a CSV file summarizing the findings.
        """
        csv_data = [["vid. name", "fly no."]]
        if self.wall_pi == "lr":
            csv_data[-1].extend(["# left events", "# right events", "PI (l - r)"])
        elif self.wall_pi == "tb":
            csv_data[-1].extend(["# top events", "# bottom events", "PI (t - b)"])
        for va in self.vas:
            vid_name = util.basename(va.fn)
            if self.wall_pi == "lr" and not (
                va.ef % va.ct.numCols() == 0
                or va.ef % va.ct.numCols() == va.ct.numCols() - 1
            ):
                continue
            elif self.wall_pi == "tb" and not (va.ef < va.ct.numCols()):
                continue
            for trj in va.trx:
                if trj._bad:
                    continue
                if self.save_imgs:
                    self.sample_contact_events_imgs_for_trj(trj)
                if not self.wall_pi:
                    continue
                fn = "%i (%s)" % (va.f, "yc" if trj.f else "exp")
                if self.wall_pi == "lr":
                    if va.ef % va.ct.numCols() > 0:
                        evt_tp_1 = trj.wall_touch_by_direction["right"]
                        evt_tp_2 = trj.wall_touch_by_direction["left"]
                    else:
                        evt_tp_1 = trj.wall_touch_by_direction["left"]
                        evt_tp_2 = trj.wall_touch_by_direction["right"]
                if self.wall_pi == "tb":
                    if trj.f == 0:
                        evt_tp_1 = trj.wall_touch_by_direction["top"]
                        evt_tp_2 = trj.wall_touch_by_direction["bottom"]
                    else:
                        evt_tp_1 = trj.wall_touch_by_direction["bottom"]
                        evt_tp_2 = trj.wall_touch_by_direction["top"]
                pi = (evt_tp_1 - evt_tp_2) / (evt_tp_1 + evt_tp_2)
                csv_data.append([vid_name, fn, evt_tp_1, evt_tp_2, "%.3f" % pi])

            if not self.wall_pi:
                continue
            with open("wall_contact_stats.csv", "wt") as f:
                cw = csv.writer(f, delimiter=",")
                cw.writerows(csv_data)


# - - -


def detect_and_split_input(v):
    """
    Detects if 'v' is a Windows path with a drive and properly separates the indices.
    Returns the path and indices separately.
    """
    if WINDOWS and ":" in v and not v.startswith("/"):
        if "\\" in v:
            path_parts = v.split("\\")
        else:
            path_parts = v.split("/")
        first_part = path_parts[0]
        if len(first_part) == 2 and first_part[1] == ":":
            if ":" in path_parts[-1]:
                v, fs1 = "\\".join(path_parts[:-1]), path_parts[-1].split(":")[-1]
                return v, fs1
            else:
                return v, None
    else:
        vFs = v.split(":")
        if len(vFs) == 1:
            return v, None
        else:
            return vFs[0], vFs[1]
    return v, None


def analyze():
    if opts.fixSeed:
        seed_value = 101 if opts.fixSeed is True else opts.fixSeed
        random.seed(seed_value)
        np.random.seed(seed_value)

    customizer.update_font_size(opts.fontSize)
    customizer.update_font_family(opts.fontFamily)
    if P:
        mpl.rcParams.update(
            {
                "font.size": 12,  # ignore opts.fontSize
                "xtick.direction": "in",
                "ytick.direction": "in",
                "xtick.top": True,
                "ytick.right": True,
            }
        )
    mpl.rcParams.update({"axes.linewidth": 1, "lines.dashed_pattern": "3.05, 3."})
    vgs = opts.video.split("|")
    ng = len(vgs)
    # flies by group
    if opts.fly is None:
        fs = [[None]]
    else:
        fs = [util.parseIntList(v) for v in opts.fly.split("|")]
    if len(fs) == 1:
        fs = fs * ng
    if len(fs) != ng:
        error("fly numbers required for each group")

    # fn2fs: file name: list with the lists of fly numbers for each group

    fn2fs, fnf = collections.defaultdict(lambda: [[] for _ in range(ng)]), []
    for i, vg in enumerate(vgs):
        for entry in vg.split(","):
            path, raw_ids = detect_and_split_input(entry)
            if raw_ids:
                ids = util.parseIntList(raw_ids)
            else:
                ids = fs[i]
            if WINDOWS:
                path = util.unix_to_windows(path)
            for fn in util.fileList(path, "analyze", pattern=AVI_X):
                fn2fs[fn][i].extend(ids)
                # build flat list of filename:ID strings
                fnf.extend(fn if f is None else f"{fn}:{f}" for f in ids)
    dups = util.duplicates(fnf)
    if dups:
        error("duplicate: %s" % dups[0])
    fns = list(fn2fs.keys())
    if not fns:
        return
    cns = [int(util.firstGroup(CAM_NUM, util.basename(fn))) for fn in fns]
    vas, va = [], None
    pairing_active = bool(opts.hm_pair_export or opts.hm_pair_manifest)
    opts._hm_pair_skipped_records = []
    if pairing_active and ng > 1:
        raise ValueError("Heatmap pairing requires a single video group per run")
    for i, fn in enumerate([fn for (cn, fn) in sorted(zip(cns, fns))]):
        for gidx in range(ng):
            for f in fn2fs[fn][gidx]:
                if va:
                    print()
                va = VideoAnalysis(fn, gidx, opts, f)
                if not va.skipped():
                    vas.append(va)
                elif pairing_active:
                    opts._hm_pair_skipped_records.append(
                        skipped_eligibility_record(va, fn, f)
                    )

    if not vas and pairing_active:
        # No successful analysis reaches plotHeatmaps in this case. Still export
        # attempted identities, or write the all-excluded pairing audit.
        if opts.num_trainings is not None:
            train_indices = [i - 1 for i in parse_training_selector(opts.num_trainings)]
        else:
            train_indices = list(range(len(getattr(va, "trns", ()))))
        if any(i < 0 for i in train_indices):
            raise ValueError("Heatmap training indices must be >= 1")
        prepare_paired_heatmaps([], opts, train_indices)
        return

    if vas:
        if opts.timeit:
            post_start = timeit.default_timer()
        va0 = vas[0]
        postAnalyze(vas)

        if getattr(opts, "export_agarose_reward_geometry_audit_csv", None):
            export_geometry_audit_csv(
                vas,
                opts,
                opts.export_agarose_reward_geometry_audit_csv,
            )

        if getattr(opts, "exit_events_csv", None):
            cfg = ExitEventImageConfig(
                out_root=getattr(opts, "exit_events_outdir", "exports/exit_events"),
                max_frames=int(getattr(opts, "exit_events_max_frames", 40)),
                stride=int(getattr(opts, "exit_events_stride", 1)),
                nc=int(getattr(opts, "exit_events_nc", 10)),
                d=int(getattr(opts, "exit_events_d", 10)),
                resize_fctr=getattr(opts, "exit_events_resize", None),
                crop_radius_px=getattr(opts, "exit_events_crop_radius_px", None),
                include_headers=not bool(
                    getattr(opts, "exit_events_no_headers", False)
                ),
                include_pre_training=bool(
                    getattr(opts, "exit_events_include_pre_training", False)
                ),
            )
            export_exit_event_images_from_csv(
                csv_path=opts.exit_events_csv, vas=vas, cfg=cfg
            )

        if getattr(opts, "agarose_dual_circle_debug_csv", None):
            save_agarose_dual_circle_debug_table(
                vas, opts.agarose_dual_circle_debug_csv
            )
        if getattr(opts, "agarose_dual_circle_debug_images_dir", None):
            save_agarose_dual_circle_debug_images(
                vas,
                opts.agarose_dual_circle_debug_images_dir,
                max_images=opts.agarose_dual_circle_debug_max_images,
                training_index=opts.agarose_dual_circle_debug_training_index,
                sync_bucket_start_index=(
                    opts.agarose_dual_circle_debug_sync_bucket_start_index
                ),
                sync_bucket_end_index=(
                    opts.agarose_dual_circle_debug_sync_bucket_end_index
                ),
            )

        if opts.wall:
            analyzer = BoundaryContactEventAnalyzer(
                vas, boundary_tp="wall", evt_name="wall_contact"
            )
            analyzer.percent_change_ttests()
            if opts.wall_eg:
                analyzer.sample_all_contact_event_imgs()
        if opts.agarose:
            analyzer = BoundaryContactEventAnalyzer(
                vas, boundary_tp="agarose", evt_name="agarose_contact"
            )
            analyzer.percent_change_ttests()
            if opts.agarose_eg:
                analyzer.sample_all_contact_event_imgs()
        if opts.turn:
            analyzer = BoundaryContactEventAnalyzer(
                vas, boundary_tp=opts.turn, evt_name="%s_turn" % opts.turn
            )
            if opts.turn_eg:
                analyzer.sample_all_contact_event_imgs(turning=True)
        util.backup(STATS_FILE)
        with open(STATS_FILE, "w", 1) as sf:
            writeStats(vas, sf)
        if va0.circle or va0.choice:
            analysisImage(vas)
        if va0.circle:
            if getattr(opts, "memory_saver", False):
                print(
                    '[memory_saver] skipping "rewards images" because video handles '
                    "were released after per-VA analysis"
                )
            else:
                try:
                    random.choice(vas).calcRewardsImgs()
                except VideoError:
                    print('some "rewards images" not written due to video error')
        if opts.hm:
            plotHeatmaps(vas)
        if va0.openLoop:
            openLoopImage(vas)
        if len(vas) == 1:
            if opts.circle:
                plotAngularVelocity(vas, opts)
                plotTurnRadiusHist(vas)
        if opts.circleTrx:
            circularTrxImages(vas)
    if opts.timeit:
        print("total post-analyze time:", timeit.default_timer() - post_start)
        print(
            "Mean per-bnd contact processing time:",
            util.meanConfInt(per_bnd_processing_times, asDelta=True),
        )
        print(
            "Mean per-large turn processing time:",
            util.meanConfInt(per_lgt_processing_times, asDelta=True),
        )
        print(
            "Mean per-VA processing time:",
            util.meanConfInt(per_va_processing_times, asDelta=True),
        )
    if opts.showPlots or opts.showTrackIssues:
        plt.show(block=False)
        input("\npress Enter to continue...")


# - - -


# self test
def test():
    Trajectory._test(opts)


# - - -
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    opts = p.parse_args()
    _normalize_com_options(opts)
    _normalize_learner_metric_table_options(opts)

    if opts.log_fly_grps:
        # Top-level logs directory (parallel to imgs/)
        logs_root = Path("logs")
        logs_root.mkdir(exist_ok=True)

        # Timestamped subdirectory, unique per run
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_log_dir = logs_root / ts
        run_log_dir.mkdir(parents=True, exist_ok=True)

        # Full output file path
        log_path = run_log_dir / "debug_fly_groups.log"
        init_fly_group_logging(log_path)

    if opts.angVelOverTime:
        opts.circle = True
    if opts.turn and "circle" in opts.turn:
        opts.cTurnAnlyz = True
        opts.turn.remove("circle")
    else:
        opts.cTurnAnlyz = False

    if opts.turn and "reward" in opts.turn:
        opts.rTurnAnlyz = True
        opts.turn.remove("reward")
    else:
        opts.rTurnAnlyz = False

    if getattr(opts, "behavior_state_plots", False) or getattr(
        opts, "export_turn_home_vector_alignment_sli_bundle", None
    ):
        opts.behavior_state_analysis = True

    if (
        getattr(opts, "behavior_state_analysis", False)
        and getattr(opts, "behavior_state_detector", "haberkern")
        == "schmitt_butterworth"
        and getattr(opts, "wall", None) is None
    ):
        print(
            f"[behavior-states] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
            "because schmitt_butterworth requires wall-contact regions"
        )
        opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    # If polar wants wall-contact exclusion, we must compute wall contact
    if getattr(opts, "btw_rwd_polar_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[btw_rwd_polar] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} because --btw-rwd-polar-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "export_wallpct_sli_bundle", None):
        if getattr(opts, "wall", None) is None:
            print(
                f"[wallpct] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --export-wallpct-sli-bundle was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "com_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[com] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --com-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "btw_rwd_conditioned_disttrav_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[btw_rwd_dist_binned_disttrav] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --btw-rwd-conditioned-disttrav-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "between_reward_maxdist_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[between_reward_maxdist] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --between-reward-maxdist-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "return_prob_outer_radius_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[return-prob-outer-radius] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --return-prob-outer-radius-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "return_prob_excursion_bin_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[return-prob-excursion-bin] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --return-prob-excursion-bin-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if (
        getattr(opts, "turn_home_vector_alignment_turn_filter", "all")
        == "exclude_wall_contact"
    ):
        if getattr(opts, "wall", None) is None:
            print(
                f"[turn-home-vector-alignment] enabling "
                f"--wall={WALL_CONTACT_DEFAULT_THRESH_STR} because wall-contact "
                "turn filtering was requested"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "return_leg_tortuosity_excursion_bin_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[return-leg-tortuosity-excursion-bin] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --return-leg-tortuosity-excursion-bin-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(
        opts,
        "return_leg_tortuosity_excursion_bin_exclude_wall_contact_frames",
        False,
    ):
        if getattr(opts, "wall", None) is None:
            print(
                f"[return-leg-tortuosity-excursion-bin] enabling "
                f"--wall={WALL_CONTACT_DEFAULT_THRESH_STR} because frame-level "
                "wall-contact exclusion was requested"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if (
        getattr(opts, "export_post_wall_departure_tortuosity_sli_bundle", None)
        or getattr(opts, "export_post_wall_departure_tortuosity_examples", None)
    ) and getattr(opts, "wall", None) is None:
        print(
            f"[post-wall-departure-tortuosity] enabling "
            f"--wall={WALL_CONTACT_DEFAULT_THRESH_STR} because wall-contact "
            "trajectory analysis was requested"
        )
        opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if (
        getattr(
            opts,
            "return_leg_tortuosity_excursion_bin_return_start_mode",
            "global_max",
        )
        == "post_last_wall_max"
    ):
        if getattr(
            opts, "return_leg_tortuosity_excursion_bin_exclude_wall_contact", False
        ):
            raise ValueError(
                "--return-leg-tortuosity-excursion-bin-return-start-mode "
                "post_last_wall_max cannot be combined with "
                "--return-leg-tortuosity-excursion-bin-exclude-wall-contact"
            )
        if getattr(opts, "wall", None) is None:
            print(
                f"[return-leg-tortuosity-excursion-bin] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because post_last_wall_max return-leg starts were requested"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    wall_treatment_count = sum(
        (
            bool(
                getattr(
                    opts,
                    "return_leg_tortuosity_excursion_bin_exclude_wall_contact",
                    False,
                )
            ),
            bool(
                getattr(
                    opts,
                    "return_leg_tortuosity_excursion_bin_exclude_wall_contact_frames",
                    False,
                )
            ),
            getattr(
                opts,
                "return_leg_tortuosity_excursion_bin_return_start_mode",
                "global_max",
            )
            == "post_last_wall_max",
        )
    )
    if wall_treatment_count > 1:
        raise ValueError(
            "Return-leg tortuosity whole-episode wall exclusion, frame-level "
            "wall exclusion, and post-last-wall starts are mutually exclusive."
        )
    if (
        getattr(
            opts,
            "return_leg_tortuosity_excursion_bin_exclude_wall_contact_frames",
            False,
        )
        and getattr(
            opts,
            "return_leg_tortuosity_excursion_bin_metric_mode",
            "path_over_max_radius",
        )
        != "path_over_max_radius"
    ):
        raise ValueError(
            "--return-leg-tortuosity-excursion-bin-exclude-wall-contact-frames "
            "requires metric mode path_over_max_radius."
        )

    if (
        getattr(
            opts,
            "return_leg_tortuosity_excursion_bin_binning_mode",
            "absolute_distance",
        )
        == "per_fly_quartile"
        and float(
            getattr(
                opts,
                "return_leg_tortuosity_excursion_bin_top_fraction",
                1.0,
            )
            or 1.0
        )
        != 1.0
    ):
        raise ValueError(
            "--return-leg-tortuosity-excursion-bin-top-fraction must be 1.0 "
            "with per_fly_quartile binning"
        )

    if getattr(opts, "turnback_excursion_bin_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[turnback-excursion-bin] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --turnback-excursion-bin-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    # If between-reward distance hist wants wall-contact exclusion, we must compute wall contact
    if getattr(opts, "btw_rwd_dist_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[btw_rwd_dist_hist] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --btw-rwd-dist-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    # If tortuosity wants wall-contact exclusion, we must compute wall contact
    if getattr(opts, "btw_rwd_tortuosity_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[btw_rwd_tortuosity] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --btw-rwd-tortuosity-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "btw_rwd_tortuosity_mean_swarm_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[btw_rwd_tortuosity_mean_swarm] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --btw-rwd-tortuosity-mean-swarm-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "btw_rwd_tortuosity_wall_scatter_export", None):
        if getattr(opts, "wall", None) is None:
            print(
                f"[btw_rwd_tortuosity_wall_scatter] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --btw-rwd-tortuosity-wall-scatter-export was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "btw_rwd_tortuosity_box_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[btw_rwd_tortuosity_box] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --btw-rwd-tortuosity-box-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    # If RRD wants wall-contact exclusion, we must compute wall contact
    if getattr(opts, "rrd_exclude_wall_contact", False):
        if getattr(opts, "wall", None) is None:
            print(
                f"[rrd] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --rrd-exclude-wall-contact was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "export_wall_contacts_per_sync_bkt_npz", None):
        if getattr(opts, "wall", None) is None:
            print(
                f"[wall-contact] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --export-wall-contacts-per-sync-bkt-npz was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "export_wall_contacts_per_reward_interval_npz", None):
        if getattr(opts, "wall", None) is None:
            print(
                f"[wall-contact] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because --export-wall-contacts-per-sync-bkt-npz was set"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if (
        getattr(opts, "wall_contacts_per_reward_interval_total_bars", False)
        or getattr(opts, "wall_contacts_per_reward_interval_total_export", None)
        or getattr(
            opts,
            "wall_contacts_per_reward_interval_total_episodes_csv",
            None,
        )
    ):
        if getattr(opts, "wall", None) is None:
            print(
                f"[wall-contact] enabling --wall={WALL_CONTACT_DEFAULT_THRESH_STR} "
                "because a wall-contact interval total or provenance export was requested"
            )
            opts.wall = WALL_CONTACT_DEFAULT_THRESH_STR

    if getattr(opts, "export_reward_lv_sli_bundle", None):
        opts.reward_lv = True

    if opts.turn_prob_by_dist:
        opts.turn_prob_by_dist = parse_distances(opts.turn_prob_by_dist)
    if opts.outside_circle_radii:
        opts.outside_circle_radii = parse_distances(opts.outside_circle_radii)

    try:
        corr_xmin, corr_xmax = _parse_axis_limits_arg(
            getattr(opts, "corr_xlim", None), "--corr-xlim"
        )
    except Exception as e:
        raise ValueError(f"Invalid --corr-xlim: {e}") from e
    opts.corr_xlim = None if corr_xmin is None else (corr_xmin, corr_xmax)

    try:
        corr_ymin, corr_ymax = _parse_axis_limits_arg(
            getattr(opts, "corr_ylim", None), "--corr-ylim"
        )
    except Exception as e:
        raise ValueError(f"Invalid --corr-ylim: {e}") from e
    opts.corr_ylim = None if corr_ymin is None else (corr_ymin, corr_ymax)

    try:
        axis_width, axis_height = _parse_axis_size_arg(
            getattr(opts, "standard_plot_axis_size", None),
            "--standard-plot-axis-size",
        )
    except Exception as e:
        raise ValueError(f"Invalid --standard-plot-axis-size: {e}") from e
    opts.standard_plot_axis_size = (
        DEFAULT_PLOT_AXIS_SIZE_INCHES
        if axis_width is None
        else (axis_width, axis_height)
    )

    corr_reward_rate_trn = getattr(opts, "corr_reward_rate_trn", None)
    sli_min_valid = int(getattr(opts, "sli_min_valid_sync_buckets", 3))
    if sli_min_valid < 1:
        raise SystemExit("--sli-min-valid-sync-buckets must be >= 1.")
    corr_sli_min_valid_raw = getattr(
        opts, "corr_sli_min_valid_sync_buckets", None
    )
    if corr_sli_min_valid_raw is not None and int(corr_sli_min_valid_raw) < 1:
        raise SystemExit("--corr-sli-min-valid-sync-buckets must be >= 1.")
    if corr_reward_rate_trn is not None and int(corr_reward_rate_trn) < 1:
        raise SystemExit("--corr-reward-rate-trn must be >= 1.")
    if int(getattr(opts, "corr_reward_rate_first_n_rewards", 0) or 0) < 0:
        raise SystemExit("--corr-reward-rate-first-n-rewards must be >= 0.")
    corr_reward_rate_max_time = getattr(opts, "corr_reward_rate_max_time_to_nth_s", None)
    if corr_reward_rate_max_time is not None and float(corr_reward_rate_max_time) <= 0:
        raise SystemExit("--corr-reward-rate-max-time-to-nth-s must be > 0.")

    if opts.turn_prob_by_dist or opts.outside_circle_radii:
        if opts.contact_geometry == "horizontal" and not opts.turn_prob_by_dist:
            error("--turn-prob-by-dist must be supplied for horizontal geometry")
        if opts.contact_geometry == "circular" and not opts.outside_circle_radii:
            error("--outside-circle-radii must be supplied for circular geometry")

    bw_frac = getattr(opts, "best_worst_fraction", None)
    top_frac = getattr(opts, "top_sli_fraction", None)
    bottom_frac = getattr(opts, "bottom_sli_fraction", None)
    bw_sli = getattr(opts, "best_worst_sli", False)
    sli_set_op = getattr(opts, "sli_set_op", None)

    # Do not allow extremes + composite at the same time: semantics unclear and
    # leads to double-slicing bugs.
    if bw_sli and sli_set_op:
        raise SystemExit(
            "--best-worst-sli and --sli-set-op cannot be used together. "
            "Use only one SLI selection mode."
        )

    # Side-specific fractions inherit from --best-worst-fraction unless explicitly set.
    if top_frac is None and bw_frac is not None:
        top_frac = bw_frac
    if bottom_frac is None and bw_frac is not None:
        bottom_frac = bw_frac

    # Default for best/worst mode: if user asked for it but supplied no fractions,
    # retain historical behavior of 10% top and 10% bottom.
    if bw_sli and top_frac is None and bottom_frac is None:
        top_frac = 0.1
        bottom_frac = 0.1
        bw_frac = 0.1

    # sli-set-op continues to use --best-worst-fraction only, with the same default.
    if sli_set_op and bw_frac is None:
        bw_frac = 0.1
        opts.best_worst_fraction = bw_frac

    # Any SLI fraction option implies --best-worst-sli unless sli-set-op is in use.
    if (
        (
            bw_frac is not None
            or top_frac is not None
            or bottom_frac is not None
        )
        and not bw_sli
        and not sli_set_op
    ):
        print(
            "Warning: --best-worst-fraction / --top-sli-fraction / "
            "--bottom-sli-fraction implies --best-worst-sli."
        )
        opts.best_worst_sli = True
        bw_sli = True

    # Validate fractions
    for opt_name, frac in (
        ("--best-worst-fraction", bw_frac),
        ("--top-sli-fraction", top_frac),
        ("--bottom-sli-fraction", bottom_frac),
    ):
        if frac is not None and not (0 < float(frac) <= 1):
            raise SystemExit(f"{opt_name} must be in the interval (0, 1].")

    # Save normalized effective fractions back onto opts for downstream code.
    opts.top_sli_fraction = top_frac
    opts.bottom_sli_fraction = bottom_frac
    if bw_frac is not None:
        opts.best_worst_fraction = bw_frac

    if getattr(opts, "btw_rwd_dist_top_sli", False):
        if getattr(opts, "btw_rwd_dist_sli_group", None) is None:
            opts.btw_rwd_dist_sli_group = "top"
    if getattr(opts, "reward_count_top_sli", False):
        if getattr(opts, "reward_count_sli_group", None) is None:
            opts.reward_count_sli_group = "top"
    if getattr(opts, "reward_count_total_top_sli", False):
        if getattr(opts, "reward_count_total_sli_group", None) is None:
            opts.reward_count_total_sli_group = "top"

    # - - -
    test()
    log = not (opts.showPlots or opts.showTrackIssues)
    # note: Tee makes plt.show(block=False) not work
    if log:
        util.backup(LOG_FILE)
    with open(LOG_FILE if log else os.devnull, "w", 1) as lf:
        util.writeCommand(lf)
        if log:
            sys.stdout = Tee([sys.stdout, lf])
        analyze()
        if opts.timeit:
            print("Script processing time:", timeit.default_timer() - start_t)
