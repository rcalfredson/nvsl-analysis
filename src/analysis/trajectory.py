# standard libraries
import math

# third-party libraries
import cv2
import matplotlib.pyplot as plt
import numpy as np

# custom modules and constants
from src.analysis.boundary_contact import EllipseToBoundaryDistCalculator
from src.analysis.agarose_boundary_policy import (
    AGAROSE_BOUNDARY_POLICY_HYSTERETIC,
    AGAROSE_BOUNDARY_POLICY_LEGACY,
    normalize_agarose_boundary_policy,
)
from src.utils.common import CT, Xformer, cVsA, flyDesc, writeImage
from src.utils.common_cython import resolveAngles180To360
from src.utils.constants import BORDER_WIDTH, _RDP_PKG
from src.analysis.training import Training
from src.analysis.video_analysis_interface import VideoAnalysisInterface

import src.utils.util as util
from src.utils.util import COL_B, COL_BK, COL_G, COL_O, COL_R, COL_W, COL_Y, COL_Y_D
from src.utils.util import error

CALC_REWARDS_IMG_FILE = "imgs/%s_rewards_fly_%d.png"


class Trajectory:
    """
    A class to represent the trajectory of a fly, including its movements, angles,
    speeds, and interactions with boundaries over time.

    Attributes:
        x, y (np.array): Arrays representing the x and y coordinates of the fly's trajectory.
        w, h, theta (tuple of np.array or None): Width, height, and angle of the fly at each point, if available.
        f (int): Indicates the type of fly (0 for experimental, 1 for yoked control).
        va: VideoAnalysis instance, used for detailed analysis if provided.
        ts (np.array): Timestamps for each point in the trajectory.
        opts (object): Options for processing and analyzing the trajectory.
        _bad (bool): Indicates if the trajectory is considered invalid or problematic.

    Parameters:
        xy (tuple of np.array): Tuple of numpy arrays for x and y coordinates.
        opts (argparse.Namespace): Configuration options for trajectory processing.
        wht (tuple of np.array, optional): Tuple containing width, height, and theta arrays. Defaults to None.
        f (int, optional): Fly type indicator (0 for experimental, 1 for yoked control). Defaults to 0.
        va (VideoAnalysis, optional): VideoAnalysis instance to use for detailed analysis. Defaults to None.
        ts (np.array, optional): Timestamps for each coordinate. Defaults to None.
    """

    JMP_LEN_TH, DIST_TH = 30, 10
    SUSP_FRAC_TH, SUSP_NUM_TH = 0.03, 3
    VEL_A_MIN_D = 3
    _DEBUG = False

    def __init__(self, xy, opts, wht=None, f=0, va=None, ts=None, *,
                 geometry_only=False, separate_theta_gaps=False):
        """
        Initializes the Trajectory object with coordinates, dimensions, and analysis options.
        Processes the trajectory data by interpolating missing points, calculating distances,
        speeds, areas, identifying suspicious jumps, and calculating rewards.
        Optionally, plots issues and chooses orientations based on options provided.
        """
        self.x, self.y = xy
        (self.w, self.h, self.theta) = wht if wht else 3 * (None,)
        self.f, self.va, self.ts = f, va, ts
        self._p("%s fly" % flyDesc(f))
        self.opts = opts
        if (not geometry_only and self._isEmpty()) or (
            geometry_only and not np.isfinite(self.x).any()
        ):
            self._bad = True
            return
        self._setLostFrameThreshold()
        self._interpolate(geometry_only=geometry_only, separate_theta_gaps=separate_theta_gaps)
        if self._bad:
            return
        self._calcDistances()
        if self.va:
            self._calcSpeeds()
        if geometry_only:
            if opts.chooseOrientations:
                self._chooseOrientations()
            return
        if self.va:
            self._calcAreas()
            self._setWalking()
            self._setOnBottom()
        self._suspiciousJumps()
        self._calcRewards()
        if opts.showTrackIssues:
            self._plotIssues()
        if opts.chooseOrientations:
            self._chooseOrientations(separate_theta_gaps=separate_theta_gaps)

    def _setLostFrameThreshold(self):
        """
        Sets the threshold for the maximum proportion of lost frames in the video,
        beyond which the trajectory is marked as "bad".

        By default, the threshold is 0.1. For large-chamber videos—where tracking is
        more likely to lose flies—a higher threshold of 0.5 is used.

        Side effects:
            - Sets the `_max_proportion_lost_fms` attribute based on the chamber type.

        Returns:
            None
        """
        self._max_proportion_lost_fms = 0.1
        if self.va and self.va.ct is CT.large2:
            self._max_proportion_lost_fms = 0.6

    def _p(self, s):
        """
        Prints a message if the VideoAnalysis instance is available.

        Parameters:
            s (str): The message to print.
        """
        if self.va:
            print(s)

    def _isEmpty(self):
        """
        Checks if the trajectory is mostly empty (i.e., contains mostly NaN values).

        Returns:
            bool: True if the trajectory is considered empty, False otherwise. Sets the `_bad`
            attribute to True if the trajectory is empty.
        """
        if np.count_nonzero(np.isnan(self.x)) > 0.99 * len(self.x):
            self._p("  no trajectory")
            self._bad = True
            return True
        return False

    def _interpolate(self, *, geometry_only=False, separate_theta_gaps=False):
        """
        Interpolates missing points in the trajectory where the fly's position is unknown (NaN values).
        This method first identifies regions with missing data and then uses linear interpolation
        to estimate the positions within these regions. It also adjusts for sequences where data
        loss occurs at the beginning of the trajectory and marks the trajectory as bad if the
        proportion of missing data exceeds a certain threshold.

        Side effects:
            - Updates the object's position arrays (x, y, theta) with interpolated values.
            - Sets the `_bad` attribute to True if the proportion of missing data is too high.
            - Adjusts the `trxStartIdx` to account for initial missing data.
        """
        self.nan = np.isnan(self.x)
        self.nanrs = nanrs = util.trueRegions(self.nan)
        self.trxStartIdx = 0
        if len(nanrs) and nanrs[0].start == 0:
            self.trxStartIdx = nanrs[0].stop
            del nanrs[0]
        ls = [r.stop - r.start for r in nanrs]
        lf = sum(ls) / (len(self.x) - self.trxStartIdx)
        self._bad = (
            self.va and lf > self._max_proportion_lost_fms and not self.va.openLoop
            and not geometry_only
        )
        self._p(
            "  lost: number frames: %d (%s)%s"
            % (
                sum(ls),
                "{:.2%}".format(lf),
                (
                    ""
                    if not ls
                    else (
                        " *** bad ***"
                        if self._bad
                        else ", sequence length: avg: %.1f, max: %d"
                        % (np.mean(ls), max(ls))
                    )
                ),
            )
        )
        if self._bad:
            return

        # lost during "on"
        if self.va:
            if self.va.on.size > 0:
                msk, nfon = np.zeros_like(self.x, bool), 2
                for d in range(nfon):
                    on = self.va.on + 1 + d
                    if on.size > 0:
                        msk[on[on < len(msk)]] = True
                nf, nl = np.sum(msk), np.sum(msk & self.nan)
                if nf:
                    print(
                        '    during "on" (%d frames, %d per "on" cmd): %d (%s)'
                        % (nf, nfon, nl, "{:.2%}".format(nl / nf))
                    )
            else:
                print('    No "on" frames detected.')

        self._p("    interpolating...")
        theta_regions = nanrs
        if separate_theta_gaps and self.theta is not None:
            theta_regions = [r for r in util.trueRegions(np.isnan(self.theta)) if r.start > 0]
        if self.theta is not None:
            self._transformAngles()
        self._interpolate_regions((self.x, self.y), nanrs)
        self._interpolate_regions((self.theta,), theta_regions)

    @staticmethod
    def _interpolate_regions(arrays, regions):
        arrays = tuple(a for a in arrays if a is not None)
        for r in regions:
            f, t = r.start, r.stop
            assert f > 0
            for a in arrays:
                a[r] = np.interp(
                    list(range(f, t)),
                    [f - 1, t],
                    [a[f - 1], a[t] if t < len(a) else a[f - 1]],
                )

    def set_wall_contact_distance_centers(self, x, y, backup_x, backup_y):
        """Prepare optional path lengths without changing classical tracking state."""
        restored = np.isfinite(backup_x)
        if not hasattr(self, "d") or not restored.any():
            return
        x = np.where(restored, backup_x, x).astype(np.float64)
        y = np.where(restored, backup_y, y).astype(np.float64)
        regions = (r for r in util.trueRegions(np.isnan(x)) if r.start > 0)
        self._interpolate_regions((x, y), regions)
        steps = self._forward_distances(x, y)
        steps[np.isnan(steps)] = 0
        self.wall_contact_distance_steps = steps

    @staticmethod
    def _forward_distances(x, y):
        steps = np.full_like(x, np.nan, dtype=np.float64)
        steps[:-1] = util.distances((x, y))
        return steps

    def receiveDataByKey(self, data):
        """
        Updates the Trajectory object's attributes based on a dictionary of new data.

        Parameters:
            data (dict): A dictionary where keys correspond to attribute names of the Trajectory
            object and values are the new data to be assigned to these attributes.

        Side effects:
            - Updates the attributes of the Trajectory object with the values provided in `data`.
        """
        for k in data:
            setattr(self, k, data[k])

    # note: self.d is forward-looking (i.e., between current and next position),
    #  self.dBw is backward-looking
    def _calcDistances(self):
        """
        Calculates the distances between consecutive points in the trajectory. It computes both
        forward-looking distances (from current to next position) and backward-looking distances
        (from previous to current position). The method also calculates the mean and standard
        deviation of these distances, excluding NaN values, and updates the trajectory data
        accordingly.

        Side effects:
            - Updates the `d` attribute with forward-looking distances.
            - Updates the `dBw` attribute with backward-looking distances.
            - Computes and stores the mean (`mean_d`) and standard deviation (`std_d`) of the
              forward-looking distances.
        """
        self.d = self._forward_distances(self.x, self.y)
        self.mean_d, self.std_d = np.nanmean(self.d), np.nanstd(self.d)
        self.d[np.isnan(self.d)] = 0
        self.dBw = np.zeros_like(self.x)
        self.dBw[1:] = self.d[:-1]

    def _calcSpeeds(self):
        """
        Calculates the speeds of the fly at each point in the trajectory based on the backward-looking
        distances and the frame rate of the video analysis interface.

        Side effects:
            - Updates the `sp` attribute with calculated speeds for each point in the trajectory.
        """
        self.sp = self.dBw * self.va.fps

    def _calcAreas(self):
        """
        Calculates the areas of the fly's body at each point in the trajectory assuming an elliptical
        body shape. This calculation is not interpolated and directly uses the width and height
        attributes.

        Side effects:
            - Updates the `ar` attribute with calculated areas for each point in the trajectory.
        """
        self.ar = self.w * self.h * np.pi / 4

    def _setWalking(self):
        """
        Determines whether the fly is walking based on a speed threshold. The threshold is set to
        2 mm/s, converted to pixels per second using the pixel per millimeter floor scale from the
        video analysis interface.

        Side effects:
            - Updates the `walking` attribute with a boolean array indicating whether the fly is
              considered to be walking at each point in the trajectory.
        """
        self.pxPerMmFloor = self.va.ct.pxPerMmFloor()
        self.walking = self.sp > 2 * self.pxPerMmFloor  # 2 mm/s * px_per_mm
        # note: could write code to automaticalliy fix c4__2015-09-16__10-15-38.avi
        #  problem (fly resting and tracking problem makes it look like back and
        #  forth jumps).  E.g., resting, movement, flag all immediately following
        #  (resting allowed) movements that match or reverse match this movement
        #  (and the movement itself)

    # notes:
    # * False if data missing
    # * constants for both versions of "on bottom" calculation determined using
    #  _playAnnotatedVideo(), see yanglab Wiki
    # * onBottomPre: current and preceding frames are "on bottom" ("matching"
    #  self.sp)
    # TODO
    # * exclude sidewall for HtL chamber
    # * rename onBottom -> onFloor
    def _setOnBottom(self):
        """
        Determines whether the fly is "on the bottom" of the arena based on its position, area, and
        movements. The criteria for being "on bottom" vary by chamber type (CT) and are based on
        specific constants and conditions detailed in the method's implementation.

        Side effects:
            - Updates the `onBottom` attribute with a boolean array indicating whether the fly is
              considered to be on the bottom at each point in the trajectory.
            - Updates the `onBottomPre` attribute, which considers both the current and preceding
              frames for determining the "on bottom" status.
        """
        if self.va.ct is CT.regular:
            v = 2  # version (1 or 2)
            xf, dx, useMinMax = self.va.xf, 15, True
            xm, ym = xf.t2f((4, 109 + dx)[self.f], 2.5)
            xM, yM = xf.t2f((86 - dx, 191)[self.f], 137)
            xmin, xmax = np.nanmin(self.x), np.nanmax(self.x)
            if useMinMax:
                xm = xmin + dx if self.f == 1 else xm
                xM = xmax - dx if self.f == 0 else xM
            with np.errstate(invalid="ignore"):  # suppress warnings due to NaNs
                onB = (
                    (xm < self.x)
                    & (self.x < xM)
                    & (ym < self.y)
                    & (self.y < yM)
                    & (self.ar < (300 if v == 1 else 310))
                )
            if v == 2:
                onB &= self.d < 30  # exclude jumps
                for s in util.trueRegions(onB):
                    ar = self.ar[s.start : s.stop]
                    mar = np.mean(ar)
                    if mar < 210 or mar < 240 and len(ar) > 2:
                        idxs = np.flatnonzero(ar < 260)  # exclude large start or stop
                        onB[s.start : s.start + idxs[0]] = False
                        onB[s.start + idxs[-1] + 1 : s.stop] = False
                        continue
                    onB[s.start : s.stop] = False
        elif self.va.ct is CT.htl:
            onB = ~self.nan
        elif self.va.ct in (CT.large, CT.large2):
            onB = ~self.nan
        else:
            error("not yet implemented")
        self.onBottom = onB
        self.onBottomPre = np.zeros_like(self.x, dtype=bool)
        self.onBottomPre[1:] = self.onBottom[:-1]
        self.onBottomPre &= self.onBottom
        assert np.count_nonzero(self.onBottom != self.onBottomPre) == len(
            util.trueRegions(self.onBottom)
        )
        if self.va.ct is CT.regular:
            self.dltX = np.abs(self.x - xf.t2fX((86, 109)[self.f]))
            self.dltX2 = np.abs(self.x - (xmin if self.f else xmax))

    def _transformAngles(self):
        """
        Corrects the orientation angle (theta) for cases where OpenCV's fitEllipse method might switch
        the major axis between height and width when the ellipse (representing the fly) is oriented
        towards quadrants I and III. If the height is found to be less than the width for a given frame,
        indicating a potential misidentification of the major axis, this method swaps the height and width
        values and adjusts the orientation angle by adding 90 degrees. This ensures the angle accurately
        represents the fly's orientation relative to its actual shape and direction.

        Side effects:
            - Corrects the `h` (height), `w` (width), and `theta` (orientation angle) attributes of the
              trajectory to accurately reflect the fly's orientation at each point.
        """
        if self.h is None:
            return
        with np.errstate(invalid="ignore"):
            heightLtWidth = np.less(self.h, self.w)
            self.oldH = np.array(self.h)
            self.h = np.where(heightLtWidth, self.w, self.oldH)
            self.w = np.where(heightLtWidth, self.oldH, self.w)
            self.theta = np.where(
                heightLtWidth,
                util.normAngles(self.theta + 90, useRadians=False),
                self.theta,
            )
        self.theta[0 : self.trxStartIdx - 1] = 90

    def _chooseOrientations(self, *, separate_theta_gaps=False):
        """
        Applies the Viterbi algorithm to convert angular orientations from a [0, 180) degree range
        to a [0, 360) degree range, considering the fly's movements to resolve ambiguities in
        orientation. This method is especially useful for ensuring consistency in angular data
        across frames, particularly after transformations that may introduce discontinuities.

        Side effects:
            - Updates the `theta` attribute with angles adjusted to a [0, 360) degree range, providing
              a more accurate representation of the fly's orientation throughout the trajectory.
        """
        if self.h is None:
            return

        # 30 mm / s
        min_jump = (
            30 * self.va.ct.pxPerMmFloor() / self.va.fps if self.va else self.JMP_LEN_TH
        )
        theta_start = self.trxStartIdx
        if separate_theta_gaps and not np.isfinite(self.theta[theta_start]):
            known = np.flatnonzero(np.isfinite(self.theta[theta_start:]))
            if not known.size:
                return
            theta_start += int(known[0])
        self.theta = resolveAngles180To360(
            self.theta, self.x, self.y, theta_start, min_jump
        )

    def _suspiciousJumps(self):
        """
        Identifies and records suspicious jumps in the fly's trajectory based on distance thresholds.
        A jump is considered suspicious if the sum of the distances from the end of one jump to the start
        of the next, and vice versa, is below a certain threshold. The method updates the trajectory's
        status to bad if the fraction and number of suspicious jumps exceed specified thresholds.

        Side effects:
            - Populates the `susp` attribute with indices of suspicious jumps.
            - Updates the `_bad` attribute if the criteria for suspicious activity are met, indicating
              potential issues with the trajectory data.
        """
        self.susp = []
        jis = (self.d > self.JMP_LEN_TH).nonzero()[0]
        # indexes of jump start points; jis+1 gives jump end points
        ns, nj = 0, len(jis)
        for i, ji in enumerate(jis):
            if i > 0:
                pji = jis[i - 1]
                if self._DEBUG and i < 10 and self.f == 1:
                    print(i, ji, self.d[ji - 2 : ji + 2])
                if self.dist(pji + 1, ji) + self.dist(pji, ji + 1) < self.DIST_TH:
                    self.susp.extend((pji, ji))
                    ns += 1
        sf = ns / nj if nj else 0
        self._bad = sf >= self.SUSP_FRAC_TH and ns >= self.SUSP_NUM_TH
        self._p(
            "  long (>%d) jumps: %d, suspicious: %d%s%s"
            % (
                self.JMP_LEN_TH,
                nj,
                ns,
                " ({:.1%})".format(sf) if nj else "",
                " *** bad ***" if self._bad else "",
            )
        )

    def _checkRewards(self, t, en):
        """
        Compares calculated rewards with actual ones for the first fly only, identifying any discrepancies.
        It specifically looks for instances where the video analysis might have dropped frames, resulting
        in mismatches between expected and observed rewards. The method also skips differences of a single
        frame and the last frame of a training session to avoid false positives.

        Parameters:
            t (object): An object containing start and stop times for the analysis period.
            en (np.array): Array of frames where rewards were expected.

        Side effects:
            - Updates the `no_en` and `no_on` attributes with the count of discrepancies between expected
              rewards (en) and observed rewards (on).
            - Optionally displays images highlighting the discrepancies if `showRewardMismatch` option
              is enabled.
        """
        if self.f != 0:  # only for fly 1
            return
        en = util.inRange(en, t.start, t.stop)
        on = self.va._getOn(t)
        if np.array_equal(en, on):
            return
        enS, onS = set(en), set(on)
        sd = np.array(sorted(enS ^ onS))

        # skip 1-frame differences
        d1 = (np.diff(sd) == 1).nonzero()[0]
        sdS = set(np.delete(sd, np.concatenate((d1, d1 + 1))))
        # skip last training frame
        sdS -= {t.stop - 1}

        self.no_en += len(sdS & enS)
        self.no_on += len(sdS & onS)
        if self.opts.showRewardMismatch:
            imgs, hdrs, nr = [], [], 4
            for j, fi in enumerate(sorted(sdS)):
                i1, i2 = fi - 2, fi + 3
                imgs.extend(self._annImgs(i1, i2, show="d"))
                for i in range(i1, i2):
                    if i == fi:
                        hdr = "f %d only %s" % (i, cVsA(fi in enS))
                    else:
                        hdr = "f %+d" % (i - fi)
                        if i == i1 and j % nr == 0:
                            hdr += "  (t %d-%d)" % (t.start, t.stop)
                    hdrs.append(hdr)
                if (j + 1) % nr == 0 or j + 1 == len(sdS):
                    self.rmImNum += 1
                    cv2.imshow(
                        "reward mismatch %d" % self.rmImNum,
                        util.combineImgs(imgs, hdrs=hdrs, nc=i2 - i1)[0],
                    )
                    del imgs[:], hdrs[:]

    def calcRewardsImg(self):
        """
        Generates images illustrating the points at which rewards were either expected or actually occurred,
        for both control and post-experiment phases. The method processes each training session to highlight
        reward entries within specified intervals, appending annotations to differentiate between control
        and post-reward visuals.

        Side effects:
            - Generates and saves annotated images to disk, showing reward occurrences for control
              (ctrl == True) and post-experiment (ctrl == False) phases. The images are saved with
              filenames indicating the control or post status and the fly number.
        """
        for ctrl in (False, True):
            # post rewards shown for ctrl == False
            imgs, hdrs = [], []
            for t in self.va.trns:
                if not hasattr(self, "en"):
                    continue
                en = self.en[ctrl]
                fi, la = (t.start, t.stop) if ctrl else (t.stop, t.postStop)
                en = util.inRange(en, fi, la)
                tSfx = ("" if ctrl else " post") + ", "
                for j, eni in enumerate(en[:2]):
                    i1, i2 = eni - 1, eni + 1
                    imgs.extend(self._annImgs(i1, i2, show="d", ctrl=ctrl))
                    for i in range(i1, i2):
                        hdr = ""
                        if i == i1:
                            hdr = "%sf %+d" % (
                                t.sname() + tSfx if j == 0 else "",
                                i - fi,
                            )
                        elif i == eni:
                            hdr = "enter"
                        hdrs.append(hdr)
            if imgs:
                img = util.combineImgs(
                    imgs, hdrs=hdrs, nc=(i2 - i1) * 2, hdrL=util.basename(self.va.fn)
                )[0]
                fn = CALC_REWARDS_IMG_FILE % ("ctrl" if ctrl else "post", self.f + 1)
                writeImage(fn, img)

    def reward_return_distance_episodes_for_training(
        self,
        *,
        trn,
        return_delta_mm: float = 6.0,
        reward_delta_mm: float = 0.0,
        min_inside_return_frames: int = 1,
        border_width_mm: float = 0.1,
        exclude_wall_contact: bool = False,
        wall_contact_regions=None,  # Optional[Sequence[slice]]
        min_walking_frac: float | None = 0.6,
        debug: bool = False,
        debug_pause_over_mm: float | None = None,
        debug_pause_mode: str = "input",
    ) -> list[dict]:
        """
        Return 'reward return distance' episodes for one training.

        Change vs previous behavior:
        - Distance is computed from all finite frames in the success window [start, reward_entry],
            not just walking frames.
        - Optionally drop success episodes if the fraction of walking frames in the success
            window is below `min_walking_frac` (e.g. 0.6). This is a QC filter.

        Returns:
        List[dict], each like:
            {
            "start": int,
            "stop": int,
            "reward_entry": int|None,
            "success": bool,
            "end_reason": str,  # "enter_reward" | "exit_return" | "trn_end" | "dropped_wall" | "dropped_low_walking"
            "dist": float|None,
            "dropped_wall": bool,
            "dropped_low_walking": bool,
            "walking_frac": float|None,
            }
        """
        episodes: list[dict] = []

        if not self.va:
            return episodes
        if not trn or not trn.isCircle():
            return episodes

        cs = trn.circles(self.f)
        if not cs:
            return episodes

        cx, cy, r_px = cs[0]
        if cx is None or cy is None or r_px is None:
            return episodes
        if np.isnan(cx) or np.isnan(cy) or np.isnan(r_px):
            return episodes

        debug_pause_mode = (debug_pause_mode or "input").strip().lower()

        fctr = float(getattr(self.va.xf, "fctr", 1.0) or 1.0)
        px_per_mm = float(self.va.ct.pxPerMmFloor()) * fctr

        reward_r_px = float(r_px) + float(reward_delta_mm) * px_per_mm
        return_r_px = float(r_px) + float(return_delta_mm) * px_per_mm
        if return_r_px <= reward_r_px:
            return episodes

        border_width_px = float(border_width_mm) * px_per_mm

        t0 = int(trn.start)
        t1 = int(trn.stop)
        if t1 <= t0 + 1:
            return episodes

        xs = self.x[t0:t1]
        ys = self.y[t0:t1]
        good = np.isfinite(xs) & np.isfinite(ys)

        return_states = np.full(t1 - t0, np.nan, dtype=float)
        reward_states = np.full(t1 - t0, np.nan, dtype=float)

        if np.any(good):
            return_states[good] = self.calc_in_circle(
                xs[good], ys[good], cx, cy, return_r_px, border_width_px=border_width_px
            )
            reward_states[good] = self.calc_in_circle(
                xs[good], ys[good], cx, cy, reward_r_px, border_width_px=border_width_px
            )
        in_return = self._hysteretic_circle_inside(return_states)
        in_reward = self._hysteretic_circle_inside(reward_states)

        prev_r = in_return[:-1]
        curr_r = in_return[1:]
        enter_return_idxs = np.where((~prev_r) & curr_r)[0] + 1

        prev_rw = in_reward[:-1]
        curr_rw = in_reward[1:]
        enter_reward_idxs = np.where((~prev_rw) & curr_rw)[0] + 1

        if debug:
            print(
                f"{flyDesc(self.f)} {trn.sname()}: "
                f"reward_r={reward_r_px:.2f}px return_r={return_r_px:.2f}px "
                f"enter_return={len(enter_return_idxs)} enter_reward={len(enter_reward_idxs)}"
            )

        def _slice_start_stop(sl) -> tuple[int, int]:
            a = 0 if getattr(sl, "start", None) is None else int(sl.start)
            b = 0 if getattr(sl, "stop", None) is None else int(sl.stop)
            return a, b

        def _any_wall_overlap(s_abs: int, e_abs: int) -> bool:
            if not wall_contact_regions:
                return False
            s_abs = int(s_abs)
            e_abs = int(e_abs)
            for sl in wall_contact_regions:
                a, b = _slice_start_stop(sl)
                if min(b, e_abs) > max(a, s_abs):
                    return True
            return False

        def _path_dist_px(xw: np.ndarray, yw: np.ndarray) -> float:
            if xw.size < 2:
                return 0.0
            finite = np.isfinite(xw) & np.isfinite(yw)
            if not np.any(finite):
                return 0.0
            dx = np.diff(xw)
            dy = np.diff(yw)
            step_ok = finite[:-1] & finite[1:]
            if not np.any(step_ok):
                return 0.0
            return float(
                np.sum(np.sqrt(dx[step_ok] * dx[step_ok] + dy[step_ok] * dy[step_ok]))
            )

        dropped_too_short = 0
        dropped_empty_window = 0
        dropped_wall = 0
        dropped_low_walking = 0
        n_success = 0

        rw_ptr = 0

        for s_rel in enter_return_idxs:
            N = (
                int(min_inside_return_frames)
                if min_inside_return_frames is not None
                else 1
            )
            if N < 1:
                N = 1
            if s_rel + N > (t1 - t0):
                dropped_too_short += 1
                continue
            if not np.all(in_return[s_rel : s_rel + N]):
                dropped_too_short += 1
                continue

            off = np.where(~in_return[s_rel:])[0]
            if off.size > 0:
                e_rel = s_rel + int(off[0])
            else:
                e_rel = t1 - t0

            if e_rel <= s_rel:
                dropped_empty_window += 1
                continue

            while (
                rw_ptr < len(enter_reward_idxs) and enter_reward_idxs[rw_ptr] <= s_rel
            ):
                rw_ptr += 1

            k_rel = None
            if rw_ptr < len(enter_reward_idxs):
                cand = int(enter_reward_idxs[rw_ptr])
                if cand < e_rel:
                    k_rel = cand

            s_abs = int(t0 + s_rel)

            if k_rel is None:
                episodes.append(
                    {
                        "start": s_abs,
                        "stop": int(t0 + e_rel),
                        "reward_entry": None,
                        "success": False,
                        "end_reason": "exit_return" if e_rel < (t1 - t0) else "trn_end",
                        "dist": None,
                        "dropped_wall": False,
                        "dropped_low_walking": False,
                        "walking_frac": None,
                    }
                )
                continue

            k_abs = int(t0 + k_rel)

            if exclude_wall_contact and wall_contact_regions:
                if _any_wall_overlap(s_abs, k_abs + 1):
                    dropped_wall += 1
                    episodes.append(
                        {
                            "start": s_abs,
                            "stop": k_abs,
                            "reward_entry": k_abs,
                            "success": False,
                            "end_reason": "dropped_wall",
                            "dist": None,
                            "dropped_wall": True,
                            "dropped_low_walking": False,
                            "walking_frac": None,
                        }
                    )
                    continue

            # QC: walking fraction over the success window
            walking_frac = None
            if hasattr(self, "walking") and self.walking is not None and k_abs > s_abs:
                xw = np.asarray(self.x[s_abs : k_abs + 1])
                yw = np.asarray(self.y[s_abs : k_abs + 1])
                w = np.asarray(self.walking[s_abs : k_abs + 1], dtype=bool)
                finite = np.isfinite(xw) & np.isfinite(yw)
                denom = int(np.sum(finite))
                if denom > 0:
                    walking_frac = float(np.sum(w & finite)) / float(denom)
                else:
                    walking_frac = 0.0

                if min_walking_frac is not None and walking_frac < float(
                    min_walking_frac
                ):
                    dropped_low_walking += 1
                    episodes.append(
                        {
                            "start": s_abs,
                            "stop": k_abs,
                            "reward_entry": k_abs,
                            "success": False,
                            "end_reason": "dropped_low_walking",
                            "dist": None,
                            "dropped_wall": False,
                            "dropped_low_walking": True,
                            "walking_frac": walking_frac,
                        }
                    )
                    continue

            # distance over all finite steps (no walking gating)
            if k_abs <= s_abs:
                dist = 0.0
            else:
                dist = _path_dist_px(
                    np.asarray(self.x[s_abs : k_abs + 1]),
                    np.asarray(self.y[s_abs : k_abs + 1]),
                )

            if debug and debug_pause_over_mm is not None:
                dist_mm = dist / px_per_mm if px_per_mm > 0 else float("inf")
                if dist_mm > float(debug_pause_over_mm):
                    msg = (
                        f"[rrd][PAUSE] {flyDesc(self.f)} {trn.sname()} "
                        f"dist={dist_mm:.2f}mm ({dist:.2f}px) > cutoff={float(debug_pause_over_mm):.2f}mm | "
                        f"start_abs={s_abs} reward_abs={k_abs} dur={k_abs - s_abs}"
                    )
                    print(msg)
                    if debug_pause_mode == "pdb":
                        try:
                            import pdb

                            pdb.set_trace()
                        except Exception as e:
                            print(
                                f"[rrd][PAUSE] pdb failed ({e}); falling back to input()."
                            )
                            try:
                                input("[rrd] Press Enter to continue...")
                            except EOFError:
                                print("[rrd][PAUSE] No stdin available; continuing.")
                    else:
                        try:
                            input("[rrd] Press Enter to continue...")
                        except EOFError:
                            print("[rrd][PAUSE] No stdin available; continuing.")

            episodes.append(
                {
                    "start": s_abs,
                    "stop": k_abs,
                    "reward_entry": k_abs,
                    "success": True,
                    "end_reason": "enter_reward",
                    "dist": dist,
                    "dropped_wall": False,
                    "dropped_low_walking": False,
                    "walking_frac": walking_frac,
                }
            )
            n_success += 1

        if debug:
            dists = [
                ep["dist"]
                for ep in episodes
                if ep.get("success") and ep.get("dist") is not None
            ]
            if dists:
                dmin, dmed, dmax = (
                    float(np.min(dists)),
                    float(np.median(dists)),
                    float(np.max(dists)),
                )
            else:
                dmin = dmed = dmax = 0.0

            reasons = {}
            for ep in episodes:
                r = ep.get("end_reason", "unknown")
                reasons[r] = reasons.get(r, 0) + 1

            print(
                f"{flyDesc(self.f)} {trn.sname()}: "
                f"episodes={len(episodes)} successes={n_success} reasons={reasons} "
                f"dropped(short={dropped_too_short}, empty={dropped_empty_window}, "
                f"wall={dropped_wall}, low_walk={dropped_low_walking}) "
                f"dist(px) min/med/max={dmin:.2f}/{dmed:.2f}/{dmax:.2f}"
            )

        return episodes

    def reward_turnback_dual_circle_episodes_for_training(
        self,
        *,
        trn,
        inner_delta_mm: float | None = None,
        outer_delta_mm: float | None = None,
        inner_radius_mm: float | None = None,
        outer_radius_mm: float | None = None,
        border_width_mm: float = 0.1,
        debug: bool = False,
        radius_offset_px: float = 0.0,
    ) -> list[dict]:
        """
        Return dual-circle 'turn-back' episodes around reward circle for one training.

        Episode starts when the fly exits the inner circle and ends at the first observed
        outcome:
          - re-enter inner (success), or
          - exit outer (failure).

        If training ends before either outcome is observed, the episode is right-censored
        and is not returned (excluded from numerator and denominator).
        """
        episodes: list[dict] = []

        if not self.va:
            return episodes
        if not trn or not trn.isCircle():
            return episodes

        cs = trn.circles(self.f)
        if not cs:
            return episodes

        cx, cy, r_px = cs[0]
        if cx is None or cy is None or r_px is None:
            return episodes
        if np.isnan(cx) or np.isnan(cy) or np.isnan(r_px):
            return episodes

        # mm -> px conversion in the same coordinate space as x/y
        fctr = float(getattr(self.va.xf, "fctr", 1.0) or 1.0)
        px_per_mm = float(self.va.ct.pxPerMmFloor()) * fctr
        reward_radius_mm = float(r_px) / float(px_per_mm)
        if inner_radius_mm is None:
            inner_radius_mm = reward_radius_mm + float(inner_delta_mm or 0.0)
        if outer_radius_mm is None:
            outer_radius_mm = reward_radius_mm + float(
                2.0 if outer_delta_mm is None else outer_delta_mm
            )
        inner_r_px = float(inner_radius_mm) * px_per_mm
        outer_r_px = float(outer_radius_mm) * px_per_mm
        if outer_r_px <= inner_r_px:
            return episodes

        inner_border_px = float(border_width_mm) * px_per_mm
        outer_border_px = 0.0

        # training frame bounds
        t0 = int(trn.start)
        t1 = int(trn.stop)
        if t1 <= t0 + 1:
            return episodes

        xs = self.x[t0:t1]
        ys = self.y[t0:t1]
        good = np.isfinite(xs) & np.isfinite(ys)

        def _episodes_for_radii(inner_r_eff_px: float, outer_r_eff_px: float):
            inner_states = np.full(t1 - t0, np.nan, dtype=float)
            outer_states = np.full(t1 - t0, np.nan, dtype=float)
            dist_px = np.full(t1 - t0, np.nan, dtype=float)

            if np.any(good):
                inner_states[good] = self.calc_in_circle(
                    xs[good],
                    ys[good],
                    cx,
                    cy,
                    inner_r_eff_px,
                    border_width_px=inner_border_px,
                )
                outer_states[good] = self.calc_in_circle(
                    xs[good],
                    ys[good],
                    cx,
                    cy,
                    outer_r_eff_px,
                    border_width_px=outer_border_px,
                )
                dist_px[good] = np.hypot(xs[good] - float(cx), ys[good] - float(cy))
            in_inner = self._hysteretic_circle_inside(inner_states)
            in_outer = self._hysteretic_circle_inside(outer_states)

            prev = in_inner[:-1]
            curr = in_inner[1:]
            exit_idxs = np.where(prev & (~curr))[0] + 1
            enter_idxs = np.where((~prev) & curr)[0] + 1

            if debug:
                print(
                    f"{flyDesc(self.f)} {trn.sname()}: "
                    f"inner_r={inner_r_eff_px:.2f}px outer_r={outer_r_eff_px:.2f}px "
                    f"exits={len(exit_idxs)} enters={len(enter_idxs)}"
                )

            episodes_local: list[dict] = []
            dropped_empty_window = 0
            dropped_trn_end_censored = 0

            def _episode_record(
                *,
                start_rel: int,
                stop_rel: int,
                turns_back: bool,
                end_reason: str,
            ) -> dict:
                event_rel = max(int(start_rel), int(stop_rel) - 1)
                start_abs = int(t0 + start_rel)
                stop_abs = int(t0 + stop_rel)
                event_abs = int(t0 + event_rel)
                start_dist_px = (
                    float(dist_px[start_rel])
                    if 0 <= start_rel < dist_px.size and np.isfinite(dist_px[start_rel])
                    else np.nan
                )
                event_dist_px = (
                    float(dist_px[event_rel])
                    if 0 <= event_rel < dist_px.size and np.isfinite(dist_px[event_rel])
                    else np.nan
                )
                return {
                    "start": start_abs,
                    "stop": stop_abs,
                    "event_frame": event_abs,
                    "turns_back": bool(turns_back),
                    "end_reason": end_reason,
                    "reward_cx_px": float(cx),
                    "reward_cy_px": float(cy),
                    "reward_radius_px": float(r_px),
                    "reward_radius_mm": float(reward_radius_mm),
                    "px_per_mm": float(px_per_mm),
                    "inner_radius_px": float(inner_r_eff_px),
                    "outer_radius_px": float(outer_r_eff_px),
                    "inner_radius_mm": float(inner_r_eff_px) / float(px_per_mm),
                    "outer_radius_mm": float(outer_r_eff_px) / float(px_per_mm),
                    "inner_border_px": float(inner_border_px),
                    "outer_border_px": float(outer_border_px),
                    "border_width_mm": float(border_width_mm),
                    "start_x_px": (
                        float(xs[start_rel])
                        if 0 <= start_rel < xs.size and np.isfinite(xs[start_rel])
                        else np.nan
                    ),
                    "start_y_px": (
                        float(ys[start_rel])
                        if 0 <= start_rel < ys.size and np.isfinite(ys[start_rel])
                        else np.nan
                    ),
                    "event_x_px": (
                        float(xs[event_rel])
                        if 0 <= event_rel < xs.size and np.isfinite(xs[event_rel])
                        else np.nan
                    ),
                    "event_y_px": (
                        float(ys[event_rel])
                        if 0 <= event_rel < ys.size and np.isfinite(ys[event_rel])
                        else np.nan
                    ),
                    "start_distance_px": start_dist_px,
                    "event_distance_px": event_dist_px,
                    "start_distance_mm": (
                        float(start_dist_px) / float(px_per_mm)
                        if np.isfinite(start_dist_px)
                        else np.nan
                    ),
                    "event_distance_mm": (
                        float(event_dist_px) / float(px_per_mm)
                        if np.isfinite(event_dist_px)
                        else np.nan
                    ),
                }

            enter_ptr = 0
            for ex in exit_idxs:
                while enter_ptr < len(enter_idxs) and enter_idxs[enter_ptr] <= ex:
                    enter_ptr += 1
                next_enter = (
                    enter_idxs[enter_ptr] if enter_ptr < len(enter_idxs) else None
                )
                search_stop = next_enter if next_enter is not None else (t1 - t0)
                if search_stop <= ex:
                    dropped_empty_window += 1
                    continue

                outer_violation_rel = np.where(~in_outer[ex:search_stop])[0]
                if outer_violation_rel.size > 0:
                    vio = ex + int(outer_violation_rel[0])
                    episodes_local.append(
                        _episode_record(
                            start_rel=int(ex),
                            stop_rel=int(vio + 1),
                            turns_back=False,
                            end_reason="exit_outer",
                        )
                    )
                    continue

                if next_enter is not None:
                    episodes_local.append(
                        _episode_record(
                            start_rel=int(ex),
                            stop_rel=int(next_enter),
                            turns_back=True,
                            end_reason="reenter_inner",
                        )
                    )
                else:
                    dropped_trn_end_censored += 1
                    continue

            n_turn = sum(1 for ep in episodes_local if ep.get("turns_back"))
            stats = dict(
                n_exit=int(exit_idxs.size),
                n_enter=int(enter_idxs.size),
                n_ep=len(episodes_local),
                n_turn=int(n_turn),
                n_fail=len(episodes_local) - int(n_turn),
                dropped_empty=int(dropped_empty_window),
                dropped_censored=int(dropped_trn_end_censored),
            )
            return episodes_local, stats

        inner_r0 = inner_r_px + float(radius_offset_px)
        episodes0, _ = _episodes_for_radii(inner_r0, outer_r_px)

        return episodes0

    def reward_return_probability_episodes_for_training(
        self,
        *,
        trn,
        outer_delta_mm: float | None = None,
        reward_delta_mm: float | None = None,
        outer_radius_mm: float | None = None,
        reward_radius_mm: float | None = None,
        border_width_mm: float = 0.1,
        ctrl: bool = False,
        debug: bool = False,
    ) -> list[dict]:
        """
        Return calculated-reward return episodes for one training at a fixed radius.

        Episode definition:
          - anchor on a calculated reward entry for the selected fly/role
          - start at the first frame after that reward where the fly exits the reward circle
          - success: next calculated reward entry occurs before ever leaving the outer circle
          - failure: first exit from the outer circle before the next calculated reward

        Episodes that never leave the reward circle before the next reward (or training end)
        are ignored because they do not form an excursion. Episodes that leave the reward
        circle but reach training end before either success or failure are right-censored and
        are excluded from the returned list.
        """
        episodes: list[dict] = []

        if not self.va:
            return episodes
        if not trn or not trn.isCircle():
            return episodes

        cs = trn.circles(self.f)
        if not cs:
            return episodes

        cx, cy, r_px = cs[0]
        if cx is None or cy is None or r_px is None:
            return episodes
        if np.isnan(cx) or np.isnan(cy) or np.isnan(r_px):
            return episodes

        reward_entries = np.asarray(
            self.va._getOn(trn, calc=True, ctrl=ctrl, f=self.f), dtype=int
        ).reshape(-1)
        if reward_entries.size == 0:
            return episodes

        fctr = float(getattr(self.va.xf, "fctr", 1.0) or 1.0)
        px_per_mm = float(self.va.ct.pxPerMmFloor()) * fctr
        base_reward_radius_mm = float(r_px) / float(px_per_mm)
        if reward_radius_mm is None:
            reward_radius_mm = base_reward_radius_mm + float(reward_delta_mm or 0.0)
        if outer_radius_mm is None:
            outer_radius_mm = float(reward_radius_mm) + float(outer_delta_mm or 0.0)
        reward_r_px = float(reward_radius_mm) * px_per_mm
        outer_r_px = float(outer_radius_mm) * px_per_mm
        if outer_r_px <= reward_r_px:
            return episodes

        border_width_px = float(border_width_mm) * px_per_mm

        t0 = int(trn.start)
        t1 = int(trn.stop)
        if t1 <= t0 + 1:
            return episodes

        xs = self.x[t0:t1]
        ys = self.y[t0:t1]
        good = np.isfinite(xs) & np.isfinite(ys)

        in_reward = np.zeros(t1 - t0, dtype=bool)
        in_outer = np.zeros(t1 - t0, dtype=bool)
        if np.any(good):
            reward_state = self.calc_in_circle(
                xs[good],
                ys[good],
                cx,
                cy,
                reward_r_px,
                border_width_px=border_width_px,
            )
            outer_state = self.calc_in_circle(
                xs[good],
                ys[good],
                cx,
                cy,
                outer_r_px,
                border_width_px=0.0,
            )
            in_reward[good] = reward_state > 0
            in_outer[good] = outer_state > 0

        reward_entries = reward_entries[(reward_entries >= t0) & (reward_entries < t1)]
        if reward_entries.size == 0:
            return episodes

        if debug:
            print(
                f"{flyDesc(self.f)} {trn.sname()}: "
                f"reward_r={reward_r_px:.2f}px outer_r={outer_r_px:.2f}px "
                f"calc_rewards={len(reward_entries)} ctrl={bool(ctrl)}"
            )

        for i, reward_frame in enumerate(reward_entries):
            reward_rel = int(reward_frame) - t0
            next_reward = (
                int(reward_entries[i + 1]) if i + 1 < reward_entries.size else None
            )
            search_stop_rel = (
                (next_reward - t0) if next_reward is not None else (t1 - t0)
            )
            if search_stop_rel <= reward_rel:
                continue

            exit_rel = reward_rel
            while exit_rel < search_stop_rel and in_reward[exit_rel]:
                exit_rel += 1
            if exit_rel >= search_stop_rel:
                continue

            outer_violation_rel = np.where(~in_outer[exit_rel:search_stop_rel])[0]
            if outer_violation_rel.size > 0:
                vio = exit_rel + int(outer_violation_rel[0])
                episodes.append(
                    {
                        "start": int(t0 + exit_rel),
                        "stop": int(t0 + vio + 1),
                        "reward_entry": next_reward,
                        "returns": False,
                        "end_reason": "exit_outer",
                        "anchor_reward": int(reward_frame),
                    }
                )
                continue

            if next_reward is not None:
                episodes.append(
                    {
                        "start": int(t0 + exit_rel),
                        "stop": int(next_reward),
                        "reward_entry": int(next_reward),
                        "returns": True,
                        "end_reason": "reenter_reward",
                        "anchor_reward": int(reward_frame),
                    }
                )

        return episodes

    def reward_return_excursion_episodes_for_training(
        self,
        *,
        trn,
        reward_delta_mm: float | None = None,
        reward_radius_mm: float | None = None,
        border_width_mm: float = 0.1,
        ctrl: bool = False,
        debug: bool = False,
    ) -> list[dict]:
        """
        Return reward-exit excursions for one training, independent of any outer radius.

        Episode definition:
          - anchor on a calculated reward entry for the selected fly/role
          - start at the first frame after that reward where the fly exits the
            reward circle
          - stop at the next calculated reward entry if one exists, otherwise at
            training end

        Each returned episode includes the observed maximum excursion beyond the
        reward-circle radius, so downstream code can condition on bins of realized
        excursion size instead of re-solving the metric for many fixed thresholds.

        Candidate anchors with no observed exit from the reward circle before the
        next reward (or training end) are ignored because they do not form an
        excursion episode.
        """
        episodes: list[dict] = []

        if not self.va:
            return episodes
        if not trn or not trn.isCircle():
            return episodes

        cs = trn.circles(self.f)
        if not cs:
            return episodes

        cx, cy, r_px = cs[0]
        if cx is None or cy is None or r_px is None:
            return episodes
        if np.isnan(cx) or np.isnan(cy) or np.isnan(r_px):
            return episodes

        reward_entries = np.asarray(
            self.va._getOn(trn, calc=True, ctrl=ctrl, f=self.f), dtype=int
        ).reshape(-1)
        if reward_entries.size == 0:
            return episodes

        fctr = float(getattr(self.va.xf, "fctr", 1.0) or 1.0)
        px_per_mm = float(self.va.ct.pxPerMmFloor()) * fctr
        base_reward_radius_mm = float(r_px) / float(px_per_mm)
        if reward_radius_mm is None:
            reward_radius_mm = base_reward_radius_mm + float(reward_delta_mm or 0.0)
        reward_r_px = float(reward_radius_mm) * px_per_mm
        border_width_px = float(border_width_mm) * px_per_mm

        t0 = int(trn.start)
        t1 = int(trn.stop)
        if t1 <= t0 + 1:
            return episodes

        xs = self.x[t0:t1]
        ys = self.y[t0:t1]
        good = np.isfinite(xs) & np.isfinite(ys)

        in_reward = np.zeros(t1 - t0, dtype=bool)
        dist_px = np.full(t1 - t0, np.nan, dtype=float)
        if np.any(good):
            reward_state = self.calc_in_circle(
                xs[good],
                ys[good],
                cx,
                cy,
                reward_r_px,
                border_width_px=border_width_px,
            )
            in_reward[good] = reward_state > 0
            dist_px[good] = np.hypot(xs[good] - float(cx), ys[good] - float(cy))

        reward_entries = reward_entries[(reward_entries >= t0) & (reward_entries < t1)]
        if reward_entries.size == 0:
            return episodes

        if debug:
            print(
                f"{flyDesc(self.f)} {trn.sname()}: "
                f"reward_r={reward_r_px:.2f}px calc_rewards={len(reward_entries)} "
                f"ctrl={bool(ctrl)}"
            )

        for i, reward_frame in enumerate(reward_entries):
            reward_rel = int(reward_frame) - t0
            next_reward = (
                int(reward_entries[i + 1]) if i + 1 < reward_entries.size else None
            )
            stop_rel = (next_reward - t0) if next_reward is not None else (t1 - t0)
            if stop_rel <= reward_rel:
                continue

            exit_rel = reward_rel
            while exit_rel < stop_rel and in_reward[exit_rel]:
                exit_rel += 1
            if exit_rel >= stop_rel:
                continue

            seg_dist_px = dist_px[exit_rel:stop_rel]
            max_dist_px = np.nan
            max_frame = None
            if seg_dist_px.size > 0 and np.any(np.isfinite(seg_dist_px)):
                try:
                    k = int(np.nanargmax(seg_dist_px))
                except Exception:
                    k = None
                if k is not None and 0 <= k < seg_dist_px.size:
                    max_dist_px = float(seg_dist_px[k])
                    max_frame = int(t0 + exit_rel + k)

            max_dist_mm = (
                float(max_dist_px) / float(px_per_mm)
                if np.isfinite(max_dist_px)
                else np.nan
            )
            max_excursion_mm = (
                max(0.0, float(max_dist_px - reward_r_px)) / float(px_per_mm)
                if np.isfinite(max_dist_px)
                else np.nan
            )

            returns = next_reward is not None
            episodes.append(
                {
                    "start": int(t0 + exit_rel),
                    "stop": int(t0 + stop_rel),
                    "reward_entry": int(next_reward) if next_reward is not None else None,
                    "returns": bool(returns),
                    "end_reason": "reenter_reward" if returns else "training_end",
                    "anchor_reward": int(reward_frame),
                    "max_dist_px": float(max_dist_px) if np.isfinite(max_dist_px) else np.nan,
                    "max_dist_mm": float(max_dist_mm),
                    "max_radius_mm": float(max_dist_mm),
                    "max_excursion_mm": float(max_excursion_mm),
                    "max_dist_frame": max_frame,
                }
            )

        return episodes

    def reward_turnback_excursion_episodes_for_training(
        self,
        *,
        trn,
        inner_delta_mm: float | None = None,
        inner_radius_mm: float | None = None,
        border_width_mm: float = 0.1,
        debug: bool = False,
        radius_offset_px: float = 0.0,
    ) -> list[dict]:
        """
        Return inner-exit turnback excursions for one training, independent of any
        outer radius.

        Episode definition:
          - start at the first frame after an in-inner True -> False transition
          - stop at the next re-entry into the inner circle if one exists,
            otherwise at training end

        Each returned episode includes the observed maximum radial delta beyond the
        reward-circle radius before episode end. Downstream code can then average
        turnback success over bins of outer-circle radii without re-solving the
        metric for many fixed thresholds.

        Episodes that do not re-enter the inner circle before training end are
        returned as training-end-censored excursions.
        """
        episodes: list[dict] = []

        if not self.va:
            return episodes
        if not trn or not trn.isCircle():
            return episodes

        cs = trn.circles(self.f)
        if not cs:
            return episodes

        cx, cy, r_px = cs[0]
        if cx is None or cy is None or r_px is None:
            return episodes
        if np.isnan(cx) or np.isnan(cy) or np.isnan(r_px):
            return episodes

        fctr = float(getattr(self.va.xf, "fctr", 1.0) or 1.0)
        px_per_mm = float(self.va.ct.pxPerMmFloor()) * fctr
        reward_radius_mm = float(r_px) / float(px_per_mm)
        if inner_radius_mm is None:
            inner_radius_mm = reward_radius_mm + float(inner_delta_mm or 0.0)
        inner_r_px = float(inner_radius_mm) * px_per_mm + float(radius_offset_px)
        inner_border_px = float(border_width_mm) * px_per_mm

        t0 = int(trn.start)
        t1 = int(trn.stop)
        if t1 <= t0 + 1:
            return episodes

        xs = self.x[t0:t1]
        ys = self.y[t0:t1]
        good = np.isfinite(xs) & np.isfinite(ys)

        inner_states = np.full(t1 - t0, np.nan, dtype=float)
        dist_px = np.full(t1 - t0, np.nan, dtype=float)
        if np.any(good):
            inner_states[good] = self.calc_in_circle(
                xs[good],
                ys[good],
                cx,
                cy,
                inner_r_px,
                border_width_px=inner_border_px,
            )
            dist_px[good] = np.hypot(xs[good] - float(cx), ys[good] - float(cy))
        in_inner = self._hysteretic_circle_inside(inner_states)

        prev = in_inner[:-1]
        curr = in_inner[1:]
        exit_idxs = np.where(prev & (~curr))[0] + 1
        enter_idxs = np.where((~prev) & curr)[0] + 1

        if debug:
            print(
                f"{flyDesc(self.f)} {trn.sname()}: "
                f"inner_r={inner_r_px:.2f}px exits={len(exit_idxs)} "
                f"enters={len(enter_idxs)}"
            )

        enter_ptr = 0
        for ex in exit_idxs:
            while enter_ptr < len(enter_idxs) and enter_idxs[enter_ptr] <= ex:
                enter_ptr += 1
            next_enter = enter_idxs[enter_ptr] if enter_ptr < len(enter_idxs) else None
            stop_rel = next_enter if next_enter is not None else (t1 - t0)
            if stop_rel <= ex:
                continue

            seg_dist_px = dist_px[ex:stop_rel]
            max_dist_px = np.nan
            max_frame = None
            if seg_dist_px.size > 0 and np.any(np.isfinite(seg_dist_px)):
                try:
                    k = int(np.nanargmax(seg_dist_px))
                except Exception:
                    k = None
                if k is not None and 0 <= k < seg_dist_px.size:
                    max_dist_px = float(seg_dist_px[k])
                    max_frame = int(t0 + ex + k)

            max_dist_mm = (
                float(max_dist_px) / float(px_per_mm)
                if np.isfinite(max_dist_px)
                else np.nan
            )
            max_outer_delta_mm = (
                max(0.0, float(max_dist_px - float(r_px))) / float(px_per_mm)
                if np.isfinite(max_dist_px)
                else np.nan
            )
            effective_inner_delta_mm = max(
                0.0,
                (
                    (
                        float(inner_r_px) - float(r_px)
                    )
                    / float(px_per_mm)
                ),
            )
            effective_inner_radius_mm = float(inner_r_px) / float(px_per_mm)

            turns_back = next_enter is not None
            episodes.append(
                {
                    "start": int(t0 + ex),
                    "stop": int(t0 + stop_rel),
                    "turns_back": bool(turns_back),
                    "end_reason": "reenter_inner" if turns_back else "training_end",
                    "max_dist_px": float(max_dist_px) if np.isfinite(max_dist_px) else np.nan,
                    "max_dist_mm": float(max_dist_mm),
                    "max_outer_radius_mm": float(max_dist_mm),
                    "max_outer_delta_mm": float(max_outer_delta_mm),
                    "effective_inner_radius_mm": float(effective_inner_radius_mm),
                    "effective_inner_delta_mm": float(effective_inner_delta_mm),
                    "max_dist_frame": max_frame,
                }
            )

        return episodes

    def calc_agarose_dual_circle_episodes(
        self,
        delta_mm=0.5,
        debug=False,
        center_rotation_deg=0.0,
        inner_radius_offset_mm=0.0,
        centers_override=None,
        site_labels=None,
        frame_range=None,
        boundary_policy=AGAROSE_BOUNDARY_POLICY_HYSTERETIC,
    ):
        """
        Identify 'dual-circle' agarose avoidance episodes for this fly.

        An episode is defined as a contiguous period when the fly is inside an
        outer circle concentric with an agarose well, with both entry and exit
        observed within the trajectory. It is classified as
        'avoidance' if the fly never enters the concentric inner analysis circle
        during that episode. ``boundary_policy='legacy'`` reproduces the
        pre-2026-07-29 classification: the 0.1 mm border on both circles counts
        as inside and no boundary state is latched.

        Results are stored in:
            self.agarose_dual_circle_episodes: list of dicts with keys
                'start': int (absolute frame index, inclusive)
                'stop': int  (absolute frame index, exclusive)
                'avoids_inner': bool
        """
        self.agarose_dual_circle_episodes = []

        # Need VideoAnalysis context and large-chamber arena with wells
        if not self.va:
            return
        if getattr(self.va, "ct", None) is None:
            return
        # Only defined for large chambers
        if self.va.ct not in (CT.large, CT.large2):
            return

        wells = self.va.ct.arenaWells(self.va.xf, self.va.trxf[self.f])
        if wells is None:
            if debug:
                print(f"{flyDesc(self.f)}: arenaWells returned None")
            return

        nominal_agarose_radius_px, physical_centers = wells
        nominal_agarose_radius_px = float(nominal_agarose_radius_px)
        floor_tl, floor_br = self.va.ct.floor(self.va.xf, f=self.va.trxf[self.f])
        arena_cx = 0.5 * (float(floor_tl[0]) + float(floor_br[0]))
        arena_cy = 0.5 * (float(floor_tl[1]) + float(floor_br[1]))

        # A non-zero rotation defines a spatial negative control.  Rotate the
        # complete four-site geometry rigidly around the arena center so every
        # virtual site retains the same center-relative distance and circle
        # radii as its corresponding physical agarose well.  For the cardinal
        # four-well layout, 45 degrees places the sites midway between wells.
        center_rotation_deg = float(center_rotation_deg)
        if not np.isfinite(center_rotation_deg):
            raise ValueError("center_rotation_deg must be finite")
        if centers_override is not None:
            centers = tuple(
                (float(center[0]), float(center[1])) for center in centers_override
            )
        elif center_rotation_deg % 360.0:
            theta = math.radians(center_rotation_deg)
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            centers = tuple(
                (
                    arena_cx + cos_t * (float(cx) - arena_cx) - sin_t * (float(cy) - arena_cy),
                    arena_cy + sin_t * (float(cx) - arena_cx) + cos_t * (float(cy) - arena_cy),
                )
                for cx, cy in physical_centers
            )
        else:
            centers = tuple(physical_centers)

        if site_labels is None:
            label_prefix = (
                "virtual_site"
                if centers_override is not None or center_rotation_deg % 360.0
                else "well"
            )
            site_labels = tuple(
                f"{label_prefix}{idx + 1}" for idx in range(len(centers))
            )
        else:
            site_labels = tuple(str(label) for label in site_labels)
            if len(site_labels) != len(centers):
                raise ValueError("site_labels must have one label per center")

        nominal_centers = tuple(
            (float(cx), float(cy)) for cx, cy in centers
        )
        px_per_mm = self.va.ct.pxPerMmFloor() * self.va.xf.fctr
        inner_radius_offset_mm = float(inner_radius_offset_mm)
        delta_mm = float(delta_mm)
        boundary_policy = normalize_agarose_boundary_policy(boundary_policy)
        if not np.isfinite(inner_radius_offset_mm) or inner_radius_offset_mm < 0:
            raise ValueError("inner_radius_offset_mm must be finite and nonnegative")
        if not np.isfinite(delta_mm) or delta_mm <= inner_radius_offset_mm:
            raise ValueError(
                "delta_mm must be finite and greater than inner_radius_offset_mm"
            )
        inner_radius_px = (
            nominal_agarose_radius_px + inner_radius_offset_mm * px_per_mm
        )
        outer_radius_px = nominal_agarose_radius_px + delta_mm * px_per_mm
        self.agarose_dual_circle_geometry = {
            "center_rotation_deg": center_rotation_deg,
            "inner_radius_offset_mm": inner_radius_offset_mm,
            "outer_radius_offset_mm": delta_mm,
            "nominal_centers_px": nominal_centers,
            "centers_px": centers,
            "nominal_agarose_radius_px": nominal_agarose_radius_px,
            "inner_radius_px": inner_radius_px,
            "outer_radius_px": outer_radius_px,
            "site_labels": site_labels,
            "boundary_policy": boundary_policy,
        }
        # Under the current policy, outer-boundary hysteresis prevents tracking
        # noise from splitting one approach into several short episodes.  The
        # inner boundary only classifies an existing episode as contact/avoidance,
        # so that policy keeps the inner boundary sharp.
        border_width_px = 0.1 * px_per_mm
        inner_border_width_px = (
            border_width_px
            if boundary_policy == AGAROSE_BOUNDARY_POLICY_LEGACY
            else 0.0
        )

        if debug:
            print(
                f"{flyDesc(self.f)}: inner r = {inner_radius_px:.2f}px, "
                f"outer r = {outer_radius_px:.2f}px (Δ={delta_mm} mm)"
            )
            print(f"{flyDesc(self.f)}: wells centers = {centers}")

        # Global per-frame flags: inside ANY outer well / ANY inner well
        n_frames = len(self.x)
        in_outer = np.zeros(n_frames, dtype=bool)
        in_inner = np.zeros(n_frames, dtype=bool)
        outer_by_well = []
        inner_by_well = []
        well_labels = []
        active_frames = None
        if frame_range is not None:
            frame_start, frame_stop = (int(value) for value in frame_range)
            if frame_start < 0 or frame_stop > n_frames or frame_start >= frame_stop:
                raise ValueError(
                    "frame_range must be a nonempty interval within the trajectory"
                )
            active_frames = np.zeros(n_frames, dtype=bool)
            active_frames[frame_start:frame_stop] = True

        # Combine across all wells by OR-ing
        for wi, (cx, cy) in enumerate(centers):
            if np.isnan(cx) or np.isnan(cy):
                continue
            # Outer circle
            outer_state = self.calc_in_circle(
                self.x,
                self.y,
                cx,
                cy,
                outer_radius_px,
                border_width_px=border_width_px,
            )
            # Inner analysis circle (optionally offset from the agarose boundary)
            inner_state = self.calc_in_circle(
                self.x,
                self.y,
                cx,
                cy,
                inner_radius_px,
                border_width_px=inner_border_width_px,
            )

            if boundary_policy == AGAROSE_BOUNDARY_POLICY_LEGACY:
                # This intentionally retains the exact pre-2026-07-29 behavior:
                # border samples count as inside and lost samples classify as
                # outside because calc_in_circle returns state 0 for NaN inputs.
                outer_mask = np.asarray(outer_state) > 0
                inner_mask = np.asarray(inner_state) > 0
            else:
                finite = np.isfinite(self.x) & np.isfinite(self.y)
                outer_state = np.asarray(outer_state, dtype=float)
                inner_state = np.asarray(inner_state, dtype=float)
                outer_state[~finite] = np.nan
                inner_state[~finite] = np.nan
                outer_mask = self._hysteretic_circle_inside(outer_state)
                inner_mask = self._hysteretic_circle_inside(inner_state)
            if active_frames is not None:
                outer_mask &= active_frames
                inner_mask &= active_frames

            in_outer |= outer_mask
            in_inner |= inner_mask
            outer_by_well.append(outer_mask)
            inner_by_well.append(inner_mask)
            well_labels.append(site_labels[wi])

        # Find contiguous regions where in_outer is True
        outer_regions = util.trueRegions(in_outer)

        episodes = []
        for sl in outer_regions:
            start, stop = sl.start, sl.stop  # [start, stop)
            if start is None or stop is None:
                continue
            # Intervals touching a trajectory endpoint lack an observed entry
            # or exit. These are trajectory bounds, not analysis-period bounds.
            if start == 0 or stop == n_frames:
                continue
            # Did we ever enter the inner circle during this outer episode?
            has_inner = np.any(in_inner[start:stop])
            start_well_labels = tuple(
                lab for lab, outer_mask in zip(well_labels, outer_by_well) if outer_mask[start]
            )
            inner_well_labels = tuple(
                lab
                for lab, inner_mask in zip(well_labels, inner_by_well)
                if np.any(inner_mask[start:stop])
            )
            outer_well_labels = tuple(
                lab
                for lab, outer_mask in zip(well_labels, outer_by_well)
                if np.any(outer_mask[start:stop])
            )
            entry_x, entry_y = float(self.x[start]), float(self.y[start])
            entry_outer_intersections = []
            for lab, (cx, cy), outer_mask in zip(
                well_labels, centers, outer_by_well
            ):
                if not outer_mask[start]:
                    continue
                center = np.asarray((cx, cy), dtype=float)
                post_entry = np.asarray((entry_x, entry_y), dtype=float)
                boundary_point = None
                boundary_method = "radial_projection"
                if start > 0:
                    pre_entry = np.asarray(
                        (float(self.x[start - 1]), float(self.y[start - 1])),
                        dtype=float,
                    )
                    if np.all(np.isfinite(pre_entry)):
                        segment = post_entry - pre_entry
                        qa = float(np.dot(segment, segment))
                        qb = 2.0 * float(np.dot(pre_entry - center, segment))
                        qc = float(
                            np.dot(pre_entry - center, pre_entry - center)
                            - outer_radius_px**2
                        )
                        discriminant = qb**2 - 4.0 * qa * qc
                        if qa > 0 and discriminant >= 0:
                            sqrt_disc = math.sqrt(max(0.0, discriminant))
                            roots = (
                                (-qb - sqrt_disc) / (2.0 * qa),
                                (-qb + sqrt_disc) / (2.0 * qa),
                            )
                            valid_roots = [
                                root for root in roots if 0.0 <= root <= 1.0
                            ]
                            if valid_roots:
                                boundary_point = pre_entry + min(valid_roots) * segment
                                boundary_method = "segment_intersection"
                if boundary_point is None:
                    radial = post_entry - center
                    radial_norm = float(np.linalg.norm(radial))
                    if radial_norm > 0:
                        boundary_point = center + outer_radius_px * radial / radial_norm
                if boundary_point is not None:
                    entry_outer_intersections.append(
                        (
                            lab,
                            float(boundary_point[0]),
                            float(boundary_point[1]),
                            boundary_method,
                        )
                    )
            entry_wall_alignments = []
            for lab, (cx, cy), outer_mask in zip(
                well_labels, centers, outer_by_well
            ):
                if not outer_mask[start]:
                    continue
                entry_vec = np.asarray((entry_x - cx, entry_y - cy), dtype=float)
                outward_vec = np.asarray(
                    (float(cx) - arena_cx, float(cy) - arena_cy), dtype=float
                )
                denom = float(np.linalg.norm(entry_vec) * np.linalg.norm(outward_vec))
                alignment = (
                    float(np.dot(entry_vec, outward_vec) / denom)
                    if denom > 0
                    else np.nan
                )
                entry_wall_alignments.append((lab, alignment))
            finite_alignments = [
                score for _lab, score in entry_wall_alignments if np.isfinite(score)
            ]
            entry_wall_alignment = (
                float(max(finite_alignments)) if finite_alignments else np.nan
            )
            wall_facing_entry = bool(
                np.isfinite(entry_wall_alignment) and entry_wall_alignment > 0.0
            )
            entered_inner_frame = None
            if has_inner:
                inner_idxs = np.flatnonzero(in_inner[start:stop])
                if inner_idxs.size:
                    entered_inner_frame = int(start + inner_idxs[0])

            episodes.append(
                {
                    "start": int(start),
                    "stop": int(stop),
                    "avoids_inner": not bool(has_inner),
                    "entered_inner_frame": entered_inner_frame,
                    "start_well_labels": start_well_labels,
                    "inner_well_labels": inner_well_labels,
                    "all_outer_well_labels": outer_well_labels,
                    "all_inner_well_labels": inner_well_labels,
                    "entry_wall_alignment": entry_wall_alignment,
                    "entry_wall_alignments": tuple(entry_wall_alignments),
                    "wall_facing_entry": wall_facing_entry,
                    "entry_point": (entry_x, entry_y),
                    "entry_outer_intersections": tuple(entry_outer_intersections),
                }
            )

            if debug:
                print(
                    f"[{flyDesc(self.f)}] episode {start}-{stop}: "
                    f"{'AVOID' if not has_inner else 'CONTACT'}"
                )
        self.agarose_dual_circle_episodes = episodes

    def _calcPercentInCircle(self, t, inC, inCPre=None):
        bl_3_min = self.va._min2f(3)
        bl_10_min = self.va._min2f(10)
        bl_1_min = self.va._min2f(1)
        bl_2_min = self.va._min2f(2)

        inCRngs, nanRngs = self._append_pct_circle_pre_ranges(
            t, inC, inCPre, bl_3_min, bl_10_min
        )
        inC_custom, inCPre_custom = self._calculate_custom_circle(t, inCPre)

        self._append_pct_circle_post_ranges(
            t, inC, inCRngs, nanRngs, bl_1_min, bl_2_min
        )

        if t.n == 1 and inCPre is not None:
            inCRngs.insert(2, inCPre)
            nanRngs.insert(2, slice(self.va.startPre, t.start))
        elif t.n == len(self.va.trns):
            inCRngs.append(inC[t.stop - t.start :])
            nanRngs.append(slice(t.stop, t.postStop))

        self._calculate_circle_percentages_for_ranges(
            t, inCRngs, nanRngs, inC_custom, inCPre_custom, bl_3_min
        )

    def _append_pct_circle_pre_ranges(self, t, inC, inCPre, bl_3_min, bl_10_min):
        inCRngs = [inC[0 : t.stop - t.start]]
        nanRngs = [slice(t.start, t.stop)]

        if t.n == 1 and inCPre is not None:
            pre_len = len(inCPre)

            # First available portion of pre-training, capped at 3 minutes.
            # Use the same effective length for the validity-mask slice so
            # recordings with a shorter pre period remain aligned.
            first_len = min(bl_3_min, pre_len)
            inCRngs.insert(0, inCPre[:first_len])
            nanRngs.insert(
                0, slice(self.va.startPre, self.va.startPre + first_len)
            )

            # Final available portion of pre-training, capped at 10 minutes.
            last_len = min(bl_10_min, pre_len)
            inCRngs.insert(1, inCPre[pre_len - last_len :])
            nanRngs.insert(1, slice(t.start - last_len, t.start))

        return inCRngs, nanRngs

    def _calculate_custom_circle(self, t, inCPre):
        if self.opts.pctTimeCircleRad:
            customRad = util.intR(
                self.opts.pctTimeCircleRad * self.va.ct.pxPerMmFloor() * self.va.xf.fctr
            )
            x, y = self.xy(t.start, t.postStop)
            cx, cy, r = t.circles(self.f)[0]  # Original reward circle
            inC_custom = self.calc_in_circle(x, y, cx, cy, customRad)
            if t.n == 1 and inCPre is not None:
                x_pre, y_pre = self.xy(self.va.startPre, t.start)
                inCPre_custom = self.calc_in_circle(x_pre, y_pre, cx, cy, customRad)
            else:
                inCPre_custom = None
        else:
            inC_custom = None
            inCPre_custom = None

        return inC_custom, inCPre_custom

    def _append_pct_circle_post_ranges(
        self, t, inC, inCRngs, nanRngs, bl_1_min, bl_2_min
    ):
        startPost = t.stop

        # Add ranges for first 1 minute and first 2 minutes of the post period
        inCRngs.append(inC[startPost - t.start : startPost - t.start + bl_1_min])
        nanRngs.append(slice(startPost, startPost + bl_1_min))
        inCRngs.append(inC[startPost - t.start : startPost - t.start + bl_2_min])
        nanRngs.append(slice(startPost, startPost + bl_2_min))

        # Existing post-buckets for each training
        bl = self.va._min2f(self.opts.postBucketLenMin)
        for _ in range(2):
            inCRngs.append(inC[startPost - t.start : startPost - t.start + bl])
            nanRngs.append(slice(startPost, startPost + bl))
            startPost += bl

    def _calculate_circle_percentages_for_ranges(
        self, t, inCRngs, nanRngs, inC_custom, inCPre_custom, bl_3_min
    ):
        for j, inCRng in enumerate(inCRngs):
            frame_range = nanRngs[j]
            valid = np.isfinite(self.x[frame_range]) & np.isfinite(
                self.y[frame_range]
            )
            if np.any(valid):
                pctInOriginalCircle = self._fraction_inside_circle(inCRng, valid)
                self.pctInC["rwd"].append(pctInOriginalCircle)

                if inC_custom is not None:
                    if t.n == 1:
                        if (
                            j == 0 and inCPre_custom is not None
                        ):  # First 3 minutes of pre-training
                            custom_range = inCPre_custom[:bl_3_min]
                        elif (
                            j == 1 and inCPre_custom is not None
                        ):  # Final 10 minutes of pre-training
                            bl_10_min = len(inCRng)  # Length of the last 10 minutes
                            custom_range = inCPre_custom[-bl_10_min:]
                        elif (
                            j == 2 and inCPre_custom is not None
                        ):  # Entire pre-training period
                            custom_range = inCPre_custom
                        else:  # Post-training and custom timeframes
                            custom_range = inC_custom[
                                nanRngs[j].start
                                - t.start : nanRngs[j].stop
                                - t.start
                            ]
                    else:
                        # Post-training and other periods for non-pre-training
                        custom_range = inC_custom[
                            nanRngs[j].start
                            - t.start : nanRngs[j].stop
                            - t.start
                        ]
                    pctInCustomCircle = self._fraction_inside_circle(
                        custom_range, valid
                    )
                    self.pctInC["custom"].append(pctInCustomCircle)
            else:
                self.pctInC["rwd"].append(np.nan)
                if inC_custom is not None:
                    self.pctInC["custom"].append(np.nan)

    @staticmethod
    def _fraction_inside_circle(circle_states, valid):
        circle_states = np.asarray(circle_states)
        valid = np.asarray(valid, dtype=bool)
        if circle_states.shape != valid.shape:
            raise ValueError(
                "Circle-state and valid-frame masks must have matching shapes."
            )
        denominator = np.count_nonzero(valid)
        if denominator == 0:
            return np.nan
        return np.count_nonzero((circle_states == 2) & valid) / denominator

    @staticmethod
    def _hysteretic_circle_inside(circle_states):
        """
        Convert inside/border/outside circle states to a latched inside mask.

        Stable states are 2 (inside the nominal radius) and 0 (outside the
        outer edge of the border). State 1 and non-finite samples retain the
        preceding stable state. Samples before the first stable state remain
        outside/unknown.
        """
        states = np.asarray(circle_states)
        if states.ndim != 1:
            raise ValueError("Circle states must be one-dimensional.")
        if states.size == 0:
            return np.zeros(0, dtype=bool)

        stable_values = np.full(states.size, -1, dtype=np.int8)
        stable_values[states == 0] = 0
        stable_values[states == 2] = 1

        sample_idxs = np.arange(states.size)
        stable_idxs = np.where(stable_values >= 0, sample_idxs, -1)
        last_stable_idxs = np.maximum.accumulate(stable_idxs)

        inside = np.zeros(states.size, dtype=bool)
        known = last_stable_idxs >= 0
        inside[known] = stable_values[last_stable_idxs[known]] == 1
        return inside

    @staticmethod
    def _calcEnEx(inC, start, mode="en"):
        """
        Calculates the indices of frames where the fly enters (mode="en") or exits (mode="ex") the reward
        circle, based on transitions in the fly's position relative to the circle's border.

        Parameters:
            inC (np.array): An array indicating the fly's position relative to the reward circle for each frame,
                            where 0 represents outside, 1 on the border, and 2 inside the border.
            start (int): The index of the first frame in `inC` to consider in the calculations.
            mode (str, optional): Specifies the mode of calculation, either "en" for entries or "ex" for exits.
                                  Default is "en".

        Returns:
            np.array: An array of indices (adjusted for the start index) where entries or exits occur,
                      depending on the specified mode.

        Note:
            The method is static and does not modify the state of the object.
        """
        idxs = np.arange(len(inC))[inC != 1]
        sign = 1 if mode == "en" else -1
        return idxs[np.flatnonzero(np.diff(inC[inC != 1]) == sign * 2) + 1] + start

    def calc_in_circle(self, x, y, cx, cy, r, border_width_px=BORDER_WIDTH):
        """
        Calculates the position of the fly relative to a circle defined by its center and radius.

        Parameters:
            x, y : arrays of positions
            cx, cy : circle center
            r : radius (px)
            border_width_px : thickness of border region (px)
        """
        dc = np.linalg.norm([x - cx, y - cy], axis=0)
        inC = (dc < r).astype(int) + (dc < r + border_width_px)
        return inC

    def _calcOutsideCirclePeriods(self, debug=False):
        """
        Calculates the duration of periods when the fly is outside a series of circles of increasing
        radius, concentric with the reward circle, and outputs summary statistics for manual checks.
        """
        if not self.va or not self.va.circle or self.bad():
            return

        # Convert wall contact regions into a set of frames for quick lookup
        wall_contact_frames = set()
        for region in self.boundary_event_stats["wall"]["all"]["edge"][
            "boundary_contact_regions"
        ]:
            wall_contact_frames.update(range(region.start, region.stop))
        print(f"{flyDesc(self.f)}")

        if debug:
            print(
                f"[INFO] Wall contact frames (total {len(wall_contact_frames)}):",
                sorted(wall_contact_frames),
            )

        radii_mm = self.opts.outside_circle_radii  # Radii in mm
        # Convert radii from mm to pixels
        radii_px = [el * self.va.ct.pxPerMmFloor() * self.va.xf.fctr for el in radii_mm]

        self.boundary_event_stats.setdefault("circle", {}).setdefault(
            "ctr", {}
        ).setdefault("ctr", {})

        if debug:
            print(f"[INFO] Radii (mm): {radii_mm}")
            print(f"[INFO] Radii (px): {radii_px}")

        outside_durations = []

        def calculate_durations(ex_evts, en_evts, trn_idx, fly_type):
            """Helper function to calculate valid durations."""
            valid_pairs = []
            i, j = 0, 0

            if debug:
                print(
                    f"[DEBUG] [Training Index: {trn_idx}, Fly Type: {self.f}] Start of calculate_durations."
                )
                print(
                    f"[DEBUG] [Training Index: {trn_idx}, Fly Type: {self.f}] Exit events:",
                    ex_evts,
                )
                print(
                    f"[DEBUG] [Training Index: {trn_idx}, Fly Type: {self.f}] Entry events:",
                    en_evts,
                )

            while i < len(ex_evts) and j < len(en_evts):
                if ex_evts[i] < en_evts[j]:
                    if not any(
                        frame in wall_contact_frames
                        for frame in range(ex_evts[i], en_evts[j])
                    ):
                        valid_pairs.append((ex_evts[i], en_evts[j]))
                    elif debug:
                        print(
                            f"[DEBUG] [Training Index: {trn_idx}, Fly Type: {self.f}] Skipped due to wall contact between {ex_evts[i]} and {en_evts[j]}"
                        )
                    i += 1
                    j += 1
                else:
                    j += 1

            if debug:
                print(
                    f"[DEBUG] [Training Index: {trn_idx}, Fly Type: {self.f}] Valid exit-entry pairs:",
                    valid_pairs,
                )

            durations = [en - ex for ex, en in valid_pairs if en - ex > 0]

            if debug:
                print(
                    f"[DEBUG] [Training Index: {trn_idx}, Fly Type: {self.f}] Durations:",
                    durations,
                )
                print(
                    f"[DEBUG] [Training Index: {trn_idx}, Fly Type: {self.f}] Mean duration:",
                    np.mean(durations) if durations else "N/A",
                )

            return durations

        circle_stats = (
            self.boundary_event_stats.setdefault("circle", {})
            .setdefault("ctr", {})
            .setdefault("ctr", {})
        )

        for r_mm, r_px in zip(radii_mm, radii_px):
            if r_mm not in circle_stats:  # first time we see this radius
                circle_stats[r_mm] = {
                    "boundary_contact": np.zeros(len(self.x), dtype=bool),
                    "original_boundary_contact": np.zeros(len(self.x), dtype=bool),
                    "boundary_contact_regions": [],  # list of slices
                    "contact_start_idxs": np.array([], dtype=int),
                    "training_ranges": [],
                    "circle_radius_px": r_px,
                    # turns will be filled later
                }

        for t_idx, t in enumerate(self.va.trns):
            start = t.start if t.n > 1 else self.va.startPre
            cx, cy, r_smallest = list(t.circles(self.f))[0]

            if debug:
                print(
                    f"[INFO] Training session: {t.n}, Start frame: {start}, Circle center: ({cx}, {cy}), Smallest radius: {r_smallest}"
                )

            if t.n == 1:
                outside_durations.append(
                    {r_mm: [] for r_mm in radii_mm}
                )  # For pre-training
                outside_durations.append(
                    {r_mm: [] for r_mm in radii_mm}
                )  # For training 1
            else:
                outside_durations.append(
                    {r_mm: [] for r_mm in radii_mm}
                )  # For other training periods

            x, y = self.xy(start, t.postStop)
            for r_mm, r_px in zip(radii_mm, radii_px):
                inC = self.calc_in_circle(x, y, cx, cy, r_px)

                contact = ~self._hysteretic_circle_inside(inC)
                regions = util.trueRegions(contact)
                if regions and regions[0].start == 0:
                    # The trajectory was already outside when this analysis
                    # interval began, so the first region lacks an observed exit.
                    regions = regions[1:]
                contact_starts = np.array([r.start for r in regions])

                abs_offset = start  # how many frames we cropped away

                # 1. create an absolute contact vector the length of the *whole* video
                contact_full = np.zeros(len(self.x), dtype=bool)
                contact_full[abs_offset : abs_offset + len(contact)] = contact

                # 2. shift region slices to absolute frame numbers
                regions_abs = [
                    slice(r.start + abs_offset, r.stop + abs_offset) for r in regions
                ]

                # 3. shift the contact-start indices
                contact_starts_abs = contact_starts + abs_offset

                stats_r = circle_stats[r_mm]
                stats_r["boundary_contact"] |= contact_full
                stats_r["original_boundary_contact"] |= contact_full
                stats_r["boundary_contact_regions"].extend(regions_abs)
                stats_r["contact_start_idxs"] = np.concatenate(
                    (stats_r["contact_start_idxs"], contact_starts_abs)
                )
                stats_r["training_ranges"].append((start, t.postStop, cx, cy))

                if debug:
                    print(
                        f"[INFO] [Training Index: {t_idx}, Radius: {r_mm} mm] Radius (mm): {r_mm}, Radius (px): {r_px}"
                    )
                    print(
                        f"[INFO] [Training Index: {t_idx}, Radius: {r_mm} mm] Calculated in-circle values (first 20): {inC[:20]}"
                    )

                if t.n == 1:
                    inCPre = inC[0 : t.start - self.va.startPre]
                    inC = inC[t.start - self.va.startPre :]

                    # Pre-training durations (index 0)
                    ex_evts_pre = self._calcEnEx(inCPre, start, mode="ex")
                    en_evts_pre = self._calcEnEx(inCPre, start, mode="en")

                    if debug:
                        print(
                            f"[DEBUG] [Training Index: {t_idx}, Fly Type: {self.f}] Exit events: {ex_evts_pre}"
                        )
                        print(
                            f"[DEBUG] [Training Index: {t_idx}, Fly Type: {self.f}] Entry events: {en_evts_pre}"
                        )
                        print(
                            f"[DEBUG] [Training Index: {t_idx}, Fly Type: {self.f}] inC pre:",
                            inCPre,
                        )
                        print(
                            f"[DEBUG] [Training Index: {t_idx}, Fly Type: {self.f}] Number of frames inside circle:",
                            np.count_nonzero(inCPre),
                        )

                    outside_durations[0][r_mm].extend(
                        calculate_durations(
                            ex_evts_pre, en_evts_pre, trn_idx=0, fly_type="Pre-training"
                        )
                    )

                    # Training 1 durations (index 1)
                    ex_evts = self._calcEnEx(inC, t.start, mode="ex")
                    en_evts = self._calcEnEx(inC, t.start, mode="en")

                    if debug:
                        print(
                            f"[DEBUG] [Training Index: {t_idx}, Fly Type: {self.f}] Exit events: {ex_evts}"
                        )
                        print(
                            f"[DEBUG] [Training Index: {t_idx}, Fly Type: {self.f}] Entry events: {en_evts}"
                        )

                    outside_durations[1][r_mm].extend(
                        calculate_durations(
                            ex_evts, en_evts, trn_idx=1, fly_type="Training 1"
                        )
                    )
                else:
                    # Other training periods
                    ex_evts = self._calcEnEx(inC, t.start, mode="ex")
                    en_evts = self._calcEnEx(inC, t.start, mode="en")

                    if debug:
                        print(
                            f"[DEBUG] [Training Index: {t_idx}, Fly Type: {self.f}] Exit events: {ex_evts}"
                        )
                        print(
                            f"[DEBUG] [Training Index: {t_idx}, Fly Type: {self.f}] Entry events: {en_evts}"
                        )

                    outside_durations[-1][r_mm].extend(
                        calculate_durations(
                            ex_evts, en_evts, trn_idx=t_idx, fly_type=f"{self.f}"
                        )
                    )

        self.outside_durations = outside_durations

        # Temporary output for manual sanity checks
        fps = self.va.fps  # Frames per second

        # Print a summary for each radius
        for i, phase_durations in enumerate(outside_durations):
            phase_name = (
                "Pre-training"
                if i == 0
                else "Training 1" if i == 1 else f"Training {i}"
            )
            print(f"{phase_name}:")
            for r_mm, durations in phase_durations.items():
                if durations:
                    mean_duration_frames = np.mean(durations)
                    mean_duration_seconds = mean_duration_frames / fps
                    print(
                        f"  Radius {r_mm:.2f} mm: Mean Duration = {mean_duration_seconds:.2f} seconds "
                        f"({mean_duration_frames:.2f} frames)"
                    )
                else:
                    print(f"  Radius {r_mm:.2f} mm: No outside periods recorded")

    def _circle_masks(self, x, y, cx, cy):
        """
        Return a dict {label: np.ndarray} of *additional* circle masks
        requested by CLI flags.  The reward-circle mask itself is **not**
        included here.
        """
        masks = {}

        # --pct-time-circle-rad  (concentric, radius in mm)
        if self.opts.pctTimeCircleRad:
            r_px = util.intR(
                self.opts.pctTimeCircleRad * self.va.ct.pxPerMmFloor() * self.va.xf.fctr
            )
            masks["custom"] = self.calc_in_circle(x, y, cx, cy, r_px)

        # --pref-circle-slide  (two circles, radius in cm)
        if self.opts.prefCircleSlideRad:
            r_px = util.intR(
                self.opts.prefCircleSlideRad
                * 10
                * self.va.ct.pxPerMmFloor()
                * self.va.xf.fctr
            )
            masks["slideConc"] = self.calc_in_circle(x, y, cx, cy, r_px)

            shift_px = util.intR(
                20 * self.va.ct.pxPerMmFloor() * self.va.xf.fctr  # 2 cm down
            )
            masks["slideShift"] = self.calc_in_circle(x, y, cx, cy + shift_px, r_px)

        return masks

    def _percent_per_sync_bucket(self, trn, mask, lbl):
        """
        Append one list[float|nan] (len = n_buckets) to self.pctInC_SB[lbl]
        containing %-time inside *mask* for each sync bucket of this training.
        Yoked controls (self.f == 1) are filled with NaNs.

        Frames with finite interpolated x/y positions are included. Frames whose
        positions remain unresolved are excluded.
        """
        # Initialise container if first time we see this label
        if lbl not in self.pctInC_SB:
            self.pctInC_SB[lbl] = []

        # YOKED CONTROL → all-NaN row, same bucket count
        if self.f == 1:
            _, n_buckets, _ = self.va._syncBucket(
                trn, self.va._numRewardsMsg(True, silent=True)
            )
            self.pctInC_SB[lbl].append([np.nan] * n_buckets)
            return

        # Experimental fly
        df = self.va._numRewardsMsg(True, silent=True)
        fi_start, n_buckets, _ = self.va._syncBucket(trn, df)

        # Incomplete training
        if fi_start is None:
            self.pctInC_SB[lbl].append([np.nan] * n_buckets)
            return

        pct_vals = []
        fi = fi_start
        fi_last = min(trn.stop, int(trn.start + n_buckets * df))

        while fi + df <= fi_last:
            seg = mask[fi - trn.start : fi + df - trn.start]
            valid = np.isfinite(self.x[fi : fi + df]) & np.isfinite(
                self.y[fi : fi + df]
            )
            denom = np.sum(valid)
            pct_vals.append(
                np.nan if denom == 0 else 100 * np.sum((seg == 2) & valid) / denom
            )
            fi += df

        # pad with NaNs if run ended early
        pct_vals.extend([np.nan] * (n_buckets - len(pct_vals)))
        self.pctInC_SB[lbl].append(pct_vals)

        # ----- DEBUG BLOCK (optional) ------------------------------------
        # import csv
        # with open(f"debug_{lbl}_training{trn.n}.csv", "w", newline="") as f:
        #     writer = csv.writer(f)
        #     writer.writerow(range(len(pct_vals)))
        #     writer.writerow([f"{v:.2f}" if not math.isnan(v) else "" for v in pct_vals])
        # -----------------------------------------------------------------

    def _calcRewards(self):
        """
        Calculates the occurrences of reward entries (circle enter events) for both the actual training
        circle of fly 1, a virtual training circle for fly 2, and control circles if defined. This method
        differentiates between calculated rewards and control rewards, taking into account the presence
        of a border width around the reward circle. It also compares calculated rewards against actual
        rewards to identify mismatches.

        Side effects:
            - Updates several attributes related to rewards, including `en` for enter events, `ex` for
            exit events if turn analysis is opted, `no_en` and `no_on` for mismatch statistics, and
            `pctInC` for the percentage of time spent in the reward circle.
            - Generates statistics on the total calculated and control rewards, and prints information
            about reward mismatches and the total control rewards during training sessions.
            - Optionally, displays images highlighting discrepancies between calculated and actual rewards
            if `showRewardMismatch` option is enabled.
        """
        if not self.va or not self.va.circle:
            return
        ens = [[], []]  # enter events
        if self.opts.cTurnAnlyz:
            exs = [[], []]  # exit events
        self.no_en = self.no_on = 0  # statistics for mismatch calc. vs. actual
        self.rmImNum, nEnT, nEn0T, twc = 0, [0, 0], 0, []
        self.pctInC = {"rwd": [], "custom": []}
        self.pctInC_SB = {}
        if self.opts.cTurnAnlyz:
            self.rCirExits = []
        for t in self.va.trns:
            start = t.start if t.n > 1 else self.va.startPre
            x, y = self.xy(start, t.postStop)
            for i, (cx, cy, r) in enumerate(t.circles(self.f)):
                inC = self.calc_in_circle(x, y, cx, cy, r)
                occupancy_inC = inC.copy()

                # ------------------------------------------------------
                # Build any extra circle masks (custom / slide)
                # ------------------------------------------------------

                extra_masks = self._circle_masks(x, y, cx, cy) if i == 0 else {}

                if t.n == 1 and i == 0:
                    offset = t.start - self.va.startPre
                    for lbl in extra_masks:
                        extra_masks[lbl] = extra_masks[lbl][offset:]

                for s in util.trueRegions(self.nan[start : t.postStop]):
                    inC[s] = inC[s.start - 1] if s.start > 0 else False
                if t.n == 1:
                    offset = t.start - self.va.startPre
                    inCPre = inC[:offset]
                    inC = inC[offset:]
                    occupancy_inCPre = occupancy_inC[:offset]
                    occupancy_inC = occupancy_inC[offset:]
                    en = np.hstack(
                        (self._calcEnEx(inCPre, start), self._calcEnEx(inC, t.start))
                    )
                    if self.opts.cTurnAnlyz:
                        ex = np.hstack(
                            (
                                self._calcEnEx(inCPre, start, mode="ex"),
                                self._calcEnEx(inC, t.start, mode="ex"),
                            )
                        )
                else:
                    en = self._calcEnEx(inC, t.start)
                    if self.opts.cTurnAnlyz:
                        ex = self._calcEnEx(inC, t.start, mode="ex")

                ctrl = i > 0
                ens[ctrl].append(en)
                if self.opts.cTurnAnlyz:
                    exs[ctrl].append(ex)

                if i == 0:
                    if not self._bad:
                        self._calcPercentInCircle(
                            t,
                            occupancy_inC,
                            occupancy_inCPre if t.n == 1 else None,
                        )

                        for lbl, msk in extra_masks.items():
                            self._percent_per_sync_bucket(t, msk, lbl)
                    en0 = (
                        (np.diff((inC > 1).astype(int)) == 1).nonzero()[0] + 1 + t.start
                    )
                    self._checkRewards(t, en0)
                    nEn0T += util.inRange(en0, t.start, t.stop, count=True)
                    if BORDER_WIDTH == 0:
                        assert np.array_equal(en, en0)
                elif i == 1:
                    twc.append(t.n)
                nEnT[ctrl] += util.inRange(en, t.start, t.stop, count=True)

        self.en = [np.sort(np.concatenate(en)) for en in ens]
        if self.opts.cTurnAnlyz:
            self.ex = [np.sort(np.concatenate(ex)) for ex in exs]
        nt = nEnT[0]
        print("  total calculated rewards during training: %d" % nt)
        if self.f == 0:
            bw0 = BORDER_WIDTH == 0
            if not bw0:
                print(
                    "    for zero-width border: %d%s"
                    % (nEn0T, "" if nt == 0 else " (+{:.1%})".format((nEn0T - nt) / nt))
                )
            msg = []
            for no, tp in ((self.no_en, "calc."), (self.no_on, "actual")):
                if no:
                    msg.append("only %s: %d" % (tp, no))
            print(
                "%s    compared with actual ones: %s"
                % ("" if bw0 else "  ", ", ".join(msg) if msg else "identical")
            )
            if msg and self.opts.showRewardMismatch:
                cv2.waitKey(0)
        print(
            "  total control rewards during training%s %s: %d"
            % (util.pluralS(len(twc)), util.commaAndJoin(twc), nEnT[1])
        )

    def _plotIssues(self):
        """
        Visualizes tracking issues within the fly's trajectory, specifically highlighting suspicious jumps
        and periods where the fly is lost (i.e., not tracked). This method plots these issues over the
        first frame of the video for visual inspection, using different colors to denote suspicious jumps
        and lost periods.

        Side effects:
            - Generates a plot overlaying the trajectory issues on the first frame of the video, which is
              particularly useful for visually identifying potential data quality issues.
            - Prints details about suspicious jumps, including the timestamps and frame numbers where these
              jumps occur.
        """
        if not self.va:
            return
        susT, susC, losT, losC = "suspicious jump", "w", "lost", "y"
        if self.f == 0:
            plt.figure(util.basename(self.va.fn) + " Tracking Issues")
            plt.imshow(cv2.cvtColor(self.va.frame, cv2.COLOR_BGR2RGB))
            plt.axis("image")
            tx = plt.gca().transAxes
            for x, c, t in ((0.25, susC, susT), (0.75, losC, losT)):
                plt.text(x, 0.05, t, color=c, transform=tx, ha="center")
        for ji in self.susp:
            plt.plot(self.x[ji : ji + 2], self.y[ji : ji + 2], color=susC)
        print(
            "    suspicious jumps: %s"
            % ", ".join(
                "%s (%d)" % (util.s2time(ji / self.va.fps), ji) for ji in self.susp[::2]
            )
        )
        for r in self.nanrs:
            f, t = r.start, r.stop
            plt.plot(self.x[f:t], self.y[f:t], color=losC, marker="o", ms=3, mew=0)

    def _annImgs(self, i1, i2, show="", ctrl=False):
        """
        Generates a list of images annotated with various markers and text for frames within
        the specified range. The annotations can include differences in timestamps between
        frames, distance relations to a control point, and the experimental fly number,
        depending on the 'show' argument. Additionally, control and training period markers
        can be annotated.

        Parameters:
            i1 (int): The starting frame index for generating annotations.
            i2 (int): The ending frame index (exclusive) for generating annotations.
            show (str, optional): Controls what additional information is included in the
                                  text annotations. Can include:
                                  't' for the time difference between the current frame and
                                      the previous frame,
                                  'd' for indicating distance relation (less than or greater
                                      than/equal to) to a reference point,
                                  and 'f' for displaying the experimental fly number.
            ctrl (bool, optional): Indicates whether control circle annotations should be
                                   applied. This is typically used to differentiate between
                                   actual and virtual training scenarios.

        Returns:
            list: A list of images (as numpy arrays) with the specified annotations applied,
                  including training period markers, control indicators, and optional text
                  annotations based on the 'show' parameter.

        Notes:
            - This method reads frames from the video, applies ellipse and text annotations
              based on the specified parameters, and extracts the chamber-specific area of
              each annotated frame.
            - The method supports detailed analysis by visually marking key aspects of the
              fly's behavior and environmental interactions within the specified frame range.
        """
        imgs = []
        for i in range(i1, i2):
            img = util.readFrame(self.va.cap, i)
            t, cpr = Training.get(self.va.trns, i, includePost=True), None
            if t:
                cpr = t.annotate(img, ctrl=ctrl, f=self.f)
            ellDrwn = self.annotate(img, i, boundary_contact_markup=False)
            img = self.va.extractChamber(img)
            self.annotateTxt(img, i, show, cpr)
            # uncomment to show ellipse params:
            # TODO: move to player?
            # if ellDrwn:
            #   (x, y), (w, h), theta = self.ellipse(i)
            #   putText(img, "w = %.1f, h = %.1f, theta = %.1f" %(w, h, theta),
            #     (5,5), (0,1), textStyle(color=COL_W))
            imgs.append(img)
        return imgs

    def annotate_boundary_contact(self, img, i, boundary_tp, evt_type):
        """
        Annotates an image with visual markers indicating boundary contact events, such as wall contacts
        or turns near the boundary. The method draws boundary lines and marks points of contact or near
        contact between the fly and the boundary.

        Parameters:
            img (numpy.ndarray): The image to be annotated.
            i (int): The frame index corresponding to the image being annotated.
            boundary_tp (str): The type of boundary event being annotated ("wall" or other types indicating
                               proximity to the bottom or top boundaries).
            evt_type (str): The event type to annotate ("contact" for direct boundary contacts or "turn"
                            for turning events near the boundary).

        Side effects:
            - Draws boundary lines, contact lines, and adds text annotations directly onto the input image,
              modifying it in place.
            - The color and content of annotations vary depending on the distance to the boundary and the
              type of event being annotated.

        Notes:
            - This method supports detailed analysis of boundary interactions by visually distinguishing
              between different types of boundary events and their locations relative to predefined boundary
              zones.
        """
        if boundary_tp == "wall":
            boundary_orientation = self.opts.wall_orientation
        else:
            boundary_orientation = "tb"
        stats = self.boundary_event_stats[boundary_tp][boundary_orientation]["edge"]
        dists = stats["dist_to_boundary"]
        if evt_type == "contact":
            contact = stats["boundary_contact"]
            near_contact = stats["near_contact"]
        elif evt_type == "turn":
            contact = stats["turning"]
            near_contact = stats["near_turning"]
        bnds = stats["bounds"]
        corners = {
            "tl": [bnds["x"][0], bnds["y"][0]],
            "bl": [bnds["x"][0], bnds["y"][1]],
            "tr": [bnds["x"][1], bnds["y"][0]],
            "br": [bnds["x"][1], bnds["y"][1]],
        }
        for k in corners:
            corners[k] = [int(round(el)) for el in corners[k]]
        for segment in (("tl", "bl"), ("tl", "tr"), ("tr", "br"), ("bl", "br")):
            cv2.line(
                img, tuple(corners[segment[0]]), tuple(corners[segment[1]]), COL_R, 1
            )

        if not self.nan[i]:
            if dists[i] > 0:
                pts = [
                    tuple(
                        [
                            int(round(el))
                            for el in stats["ellipse_and_boundary_pts"][side][i]
                        ]
                    )
                    for side in ("boundary", "ellipse")
                ]
                cv2.line(img, pts[0], pts[1], COL_G, 1)
            text_coords = tuple(
                [corners["bl"][0] - 5, corners["bl"][1] + 4]
                if self.va.ef // self.va.ct.numCols() == 0 and self.f == 0
                else [corners["tl"][0] - 5, corners["tl"][1] - 12]
            )
            if not self.boundary_text_added:
                if near_contact[i]:
                    txt_col = COL_B
                elif contact[i]:
                    txt_col = COL_W
                else:
                    txt_col = COL_BK
                util.putText(
                    img,
                    "%.2fmm" % dists[i],
                    text_coords,
                    (0, 1),
                    util.textStyle(color=txt_col),
                )
                self.boundary_text_added = True

    def annotate(
        self,
        img,
        i,
        tlen=1,
        col=COL_Y,
        boundaries={},
        flagged_regions=None,
        flagged_cols=None,
        evt_type="contact",
        boundary_contact_markup=True,
    ):
        """
        Annotates a given image with an ellipse representing the fly's position and orientation at frame i,
        optionally drawing an arrow to indicate the velocity direction or head orientation. It also supports
        marking boundary contacts and drawing partial trajectories leading up to the current frame.

        Parameters:
            img (numpy.ndarray): The image to be annotated.
            i (int): The frame index corresponding to the image being annotated.
            tlen (int, optional): The length of the trajectory to draw leading up to frame i. Default is 1.
            col (tuple, optional): The color for the ellipse. Default is yellow (COL_Y).
            boundaries (dict, optional): A dictionary specifying the types of boundaries to annotate.
            flagged_regions (list, optional): Regions within the trajectory that should be highlighted.
            flagged_cols (list, optional): Colors to use for flagged regions.
            evt_type (str, optional): The type of boundary event to annotate. Default is "contact".
            boundary_contact_markup (bool, optional): Whether to include boundary contact annotations. Default is True.

        Returns:
            bool: True if the ellipse was drawn, False otherwise (e.g., if the frame is marked as NaN).

        Side effects:
            - Directly modifies the input image by drawing annotations.
            - Marks boundary contacts and draws trajectory segments or velocity vectors as specified.
        """
        nn = not self.nan[i] and np.isfinite((self.w[i], self.h[i], self.theta[i])).all()
        if nn:
            if hasattr(self, "velAngles") and not np.isnan(self.velAngles[i]):
                cv2.arrowedLine(
                    img,
                    (int(round(self.x[i])), int(round(self.y[i]))),
                    (
                        int(round(self.x[i] + 50 * math.cos(self.velAngles[i]))),
                        int(round(self.y[i] + 50 * math.sin(self.velAngles[i]))),
                    ),
                    COL_O,
                    1,
                )
            if boundary_contact_markup and (
                not self.opts.agarose
                or (
                    self.opts.agarose
                    and not self.boundary_event_stats["agarose"]["tb"][
                        "boundary_contact"
                    ][i]
                )
            ):
                floor_coords = list(
                    self.va.ct.floor(self.va.xf, f=self.va.nef * (self.f) + self.va.ef)
                )
                top_left, bottom_right = floor_coords[0], floor_coords[1]
                cv2.rectangle(img, top_left, bottom_right, COL_G)
                cv2.ellipse(img, self.ellipse(i), col, 1)
            else:
                ellipse = self.ellipse(i, rounded=True, semi_axes=True)
                for j in range(2):
                    cv2.ellipse(
                        img,
                        ellipse[0],
                        ellipse[1],
                        ellipse[2],
                        j * 180 + 50,
                        j * 180 + 130,
                        col,
                        1,
                    )
            if self.opts.chooseOrientations:
                arrowedLinePoints = self.centerToHead(i)
                cv2.arrowedLine(
                    img, arrowedLinePoints[0], arrowedLinePoints[1], COL_R, 2
                )
        if len(boundaries) == 0:
            for bnd_tp in ("wall", "agarose"):
                boundaries[bnd_tp] = getattr(self.opts, bnd_tp)
        self.boundary_text_added = False
        for k in boundaries:
            if (
                not boundary_contact_markup
                or not boundaries[k]
                or (not getattr(self.opts, "%s_eg" % k) and not self.opts.play)
            ):
                continue

            self.annotate_boundary_contact(img, i, k, evt_type)
        i1 = max(i - tlen, 0)
        xy = self.xy(i1, i + 1)
        xy = [a[~np.isnan(a)] for a in xy]
        if len(xy) > 1:
            self.annotateTrx(img, xy, i, i1, flagged_regions, flagged_cols)
        return nn

    def annotateTrx(self, img, xy, i, i1, flagged_regions, flagged_cols):
        """
        Draws the trajectory on the annotated video frame from index i1 to i. This method supports highlighting
        specific regions of interest within the trajectory and can differentiate trajectory segments based on
        circular motion predictions, using different colors to indicate looping or non-looping motion.

        Parameters:
            img (numpy.ndarray): The image on which to draw the trajectory.
            xy (list): A list containing the x and y coordinates of the trajectory to be drawn.
            i (int): The ending frame index of the trajectory segment.
            i1 (int): The starting frame index of the trajectory segment.
            flagged_regions (list, optional): A list of regions (as slice objects) within the trajectory that
                                               should be highlighted, indicating areas of specific interest.
            flagged_cols (list, optional): A list of colors corresponding to each flagged region, used to
                                           visually distinguish these areas on the image.

        Side effects:
            - Directly modifies the input image by drawing the specified trajectory segments.
            - If `opts.circle` is True, segments the trajectory based on circular motion predictions and
              applies different colors to indicate looping (circular) versus non-looping (straight) motion.
            - Highlights specified regions of the trajectory with the provided colors for flagged regions.

        Notes:
            - The method dynamically adjusts to the presence of flagged regions, altering the trajectory
              visualization to emphasize these areas.
            - The circular motion differentiation is contingent on the `opts.circle` setting, aiming to provide
              visual cues for analyzing motion patterns and behaviors.
        """
        if flagged_regions:

            def polyline(pts, col):
                cv2.polylines(img, pts, False, col)

            pts_to_plot = util.xy2Pts(*xy)
            if flagged_regions[0].start > 0:
                polyline(pts_to_plot[:, : flagged_regions[0].start + 1], COL_BK)
            for j, reg in enumerate(flagged_regions):
                if reg.stop - reg.start == 1:
                    cv2.circle(
                        img, tuple(pts_to_plot[:, reg.start][0]), 2, flagged_cols[j], -1
                    )
                    nonflagged_offset = 1
                else:
                    polyline(pts_to_plot[:, reg.start : reg.stop], flagged_cols[j])
                    nonflagged_offset = 0
                polyline(
                    pts_to_plot[
                        :,
                        max(reg.stop - 1 - nonflagged_offset, 0) : (
                            flagged_regions[j + 1].start + 1
                            if j + 1 < len(flagged_regions)
                            else i - i1 + 1
                        ),
                    ],
                    COL_BK,
                )
            return
        if self.opts.circle is True:
            predictions = self.circlePredictions[i1 : i + 1]
            if np.any([np.size(a) < len(predictions) for a in xy]):
                return
            regions = np.insert(
                np.unique([[r.start, r.stop] for r in util.trueRegions(predictions)]),
                0,
                0,
            ).astype(int)
            for i in range(0, len(regions)):
                u_idx = regions[i + 1] + 1 if i < len(regions) - 1 else None
                cv2.polylines(
                    img,
                    util.xy2Pts(*[a[regions[i] : u_idx] for a in xy]),
                    False,
                    COL_R if predictions[regions[i]] == True else COL_Y_D,
                )
        cv2.polylines(img, util.xy2Pts(*xy), False, COL_Y_D)

    def annotateTxt(self, img, i=None, show="", cpr=None):
        """
        Annotates an image with various text-based information depending on the 'show'
        argument. This can include the difference in timestamp between the current and
        previous frame, distance comparison to the reward circle, and the experimental fly
        number.

        Parameters:
            img (numpy.ndarray): The image to annotate.
            i (int, optional): Frame index for which annotations are being made. Required for
                               timestamp and distance annotations.
            show (str, optional): Controls what information to show on the image:
                                  't' includes timestamp difference,
                                  'd' includes a comparison of the fly's distance to the
                                      reward circle's radius ('<' means inside, '>=' means
                                      outside or on the border),
                                  'f' includes the experimental fly number.
            cpr (tuple, optional): Center point and radius of the reward circle for distance
                                   comparison. Required if 'd' is in the show argument.

        Side effects:
            - Directly modifies the input image by adding text annotations.
        """
        txt, alrt = [], False
        if i and i > 0 and "t" in show:
            dt, dt0 = self.ts[i] - self.ts[i - 1], 1 / self.va.fps
            alrt = abs(dt - dt0) / dt0 > 0.1
            txt.append("+%.2fs" % dt)
        if cpr and "d" in show:
            txt.append(
                "d %s r"
                % ("<" if util.distance(self.xy(i), cpr[:2]) < cpr[2] else ">=")
            )
        if "f" in show:
            txt.append("%d" % self.va.ef)
        if txt:
            util.putText(
                img,
                ", ".join(txt),
                (5, 5),
                (0, 1),
                util.textStyle(color=COL_Y if alrt else COL_W),
            )

    # - - -

    @staticmethod
    def _test(opts):
        """
        A static method for testing various functionalities within the Trajectory class, such as interpolation,
        boundary contact calculations, and utility functions. This method serves as a self-contained unit test
        for the class, ensuring correctness and stability of its methods.

        Parameters:
            opts: A configuration object containing options and settings used within the tests.

        Note:
            - This method should not be used in production code and is intended for development and testing purposes only.
        """
        nan = np.nan
        xy = (np.array(e) for e in ([nan, 1, nan, 2, nan], [nan, 2, nan, 4, nan]))
        t = Trajectory(xy, opts)
        util.requireClose((t.x, t.y), ([nan, 1, 1.5, 2, 2], [nan, 2, 3, 4, 4]))
        util.requireClose(t.d, [0, np.sqrt(0.5**2 + 1), np.sqrt(0.5**2 + 1), 0, 0])
        util.requireClose(t.d[1], t.dist(1, 2))
        Trajectory._testBoundaryContactCalcs()

    @staticmethod
    def _testBoundaryContactCalcs():
        """
        A static method specifically designed to test the boundary contact calculations within the Trajectory class.
        It uses mock data and configurations to verify the accuracy of distance and event detection related to
        boundary contacts.

        Note:
            - This method focuses on testing the functionality related to detecting and calculating boundary contacts,
              such as distance to agarose or wall boundaries.
            - Intended for internal testing and verification purposes only.
        """

        class TestVideoAnalysis(VideoAnalysisInterface):
            def __init__(self):
                pass

        class TestTrajectory(Trajectory):
            def __init__(self, xy, wht=None, f=0, va=None, ts=None):
                self.x, self.y = xy
                (self.w, self.h, self.theta) = wht if wht else 3 * (None,)
                self.f, self.va, self.ts = f, va, ts
                self.nan = np.isnan(self.x)

        mockVA = TestVideoAnalysis()
        mockVA.circle = True
        mockVA.nef = 10
        mockVA.ef = 0
        mockVA.trxf = (0,)
        mockVA.ct = CT.htl
        mockVA.on = np.array([100, 200])
        mockVA.trns = [slice(0, 5)]
        mockVA.fps = 7.5
        mockXF = Xformer(
            {"fctr": 1, "x": 0, "y": 0}, CT.htl, np.zeros((720, 720)), False
        )
        mockVA.xf = mockXF

        # distance-to-agarose tests
        xs = [25, 40, 30]
        ys = [25, 40, 100]
        xy = (np.array(e, dtype=np.double) for e in (xs, ys))
        agarose_dist_trj = TestTrajectory(
            xy,
            (np.array(e) for e in ([[6] * len(xs), [15] * len(ys), [0.0, 45.0, -58]])),
            va=mockVA,
        )
        dist_calculator = EllipseToBoundaryDistCalculator(agarose_dist_trj, mockVA)
        dist_calculator.calc_dist_boundary_to_ellipse("agarose", "tb", 3, (0.5, 0.8))
        util.requireClose(
            dist_calculator.return_data["boundary_event_stats"]["agarose"]["tb"][
                "edge"
            ]["dist_to_boundary"],
            [0, 0.93046135, 0.33005768],
        )

        # distance-to-wall tests
        xs = [43.96897561, 74.24995122, 41, 24]
        ys = [67.10194504, 12.69, 120, 79]
        xy = (np.array(e) for e in (xs, ys))
        wall_dist_trj = TestTrajectory(
            xy,
            (
                np.array(e)
                for e in ([[6] * len(xs), [15] * len(ys), [0.0, 45.0, -17.7, 72.9]])
            ),
            va=mockVA,
        )
        dist_calculator = EllipseToBoundaryDistCalculator(wall_dist_trj, mockVA)
        dist_calculator.calc_dist_boundary_to_ellipse("wall", "all", 0, (0.7, 1.0))
        util.requireClose(
            dist_calculator.return_data["boundary_event_stats"]["wall"]["all"]["edge"][
                "dist_to_boundary"
            ],
            [4.66012195, 0.53602127, 0.53886833, 1.63618514],
        )

    # - - -

    def distTrav(self, i1, i2):
        """
        Calculates the cumulative distance traveled between two frame indices.

        Parameters:
            i1 (int): Starting frame index.
            i2 (int): Ending frame index.

        Returns:
            float: The total distance traveled between the two frames.
        """
        return np.sum(self.d[i1:i2]) if hasattr(self, "d") else np.nan

    def dist(self, i1=None, i2=None):
        """
        Calculates the distance between two given frames or returns an array of distances
        between consecutive frames.

        Parameters:
            i1 (int, optional): Starting frame index. If only i1 is provided, returns the
                                coordinates at this index.
            i2 (int, optional): Ending frame index. If both i1 and i2 are provided, calculates
                                the distance between these frames.

        Returns:
            float or numpy.ndarray: Distance between i1 and i2 if both are provided, otherwise
                                    an array of distances.
        """
        return (
            self.d
            if i1 is None
            else util.distance((self.x[i1], self.y[i1]), (self.x[i2], self.y[i2]))
        )

    def xy(self, i1=None, i2=None):
        """
        Retrieves the x and y coordinates for a specified range of frames or for the entire
        trajectory.

        Parameters:
            i1 (int, optional): Starting frame index.
            i2 (int, optional): Ending frame index.

        Returns:
            tuple: A tuple of numpy arrays (x, y) containing the coordinates for the specified
                   frame range or the entire trajectory.
        """
        return (
            (self.x, self.y)
            if i1 is None
            else (
                (self.x[i1], self.y[i1])
                if i2 is None
                else (self.x[i1:i2], self.y[i1:i2])
            )
        )

    def xyRdp(self, i1, i2, epsilon):
        """
        Applies the Ramer-Douglas-Peucker algorithm to simplify the trajectory between two frame indices.

        Parameters:
            i1 (int): Starting frame index.
            i2 (int): Ending frame index.
            epsilon (float): The maximum distance threshold for simplification.

        Returns:
            tuple: Simplified x and y coordinates after applying the RDP algorithm.
        """
        return util.xy2T(util.rdp(self.xy(i1, i2), epsilon, _RDP_PKG))

    def centerOfMass(self, i1=None, i2=None):
        """
        Compute the mean x,y over frames [i1:i2). If no indices given, use the whole trajectory.
        Returns (x̄, ȳ).
        """
        if i1 is None and i2 is None:
            xs, ys = self.x, self.y
        else:
            xs, ys = self.xy(i1, i2)  # uses your existing xy() helper
        return np.nanmean(xs), np.nanmean(ys)

    def ellipse(self, i, rounded=False, semi_axes=False):
        """
        Returns the parameters of the ellipse representing the fly at a given frame.

        Parameters:
            i (int): Frame index.
            rounded (bool, optional): If True, rounds the ellipse parameters to integers. Default is False.
            semi_axes (bool, optional): If True, returns semi-axes lengths instead of full axes lengths. Default is False.

        Returns:
            tuple: A tuple containing the ellipse parameters (center coordinates, axes lengths, orientation angle).
        """
        axes = (self.w[i], self.h[i])
        if semi_axes:
            axes = [a / 2 for a in axes]
        coords = (self.x[i], self.y[i])
        theta = self.theta[i]
        if rounded:
            axes, coords = [tuple([int(round(a)) for a in l]) for l in (axes, coords)]
            theta = int(round(theta))
        return (coords, axes, theta)

    def centerToHead(self, i):
        """
        Calculates the points defining a line from the center of the fly to a point along its heading direction,
        scaled by the ellipse's height, for a given frame.

        Parameters:
            i (int): The frame index.

        Returns:
            list: A list containing two tuples, each representing an (x, y) point: the center and a point in the
                  heading direction.
        """
        return list(
            map(
                util.intR,
                [
                    (self.x[i], self.y[i]),
                    (
                        self.x[i] + self.h[i] * np.sin(np.radians(self.theta[i])),
                        self.y[i] - self.h[i] * np.cos(np.radians(self.theta[i])),
                    ),
                ],
            )
        )

    def bad(self, bad=None):
        """
        Gets or sets the trajectory's 'bad' status, indicating whether it contains too many suspicious jumps
        or other issues.

        Parameters:
            bad (bool, optional): The value to set for the trajectory's 'bad' status. If None, the method
                                  functions as a getter.

        Returns:
            bool: The current 'bad' status of the trajectory if 'bad' is None. Otherwise, sets the 'bad' status.
        """
        if bad is not None:
            self._bad = bad
        return self._bad
