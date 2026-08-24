# -*- coding: utf-8 -*-
"""
Orbital diagnostics for an ensemble of integrated orbits.

Independent of any stream frame. This is the only module that takes orbits
rather than stream coordinates.

:func:`compute_orbit_properties` builds the ``df_orbits`` table that
:func:`stream_analysis.pipeline.build_metrics_table` consumes. Run it on the
integrated progenitor orbits, then hand its output to the pipeline, which copies
``min_pericenter_dist``, ``max_apocenter_dist``, ``mean_dist``, ``n_pericenters``
and ``period`` straight through into the metrics table.

It is upstream of the stream analysis rather than part of it, which is why
nothing else in this package calls it.

Input handling
--------------
The orbit container is normalized before anything is computed, so any of the
natural ways of holding ``n_orbits`` pairs of ``(times, coords)`` are accepted.
Time direction is detected per orbit rather than assumed, so lookback times
running backwards and forward times running forwards both give the same answer.
See :func:`normalize_orbits` for the accepted shapes.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.signal import detrend as _signal_detrend

__all__ = ["compute_orbit_properties", "normalize_orbits"]


def _is_orbit_pair(obj) -> bool:
    """
    Return True when `obj` looks like a single ``(times, coords)`` pair.

    A pair is a length-2 sequence whose first item is a 1-D array of times and
    whose second item is a 2-D array of coordinates with a matching axis. The
    test is deliberately structural rather than type based, so tuples, lists and
    object arrays all pass.
    """
    try:
        if isinstance(obj, (str, bytes, dict)):
            return False
        if len(obj) != 2:
            return False
    except TypeError:
        return False

    try:
        first = np.asarray(obj[0], dtype=float)
        second = np.asarray(obj[1], dtype=float)
    except (TypeError, ValueError):
        return False

    if first.ndim != 1 or second.ndim != 2:
        return False

    n_steps = first.size
    return n_steps in second.shape


def _clean_pair(times, coords, i: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Turn one ``(times, coords)`` pair into ascending-time float arrays.

    Parameters
    ----------
    times : array-like
        Time samples, in any order. Increasing, decreasing and unsorted are all
        accepted.
    coords : array-like
        Phase-space coordinates, ``(n_steps, n_cols)`` or its transpose. The
        first three columns must be x, y, z. Columns 4 to 6, when present, are
        vx, vy, vz.
    i : int
        Index of the orbit, used only in error messages.

    Returns
    -------
    times : np.ndarray, shape (n_steps,)
        Ascending times.
    coords : np.ndarray, shape (n_steps, n_cols)
        Coordinates in the matching row order.

    Raises
    ------
    ValueError
        If the two do not share a length, or if there are fewer than three
        coordinate columns.
    """
    t = np.asarray(times, dtype=float).ravel()
    c = np.asarray(coords, dtype=float)

    if c.ndim == 1:
        c = c[:, None]
    if c.ndim != 2:
        raise ValueError(
            f"orbit {i}: coords has {c.ndim} dimensions, expected a 2-D "
            "(n_steps, n_cols) array."
        )

    # A (n_cols, n_steps) layout is the other natural way to hold this, so it is
    # transposed rather than rejected. The ambiguous square case resolves in
    # favour of rows being time samples, which is the documented layout.
    if c.shape[0] != t.size and c.shape[1] == t.size:
        c = c.T

    if c.shape[0] != t.size:
        raise ValueError(
            f"orbit {i}: times has {t.size} samples but coords has shape {c.shape}. "
            "coords must be (n_steps, n_cols) with n_steps matching times."
        )
    if c.shape[1] < 3:
        raise ValueError(
            f"orbit {i}: coords has {c.shape[1]} columns, expected at least 3 "
            "for (x, y, z)."
        )

    # Order in time rather than assume it. Strictly decreasing input, which is
    # what an integration run backwards produces, is reversed. Anything else out
    # of order is sorted, stably, so that repeated times keep their input order.
    diffs = np.diff(t)
    if t.size > 1 and not np.all(diffs >= 0):
        if np.all(diffs <= 0):
            t = t[::-1]
            c = c[::-1]
        else:
            order = np.argsort(t, kind="stable")
            t = t[order]
            c = c[order]

    return t, np.ascontiguousarray(c)


def normalize_orbits(orbits) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Normalize any orbit container into a list of ascending-time pairs.

    Accepted forms, all equivalent:

    - a 1-D object array of length ``n_orbits`` whose elements are
      ``(times, coords)`` pairs,
    - a ``(n_orbits, 2)`` object array with times in column 0 and coords in
      column 1,
    - a list or tuple of ``(times, coords)`` pairs,
    - a single ``(times, coords)`` pair, treated as one orbit.

    Orbits may have different numbers of time samples. Within one orbit, times
    may run forwards, backwards, or out of order, and are put in ascending order
    here. Coordinates given as ``(n_cols, n_steps)`` are transposed.

    Parameters
    ----------
    orbits : array-like
        One of the forms above.

    Returns
    -------
    list of (np.ndarray, np.ndarray)
        One ``(times, coords)`` pair per orbit, times ascending and coords in
        the matching row order.

    Raises
    ------
    ValueError
        If the container is empty, if an element is not a ``(times, coords)``
        pair, or if a pair is internally inconsistent.

    Notes
    -----
    The historical implementation indexed the container two-dimensionally, as
    ``orbits[:, 0]``, so only the ``(n_orbits, 2)`` object array worked even
    though the docstring described the 1-D array of pairs. Both work now.
    """
    if orbits is None:
        raise ValueError("orbits is None, expected a container of (times, coords) pairs.")

    # A single pair is one orbit. Checked before anything else, because a pair
    # is also a length-2 sequence and would otherwise read as two orbits.
    if _is_orbit_pair(orbits):
        return [_clean_pair(orbits[0], orbits[1], 0)]

    arr = orbits
    if isinstance(arr, np.ndarray) and arr.dtype != object and arr.ndim >= 2:
        # A numeric (n_orbits, 2, ...) array cannot hold a 1-D times row and a
        # 2-D coords row side by side, so this shape is always an error.
        raise ValueError(
            f"orbits is a numeric array of shape {arr.shape}. Expected a container of "
            "(times, coords) pairs, where times is 1-D and coords is 2-D. Build an "
            "object array, or pass a list of pairs."
        )

    if isinstance(arr, np.ndarray) and arr.ndim == 2:
        if arr.shape[1] != 2:
            raise ValueError(
                f"orbits has shape {arr.shape}. A 2-D orbit array must be "
                "(n_orbits, 2), times in column 0 and coords in column 1."
            )
        pairs = [(arr[i, 0], arr[i, 1]) for i in range(arr.shape[0])]
    else:
        try:
            items = list(arr)
        except TypeError as exc:
            raise ValueError(
                "orbits is not iterable. Expected a container of (times, coords) pairs."
            ) from exc
        pairs = []
        for i, item in enumerate(items):
            # Only the length is checked here. Everything else is left to
            # _clean_pair, which reports the specific inconsistency.
            try:
                is_pair = not isinstance(item, (str, bytes, dict)) and len(item) == 2
            except TypeError:
                is_pair = False
            if not is_pair:
                raise ValueError(
                    f"orbit {i} is not a (times, coords) pair. Expected a length-2 "
                    "sequence holding a 1-D times array and a 2-D (n_steps, n_cols) "
                    "coords array."
                )
            pairs.append((item[0], item[1]))

    if not pairs:
        raise ValueError("orbits is empty, expected at least one (times, coords) pair.")

    return [_clean_pair(t, c, i) for i, (t, c) in enumerate(pairs)]


def _properties_block(
    times: np.ndarray,
    coords: np.ndarray,
    mu_val: float | np.ndarray | None,
) -> dict[str, np.ndarray]:
    """
    Compute the per-orbit diagnostics for a block of equally sampled orbits.

    Parameters
    ----------
    times : np.ndarray, shape (n_orbits, n_steps)
        Ascending times, one row per orbit.
    coords : np.ndarray, shape (n_orbits, n_steps, n_cols)
        Matching coordinates, at least three columns.
    mu_val : float, np.ndarray or None
        Gravitational parameter, or None to skip the osculating eccentricity.

    Returns
    -------
    dict of np.ndarray
        One entry per output column, each of length `n_orbits`.
    """
    r = np.linalg.norm(coords[..., :3], axis=2)  # (n_orbits, n_steps)
    n_orbits, n_steps = r.shape

    if n_steps < 3:
        # Three-point extrema detection needs three samples. Fewer than that is
        # not an error, it just leaves every extremum-derived column undefined.
        nan = np.full(n_orbits, np.nan)
        return {
            "min_pericenter_dist": nan.copy(),
            "max_apocenter_dist": nan.copy(),
            "mean_dist": r.mean(axis=1) if n_steps else nan.copy(),
            "n_pericenters": np.zeros(n_orbits, dtype=int),
            "period": nan.copy(),
            "eccentricity_geo": nan.copy(),
            "eccentricity_osculating": nan.copy(),
        }

    # detect extrema
    # Three-point comparison. A point is a pericenter when it sits below both
    # neighbours, an apocenter when it sits above both.
    r_prev = r[:, :-2]
    r_mid = r[:, 1:-1]
    r_next = r[:, 2:]
    peri_mask = (r_mid < r_prev) & (r_mid < r_next)
    apo_mask = (r_mid > r_prev) & (r_mid > r_next)

    n_peri = peri_mask.sum(axis=1)
    min_peri = np.where(peri_mask, r_mid, np.inf).min(axis=1)
    min_peri[np.isinf(min_peri)] = np.nan
    max_apo = np.where(apo_mask, r_mid, -np.inf).max(axis=1)
    max_apo[np.isneginf(max_apo)] = np.nan
    mean_r = r.mean(axis=1)

    # FFT period estimation
    # The linear trend is removed first so that a secularly growing or shrinking
    # radius does not dominate the low-frequency end. The DC bin is then zeroed
    # explicitly before the peak search.
    period = np.full(n_orbits, np.nan)
    if n_steps >= 2:
        r_detrended = _signal_detrend(r, axis=1, type="linear")
        Rf = np.fft.rfft(r_detrended, axis=1)
        amp = np.abs(Rf)
        amp[:, 0] = 0
        peak_idx = amp.argmax(axis=1)

        # The sampling interval is taken per orbit rather than from the first
        # orbit, so a set of orbits integrated on different time grids still
        # gets the right frequency axis. Identical grids give the identical
        # number the shared-dt version gave.
        dt = times[:, 1] - times[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            for i in range(n_orbits):
                freqs = np.fft.rfftfreq(n_steps, d=dt[i])
                period[i] = 1.0 / freqs[peak_idx[i]]
        period[~np.isfinite(period)] = np.nan

    # geometric eccentricity from pericenter/apocenter
    ecc_geo = np.full_like(mean_r, np.nan, dtype=float)
    valid = np.isfinite(min_peri) & np.isfinite(max_apo) & ((max_apo + min_peri) > 0)
    ecc_geo[valid] = (max_apo[valid] - min_peri[valid]) / (max_apo[valid] + min_peri[valid])

    # optional osculating eccentricity (median over times)
    ecc_osc = np.full_like(mean_r, np.nan, dtype=float)
    if mu_val is not None and coords.shape[2] >= 6:
        # compute eccentricity vector: e = (1/mu) * (v x h) - r_hat, h = r x v
        r_vec = coords[..., :3]  # (n_orbits, n_steps, 3)
        v_vec = coords[..., 3:6]  # (n_orbits, n_steps, 3)
        # h = r x v
        h = np.cross(r_vec, v_vec, axis=2)
        vxh = np.cross(v_vec, h, axis=2)
        r_norm = np.linalg.norm(r_vec, axis=2)
        # protect division by zero
        with np.errstate(divide="ignore", invalid="ignore"):
            r_hat = np.nan_to_num(r_vec / r_norm[..., None])
        e_vec = (vxh / mu_val[..., None]) - r_hat if np.ndim(mu_val) else (vxh / mu_val) - r_hat
        e_mag = np.linalg.norm(e_vec, axis=2)  # (n_orbits, n_steps)
        # take a robust central value (median)
        ecc_osc = np.median(e_mag, axis=1)
        ecc_osc[~np.isfinite(ecc_osc)] = np.nan

    return {
        "min_pericenter_dist": min_peri,
        "max_apocenter_dist": max_apo,
        "mean_dist": mean_r,
        "n_pericenters": n_peri,
        "period": period,
        "eccentricity_geo": ecc_geo,
        "eccentricity_osculating": ecc_osc,
    }


def _warn_on_nonuniform_sampling(pairs: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """
    Warn once if any orbit is sampled unevenly in time.

    The FFT period estimate assumes a single sampling interval per orbit, so an
    uneven grid gives a frequency axis that is only approximately right. That is
    a quality-of-result problem rather than an error, so it warns and carries on.
    """
    uneven = []
    for i, (t, _c) in enumerate(pairs):
        if t.size < 3:
            continue
        d = np.diff(t)
        span = float(np.ptp(d))
        scale = float(np.max(np.abs(d)))
        if scale > 0 and span > 1e-6 * scale:
            uneven.append(i)
    if uneven:
        shown = uneven[:5]
        more = "" if len(uneven) <= 5 else f" and {len(uneven) - 5} more"
        warnings.warn(
            f"Orbits {shown}{more} are not uniformly sampled in time. The FFT period "
            "estimate assumes a uniform grid and uses times[1] - times[0], so 'period' "
            "is approximate for these. Every other column is unaffected.",
            RuntimeWarning,
            stacklevel=3,
        )


def compute_orbit_properties(
    orbits,
    central_mass: float | None = None,
    mu: float | None = None,
    G: float = 4.3009e-6,
    index=None,
) -> pd.DataFrame:
    """
    Compute orbital diagnostics for an ensemble of orbits.

    The function takes ``n_orbits`` pairs of ``(times, coords)``. ``times`` is a
    1-D array of shape (n_steps,), ``coords`` a 2-D array of shape (n_steps, 6)
    holding (x, y, z, vx, vy, vz) at each time.

    The container may be a 1-D object array of pairs, an ``(n_orbits, 2)`` object
    array, a list of pairs, or a single pair for one orbit. Orbits need not share
    a number of time samples. Times may run forwards, backwards, or out of order,
    and are sorted into ascending order per orbit before anything is computed.
    See :func:`normalize_orbits`.

    The routine returns a DataFrame with per-orbit scalar diagnostics:
    - minima and maxima of radius from detected pericenter/apocenter extrema,
    - time-averaged radius,
    - number of detected pericenter passages,
    - an FFT-based dominant radial period estimate,
    - a simple geometric eccentricity from r_a/r_p,
    - an optional osculating eccentricity computed from instantaneous state
      vectors given a gravitational parameter `mu` (or `central_mass`).

    Parameters
    ----------
    orbits : array-like
        Any of the containers listed above. Each orbit is a length-2 sequence
        [times, coords]:

        - times : array-like, shape (n_steps,)
            Time samples. Any ordering is accepted. Lookback times from
            ``agama.orbit(..., time=-T, timestart=t0, separateTime=True)`` come
            out decreasing and can be passed straight through. Uniform sampling
            is assumed only by the FFT period estimate, which warns when the
            grid is uneven.
        - coords : array-like, shape (n_steps, 6)
            Phase-space coordinates per timestep in the order (x, y, z, vx, vy, vz).
            A (6, n_steps) layout is transposed automatically. Three columns are
            enough for everything except the osculating eccentricity.
    central_mass : float or None, optional
        Central mass in solar masses (Msun). Used to form `mu = G * central_mass`
        when `mu` is not provided. Units assumed to be compatible with the default
        gravitational constant: r in kpc, v in km/s, mass in Msun.
    mu : float or None, optional
        Gravitational parameter (mu = G * M) supplied directly. If provided it
        takes precedence over `central_mass`. Units must be consistent with the
        units of `coords`.
    G : float, optional
        Gravitational constant used when `central_mass` is provided. Default value
        corresponds to G = 4.30091727003628e-6 kpc (km/s)^2 / Msun.
    index : array-like or None, optional
        Index for the returned table, one label per orbit. Useful when the orbits
        are a subset of a larger catalogue and the table is going on to
        :func:`stream_analysis.pipeline.build_metrics_table`, which carries this
        index through. Defaults to ``0..(n_orbits - 1)``.

    Returns
    -------
    pandas.DataFrame
        DataFrame with one row per orbit and the following columns (all floats
        unless noted otherwise):

        - min_pericenter_dist : float
            Smallest detected local minimum of radius R(t) (pericenter) across the
            sampled time series. NaN if no pericenter detected.

        - max_apocenter_dist : float
            Largest detected local maximum of radius R(t) (apocenter) across the
            sampled time series. NaN if no apocenter detected.

        - mean_dist : float
            Time-average radius <R(t)>.

        - n_pericenters : int
            Count of detected pericenter passages based on simple three-point
            local-minimum detection.

        - period : float
            Period estimate (same time units as `times`) obtained from the dominant
            frequency in the FFT of the detrended radius time series. NaN for
            undefined / DC-only signals.

        - eccentricity_geo : float
            Geometric eccentricity defined as (r_a - r_p) / (r_a + r_p) using the
            detected extrema. NaN if either extrema are missing.

        - eccentricity_osculating : float
            Robust central estimate (median over time) of the instantaneous
            osculating eccentricity computed from the eccentricity vector
            e = (1/mu) (v x h) - r_hat, where h = r x v and r_hat is the radial
            unit vector. Returned as NaN if neither `mu` nor `central_mass` is
            provided, if `coords` carries no velocities, or if numerical issues
            occur.

    Raises
    ------
    ValueError
        If `orbits` is empty, is not a recognized container of pairs, or holds a
        pair whose times and coords disagree in length.

    Notes
    -----
    - The column names are `min_pericenter_dist` and `max_apocenter_dist`, not
      `r_peri` and `r_apo`.
    - The extrema detection uses a local three-point comparison (R(t) vs R(t±Δt));
      this is simple and efficient but sensitive to sampling. Pre-filtering or a
      stricter peak-finding routine may be required for noisy / undersampled data.
    - The FFT-based period requires a uniform sampling interval `dt`, taken per
      orbit as ``times[1] - times[0]`` after sorting. Uneven grids raise a
      ``RuntimeWarning`` and still return a period, which is then approximate.
    - The osculating eccentricity assumes a point-mass central potential. For
      extended or time-dependent potentials the osculating e(t) has only local meaning.
    - Units must be consistent when using `central_mass` or `mu`. The default G
      assumes r in kpc, v in km/s, mass in Msun. If your units differ, pass `mu`
      in compatible units instead of `central_mass`.
    - Orbits with fewer than three time samples return NaN for every
      extremum-derived column and zero pericenters, rather than raising.

    Examples
    --------
    >>> # a list of (times, coords) pairs, in any time direction
    >>> df = compute_orbit_properties([(t0, c0), (t1, c1)], central_mass=1e12)
    >>> df[['min_pericenter_dist', 'max_apocenter_dist', 'eccentricity_geo']]

    >>> # the (n_orbits, 2) object array the earlier implementation required
    >>> arr = np.empty((n, 2), dtype=object)
    >>> for i in range(n):
    ...     arr[i, 0], arr[i, 1] = times[i], coords[i]
    >>> df = compute_orbit_properties(arr)

    """
    pairs = normalize_orbits(orbits)
    _warn_on_nonuniform_sampling(pairs)

    mu_val = None
    if mu is not None:
        mu_val = mu
    elif central_mass is not None:
        mu_val = G * central_mass

    if mu_val is not None and any(c.shape[1] < 6 for _t, c in pairs):
        warnings.warn(
            "A gravitational parameter was given but some orbits carry fewer than six "
            "coordinate columns, so they have no velocities. Their "
            "'eccentricity_osculating' is NaN.",
            RuntimeWarning,
            stacklevel=2,
        )

    n_steps = {t.size for t, _c in pairs}
    n_cols = {c.shape[1] for _t, c in pairs}

    if len(n_steps) == 1 and len(n_cols) == 1:
        # The common case, one shared time grid. Stacked and done in one block,
        # which is both faster and the arrangement the published numbers came
        # out of.
        times = np.stack([t for t, _c in pairs])
        coords = np.stack([c for _t, c in pairs])
        block = _properties_block(times, coords, mu_val)
    else:
        # Ragged input, one orbit at a time through the same block. Every
        # operation in there is row-independent, so this agrees with the stacked
        # path exactly when the shapes happen to match.
        blocks = [
            _properties_block(t[None, :], c[None, :, :], mu_val) for t, c in pairs
        ]
        block = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}

    df = pd.DataFrame(block)

    if index is not None:
        index = pd.Index(index)
        if len(index) != len(df):
            raise ValueError(
                f"index has {len(index)} labels but there are {len(df)} orbits."
            )
        df.index = index

    return df
