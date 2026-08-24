# -*- coding: utf-8 -*-
"""
Figure helpers that are not part of any metric's definition.

:func:`summarize_bin_metrics` is the interactive superset of
:func:`stream_analysis.binned.compute_bin_diagnostics`. It computes the same
normalized-Wasserstein block, adds Fisher and Bonferroni combination of the
per-bin KS p-values, and draws a two-panel summary figure. The pipeline uses
``compute_bin_diagnostics``. This one is for looking at a single stream.

:func:`plot_binned_dispersion` draws the per-bin scatter of any quantity against
phi1, so the dispersion profile along the track can be looked at directly instead
of only through the scalar it collapses to.

The per-bin violin figure lives with the function that computes the bins, in
:mod:`stream_analysis.binned`, because separating it would have meant rewriting
that function rather than moving it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .binned import compute_local_binned_stats
from .config import BINNED
from .statistics import (
    _normalize_wasserstein,
    bonferroni_correction,
    combine_ks_pvalues_fisher,
)

__all__ = ["summarize_bin_metrics", "plot_binned_dispersion"]


def summarize_bin_metrics(
    df: pd.DataFrame,
    plot: bool = True,
    mc_trials: int = 2000,
    normal_ref_size: int = 20000,
    alpha: float = 0.05,
    seed: int = 0,
    dpi: int = 200,
) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Summarize a per-bin table, with an optional two-panel figure.

    Computes and returns:

      - median_wasserstein (median of df['wass_vs_norm'])
      - max_wasserstein  (max of df['wass_vs_norm'])
      - frac_p_gt_005    (fraction of bins with ks_p_vs_norm > 0.05)
      - median_ks_stat   (median of df['ks_stat_vs_norm'])  (lower ~ more Gaussian)
      - fisher_stat, fisher_p (combined KS p-value via Fisher)
      - bonferroni_flag, bonferroni_minp (result of bonferroni_correction on KS p-values)
      - per-bin wasserstein 95% thresholds and the normalized values built from them

    Parameters
    ----------
    df : pandas.DataFrame
        Expected columns: ['wass_vs_norm', 'ks_p_vs_norm', 'ks_stat_vs_norm', 'count'].
        Missing columns are filled with NaN on the returned copy. The caller's
        frame is not modified.
    plot : bool
        If True produce the two-row summary figure (Wasserstein bars + KS p-values).
    mc_trials, normal_ref_size, seed : int
        Accepted for signature compatibility with earlier versions that ran a
        Monte Carlo for the null thresholds. The thresholds now come from the
        precomputed power-law fit, so these three arguments are not used.
    alpha : float
        Significance level. Sets the KS reference lines on the figure and is
        forwarded to the Bonferroni correction.
    dpi : int
        Figure DPI.

    Returns
    -------
    metrics : dict[str, float]
        The summary numbers listed above.
    df_out : pandas.DataFrame
        A copy of `df` with `wass_thresh_95`, `norm_wass_to_95` and
        `flag_wass_under_95` added.

    Notes
    -----
    The docstring of the original described a 3-tuple return of
    ``fig_summary, metrics, df_out``. The code has always returned the 2-tuple
    ``metrics, df_out``, and the figure handle is discarded. The documentation
    above now matches the code. No behavior changed. Retrieve the figure with
    ``plt.gcf()`` immediately after the call if you need it.
    """
    # defensive copy
    df_out = df.copy()

    # ensure relevant columns exist
    for col in ["wass_vs_norm", "ks_p_vs_norm", "ks_stat_vs_norm", "count", "wass_vs_global"]:
        if col not in df_out.columns:
            df_out[col] = np.nan

    # Basic summary numbers
    wass_vals = df_out["wass_vs_norm"].dropna().values
    median_wd = float(np.nanmedian(wass_vals)) if wass_vals.size > 0 else np.nan
    max_wd = float(np.nanmax(wass_vals)) if wass_vals.size > 0 else np.nan

    try:
        wass_vals_global = df_out["wass_vs_global"].dropna().values
        median_wd_global = (
            float(np.nanmedian(wass_vals_global)) if wass_vals_global.size > 0 else np.nan
        )
        max_wd_global = float(np.nanmax(wass_vals_global)) if wass_vals_global.size > 0 else np.nan
    except Exception:
        wass_vals_global, median_wd_global, max_wd_global = np.nan, np.nan, np.nan

    ks_pvals = df_out["ks_p_vs_norm"].values
    # fraction of p-values > 0.05 (bins consistent with normal)
    valid_p = ~np.isnan(ks_pvals)
    if valid_p.sum() > 0:
        frac_p_gt_005 = float(np.sum(ks_pvals[valid_p] > 0.05) / valid_p.sum())
    else:
        frac_p_gt_005 = np.nan

    # median KS statistic (lower ~ closer to the null)
    ks_stats = df_out["ks_stat_vs_norm"].dropna().values
    median_ks_stat = float(np.nanmedian(ks_stats)) if ks_stats.size > 0 else np.nan

    # Fisher combined p-value for KS p-values
    fisher_stat, fisher_p = combine_ks_pvalues_fisher(list(df_out["ks_p_vs_norm"].values))

    # Bonferroni test on KS p-values
    bonf_flag, bonf_minp = bonferroni_correction(list(df_out["ks_p_vs_norm"].values), alpha=alpha)

    # ----- per-count Wasserstein thresholds from the precomputed null fit -----
    # Adds wass_thresh_95, norm_wass_to_95 and flag_wass_under_95 in place.
    _normalize_wasserstein(df_out)

    # Overall fraction flagged by Wasserstein
    if df_out["flag_wass_under_95"].notna().sum() > 0:
        frac_flag_wass = float(
            np.sum(df_out["flag_wass_under_95"].fillna(False))
            / df_out["flag_wass_under_95"].notna().sum()
        )
    else:
        frac_flag_wass = np.nan

    # Compose metrics dict
    metrics = dict(
        median_wasserstein=median_wd,
        max_wasserstein=max_wd,
        median_wasserstein_global=median_wd_global,
        max_wasserstein_global=max_wd_global,
        frac_p_gt_0_05=frac_p_gt_005,
        median_ks_stat=median_ks_stat,
        fisher_stat=fisher_stat,
        fisher_p=fisher_p,
        bonferroni_flag=bonf_flag,
        bonferroni_min_p=bonf_minp,
        frac_flag_wass_vs_95=frac_flag_wass,
    )

    # ----- plotting -----
    fig_summary = None
    if plot:
        fig_summary, axes = plt.subplots(2, 1, figsize=(10, 4), sharex=True, dpi=dpi)
        axw = axes[0]
        axk = axes[1]
        x = np.arange(len(df_out))
        width = 0.35

        # Plot Wasserstein bars
        axw.bar(
            x - width / 2,
            df_out["wass_vs_norm"].fillna(0.0),
            width=width,
            label="W vs N(0,1)",
            zorder=2,
        )

        # Plot per-bin threshold markers (as diamonds) and optionally join with a thin line
        axw.plot(
            x,
            df_out["wass_thresh_95"],
            linestyle="--",
            marker="D",
            color="0.3",
            label=f"{int((1 - alpha) * 100)}% W null thresh",
            zorder=3,
        )

        # Highlight bins that exceed threshold by red edge marker
        exceed_idx = np.where(~df_out["flag_wass_under_95"].fillna(True).values)[0]
        if exceed_idx.size > 0:
            axw.scatter(
                exceed_idx,
                df_out.loc[exceed_idx, "wass_vs_norm"],
                marker="o",
                facecolor="none",
                edgecolor="red",
                s=80,
                linewidths=1.5,
                label="exceeds thresh",
                zorder=5,
            )

        axw.set_ylabel("Wasserstein distance")
        axw.legend(frameon=False)
        axw.set_title("Per-bin Wasserstein distances")

        # KS p-values
        axk.plot(x, df_out["ks_p_vs_norm"], marker="o", label="KS p vs N(0,1)")
        bonf_alpha = alpha / max(1, (df_out["count"] > 0).sum())
        axk.axhline(alpha, linestyle="--", color="gray", label=f"alpha={alpha}")
        axk.axhline(bonf_alpha, linestyle=":", color="red", label=f"Bonferroni ({bonf_alpha:.2e})")
        axk.set_ylim(-0.02, 1.02)
        axk.set_ylabel("KS p-value")
        axk.set_xlabel("bin index")
        axk.legend(frameon=False)
        fig_summary.tight_layout()

    return metrics, df_out


def _as_stream_rows(name: str, values, n_streams: int, n_points: int) -> np.ndarray:
    """
    Broadcast a per-stream input to ``(n_streams, n_points)``.

    Parameters
    ----------
    name : str
        Argument name, used in the error message.
    values : array-like
        A single stream's row, or one row per stream.
    n_streams, n_points : int
        Target shape.

    Returns
    -------
    np.ndarray, shape (n_streams, n_points)

    Raises
    ------
    ValueError
        If the input has neither shape.
    """
    arr = np.asarray(values)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape != (n_streams, n_points):
        raise ValueError(
            f"{name} has shape {np.shape(values)}, expected ({n_points},) or "
            f"({n_streams}, {n_points}) to match phi1."
        )
    return arr


def plot_binned_dispersion(
    phi1: np.ndarray,
    quantity: np.ndarray,
    mask: np.ndarray | None = None,
    lengths: np.ndarray | float | None = None,
    *,
    bin_size: float = BINNED.bin_size,
    detrend_order: int = BINNED.quantity_detrend_order,
    quantity_name: str = "v_los",
    x_units: str = "deg",
    ax=None,
    labels: list[str] | None = None,
    errorbars: bool = True,
    min_count: int = 2,
    show_counts: bool = False,
    xlabel: str | None = None,
    ylabel: str | None = None,
    figsize: tuple[float, float] = (7.0, 4.0),
    dpi: int = 150,
    **plot_kwargs,
):
    """
    Plot the per-bin dispersion of a quantity along the stream track.

    One point per bin, at the bin centre, showing the standard deviation of the
    detrended quantity inside that bin. This is the ``std_<quantity_name>``
    column of :func:`stream_analysis.binned.compute_local_binned_stats`, the same
    number the width-variation metric ``C_w`` is built from, drawn against phi1
    rather than collapsed to a scalar.

    The detrending matters. A polynomial of order `detrend_order` in phi1 is
    removed from the quantity before binning, so what is plotted is the local
    scatter about the smooth trend along the track, not the raw scatter. For
    ``v_los`` that is the local velocity dispersion with the bulk gradient along
    the stream taken out.

    Parameters
    ----------
    phi1 : np.ndarray, shape (N,) or (S, N)
        Along-stream coordinates in degrees. One stream or several.
    quantity : np.ndarray, shape (N,) or (S, N)
        Per-particle quantity, for example line-of-sight velocity in km/s.
    mask : np.ndarray of bool, shape (N,) or (S, N), or None
        Membership mask. None keeps every particle.
    lengths : float, np.ndarray of shape (S,), or None
        Stream lengths in degrees. When given, phi1 is divided by the length
        before binning, so `bin_size` of 1/8 gives the eight equal-length bins
        of the paper regardless of how long each stream is. None bins the raw
        phi1, in which case `bin_size` is in degrees.
    bin_size : float, keyword-only
        Bin width in units of the rescaled phi1. The default 1/8 gives eight bins.
    detrend_order : int, keyword-only
        Order of the polynomial in phi1 removed before binning. Default 3, the
        paper's cubic. Pass 5 to match the polynomial
        :func:`stream_analysis.kinematics.compute_velocity_dispersion` removes,
        or 0 to bin the raw quantity.
    quantity_name : str, keyword-only
        Name of the quantity, used for the per-bin column and the default axis
        label.
    x_units : str, keyword-only
        "deg" plots bin centres in degrees, undoing the length rescaling. "length"
        plots them in units of the stream length, so every stream spans the same
        range and the bins line up. Ignored when `lengths` is None.
    ax : matplotlib.axes.Axes or None, keyword-only
        Axes to draw on. A new figure is made when None.
    labels : list of str or None, keyword-only
        Legend label per stream. Defaults to ``stream 0``, ``stream 1`` and so on,
        and no legend is drawn for a single unlabelled stream.
    errorbars : bool, keyword-only
        Draw the sampling uncertainty on each dispersion, ``s / sqrt(2 (n - 1))``,
        the standard error of a standard deviation for normal data. Horizontal
        bars always show the bin extent.
    min_count : int, keyword-only
        Bins holding fewer than this many particles are dropped rather than
        plotted. Two is the minimum for a ddof=1 standard deviation to exist.
    show_counts : bool, keyword-only
        Annotate each point with the number of particles in its bin.
    xlabel, ylabel : str or None, keyword-only
        Axis labels. Sensible defaults are built from `quantity_name` and
        `x_units`.
    figsize, dpi : keyword-only
        Passed to ``plt.subplots`` when `ax` is None.
    **plot_kwargs
        Forwarded to ``ax.errorbar``, for example ``marker``, ``color``, ``lw``.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes drawn on.
    df : pandas.DataFrame
        One row per plotted bin, with columns ``stream``, ``bin_left``,
        ``bin_right``, ``bin_center``, ``count``, ``std`` and ``std_err``.
        ``bin_left``, ``bin_right`` and ``bin_center`` are in the units of the
        x axis. Bins below `min_count` are absent.

    Raises
    ------
    ValueError
        If the inputs do not share a shape, if `lengths` has the wrong length,
        or if `x_units` is not "deg" or "length".

    Examples
    --------
    >>> lengths, widths, masks = sa.measure_stream_length_width(phi1, phi2)
    >>> ax, df = sa.plot_binned_dispersion(phi1, v_los, masks, lengths,
    ...                                    quantity_name="v_los")
    >>> df.groupby("stream")["std"].agg(["mean", "std"])  # the C_w ingredients
    """
    if x_units not in ("deg", "length"):
        raise ValueError(f"x_units must be 'deg' or 'length', got {x_units!r}.")

    phi1 = np.asarray(phi1)
    if phi1.ndim == 1:
        phi1 = phi1[None, :]
    if phi1.ndim != 2:
        raise ValueError(f"phi1 has {phi1.ndim} dimensions, expected 1 or 2.")

    n_streams, n_points = phi1.shape
    quantity = _as_stream_rows("quantity", quantity, n_streams, n_points)

    if mask is None:
        masks = np.ones((n_streams, n_points), dtype=bool)
    else:
        masks = _as_stream_rows("mask", mask, n_streams, n_points).astype(bool)

    if lengths is None:
        scales = np.ones(n_streams)
        rescaled = False
    else:
        scales = np.atleast_1d(np.asarray(lengths, dtype=float))
        if scales.size == 1:
            scales = np.repeat(scales, n_streams)
        if scales.shape != (n_streams,):
            raise ValueError(
                f"lengths has shape {np.shape(lengths)}, expected a scalar or ({n_streams},)."
            )
        rescaled = True

    # Undo the rescaling on the x axis only when the caller asked for degrees.
    x_scale = scales if (rescaled and x_units == "deg") else np.ones(n_streams)

    if ax is None:
        _fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    rows = []
    for s in range(n_streams):
        keep = masks[s]
        binned = compute_local_binned_stats(
            phi1[s, keep] / scales[s],
            quantity[s, keep],
            bin_size=bin_size,
            quantity_name=quantity_name,
            detrend_order=detrend_order,
        )

        std_col = f"std_{quantity_name}"
        counts = binned["count"].to_numpy()
        good = (counts >= min_count) & np.isfinite(binned[std_col].to_numpy())

        left = binned["bin_left"].to_numpy(dtype=float)[good] * x_scale[s]
        right = binned["bin_right"].to_numpy(dtype=float)[good] * x_scale[s]
        std = binned[std_col].to_numpy(dtype=float)[good]
        count = counts[good]
        center = 0.5 * (left + right)

        # Standard error of a sample standard deviation for normal data.
        with np.errstate(divide="ignore", invalid="ignore"):
            std_err = std / np.sqrt(2.0 * (count - 1))
        std_err = np.where(count > 1, std_err, np.nan)

        label = labels[s] if labels is not None else f"stream {s}"
        kwargs = dict(marker="o", capsize=2.5, lw=1.4, ms=5)
        kwargs.update(plot_kwargs)
        ax.errorbar(
            center,
            std,
            yerr=std_err if errorbars else None,
            xerr=0.5 * (right - left),
            label=label,
            **kwargs,
        )

        if show_counts:
            for xc, yc, nc in zip(center, std, count):
                ax.annotate(
                    f"{int(nc)}",
                    (xc, yc),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=7,
                )

        rows.append(
            pd.DataFrame(
                {
                    "stream": s,
                    "bin_left": left,
                    "bin_right": right,
                    "bin_center": center,
                    "count": count,
                    "std": std,
                    "std_err": std_err,
                }
            )
        )

    if xlabel is None:
        xlabel = r"$\phi_1$ [deg]" if not rescaled or x_units == "deg" else r"$\phi_1 / L$"
    if ylabel is None:
        # Underscores are escaped so a name like v_los reads as itself rather
        # than as a subscript once matplotlib's mathtext gets hold of it.
        ylabel = rf"$\sigma$({quantity_name.replace('_', r'\_')})"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if labels is not None or n_streams > 1:
        ax.legend(frameon=False)

    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["stream", "bin_left", "bin_right", "bin_center", "count", "std", "std_err"]
    )
    return ax, df
