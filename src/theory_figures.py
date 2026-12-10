"""Theoretical influence curves and simulated dynamics."""

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
import pandas as pd
from scipy.stats import beta

from config import PLOTS_DIR

INFLUENCE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "influence", ("#4a1050", "#8a4a9e", "#9aa3c8", "#c8d3e6")
)


def influence_curve_values(L, U, mu_lambda=0.0, xs=None):
    """
    Return xs and the corresponding influence-curve values for the simple median model,
    with optional alpha ∈ [0,1].
    """
    if xs is None:
        xs = np.linspace(0, 1, 200)

    ys = np.empty_like(xs)
    mask_lo = xs < L
    mask_mid = (xs >= L) & (xs <= U)
    mask_hi = xs > U

    ys[mask_lo]  = mu_lambda*xs[mask_lo]  + (1-mu_lambda)*L
    ys[mask_mid] = xs[mask_mid]
    ys[mask_hi]  = mu_lambda*xs[mask_hi]  + (1-mu_lambda)*U
    return xs, ys

def plot_influence_curve(L, U, mu_lambda=0.0, ax=None, label=None, 
                         color='black', alpha=0.8, show_identity=1, 
                         flag=1, color_fill='lightgray',
                         ls='-', xs=None):
    """
    Plot the influence curve of the simple median model.
    - alpha=0: pure clamp to [L,U]
    - alpha!=0: sloped outside [L,U]
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6,4))

    xs, ys = influence_curve_values(L, U, mu_lambda, xs=xs)
    if show_identity > 0:
        ax.plot(xs, xs, linestyle='--', alpha=0.4, color='lightgray', label='y=x' if show_identity == 1 else None)

    lbl = label
    ax.plot(xs, ys, color=color, label=lbl, 
            linewidth=2, alpha=alpha, linestyle=ls)
    
    if flag:
        mask = (xs >= L) & (xs <= U)
        ax.fill_between(xs[mask], 0, xs[mask], 
                        color=color_fill, alpha=0.15)

    ax.set_xlim(xs.min(), xs.max()) 
    ax.set_ylim(xs.min(), xs.max()) 
    
    ax.set_xlabel('Observed median')
    ax.set_ylabel('Median response')
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='best')
    return ax

def plot_varying_copying():
    f, (ax1, ax2, cax) = plt.subplots(1, 3, figsize=(7, 3), gridspec_kw={'width_ratios': [1, 1, 0.05],}, sharey=True)
    ax = [ax2, ax1]

    a = 0.8
    b = 1.2

    median = beta.ppf(0.5, a, b)
    average = a / (a + b)

    mu_cs = np.linspace(0, 1, 6)  # ensure mu_c=0 is included
    norm_ = mcolors.Normalize(vmin=0, vmax=1)

    for i, mu_c in enumerate(mu_cs[::-1]):
        color = INFLUENCE_CMAP(norm_(mu_c))

        k = min(1, mu_c/(1-mu_c + 1e-5))

        L = beta.ppf(1/2 - k/2, a, b)
        U = beta.ppf(1/2 + k/2, a, b)

        plot_influence_curve(L=L, U=U, ax=ax[0], 
                             color=color, alpha=0.8, show_identity=(mu_c==0), color_fill=color)
    
    
        plot_influence_curve(L=average, U=average, ax=ax[1], mu_lambda=mu_c, 
                             color=color, alpha=0.8, show_identity=2 if mu_c==0 else 0)

    ax[0].axvline(median, ymax=median, color='black', linestyle=':', label='Median', alpha=0.5)
    ax[1].axvline(average, ymax=average, color='black', linestyle='-.', label='Mean', alpha=0.5)

    ax[1].set_xlabel('Observed mean\n(A)')
    ax[1].set_ylabel('Mean response')

    ax[0].legend()
    ax[1].legend()

    sm = cm.ScalarMappable(cmap=INFLUENCE_CMAP)
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=cax, orientation='vertical', label=r'c', shrink=0.75)

    ax[0].set_xlabel('Observed median\n(B)')
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}theory/influence_curve_varying_c.png', dpi=300)
    return f


def plot_varying_lambda():
    fig, ax = plt.subplots(figsize=(4.5,3.5))

    mu_c = 0.3

    lambdas = np.linspace(0, 1, 11)

    L = 0.28
    U = 0.58
    median = 0.4

    norm_ = mcolors.Normalize(vmin=0, vmax=1)

    for m_l in reversed(lambdas):
        plot_influence_curve(L=L, U=U, ax=ax, mu_lambda=m_l, 
                             color=INFLUENCE_CMAP(norm_(m_l)),
                             alpha=0.9, show_identity=(m_l==0))
    
    sm = cm.ScalarMappable(cmap=INFLUENCE_CMAP)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='vertical', label=r'$\lambda$', shrink=0.75)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='best')

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}theory/influence_curve_varying_lambda_c{mu_c:.2f}.png', dpi=300)
    return fig


def plot_beta_trajectories(path):
    records = pd.DataFrame(pd.read_pickle(path))
    N = len(records.results.iloc[0])
    c = 0.3
    k = c / (1 - c + 1e-5)
    setup = {
        "L": beta.ppf((1 - k) / 2, 2, 3),
        "U": beta.ppf((1 + k) / 2, 2, 3),
        "mean": 2 / 5,
        "median": beta.ppf(0.5, 2, 3),
    }
    sim_data = {
        condition: {
            "avgs": rows.loc[rows.statistic == "mean", "results"].tolist(),
            "medians": rows.loc[rows.statistic == "median", "results"].tolist(),
        }
        for condition, rows in records.groupby("condition")
    }
    linewidth, alpha = 0.5, 0.3
    fig, ax = plt.subplots(2, 2, figsize=(7, 6), sharex='col', sharey=True)

    ax = [[ax[0,1], ax[0,0]], [ax[1,1], ax[1,0]]]

    colors = ["#DB761E", "#371261"] 
    
    plot_influence_curve(L=setup['mean'], U=setup['mean'], ax=ax[0][1], 
                         color=colors[1], mu_lambda=c, show_identity=1, alpha=1)
    ax[0][1].set_xlabel("Observed mean")
    ax[0][1].set_ylabel("Mean response")
    ax[0][1].hlines(setup['mean'], 0, 1, color=colors[0], linestyle='-.', label=f'Mean')

    plot_influence_curve(L=setup['L'], U=setup['U'], ax=ax[1][1], 
                         color=colors[1], show_identity=2, flag=0, alpha=1)
    ax[1][1].hlines(setup['median'], 0, 1, color=colors[0], linestyle=':', label=f'Median')

    ax[1][1].fill_between([0, 1], setup['L'], setup['U'], color=colors[1], alpha=0.2)
    ax[1][0].fill_between([0, N], setup['L'], setup['U'], color=colors[1], alpha=0.2)
    
    for i in range(len(sim_data['c']['avgs'])):
        ax[0][0].plot(range(1, len(sim_data['no_c']['avgs'][i]) + 1), sim_data['no_c']['avgs'][i], 
                      color=colors[0], alpha=alpha, linewidth=linewidth, label='Control' if i==0 else "")
        ax[0][0].plot(range(1, len(sim_data['c']['avgs'][i]) + 1), sim_data['c']['avgs'][i], 
                      color=colors[1], alpha=alpha, linewidth=linewidth, label='Social influence' if i==0 else "")

        ax[1][0].plot(range(1, len(sim_data['no_c']['medians'][i]) + 1), sim_data['no_c']['medians'][i], 
                      color=colors[0], alpha=alpha, linewidth=linewidth)
        ax[1][0].plot(range(1, len(sim_data['c']['medians'][i]) + 1), sim_data['c']['medians'][i], 
                      color=colors[1], alpha=alpha, linewidth=linewidth)

    for i, j in [(0,1), (1,1)]:
        ax[i][j].set_xlim(0, 1)
        ax[i][j].set_ylim(0, 1)
        ax[i][j].legend(loc="best", fontsize=10)
    
    for i, j in [(0,0), (1,0)]:
        ax[i][j].set_ylabel("Empirical mean" if i==0 else "Empirical median")
        ax[i][j].set_xlabel("Agent")
        ax[i][j].set_xlim(1, N+1)
        ax[i][j].set_xscale("log")
    
    ax[0][0].legend(loc="best", fontsize=10)
    fig.savefig(f"{PLOTS_DIR}theory/trajectories_plot_c0.30.png", dpi=300)
    return fig


CS = [0.0, 0.15, 0.3, 0.45]
LAMBDAS = [0.0, 0.2, 0.5, 0.8]
STATS = ["mean", "median"]
TOL_median, TOL_avg = 0.01, 0.01
COLORS = ["#4a1050", "#8a4a9e", "#9aa3c8", "#c8d3e6"]  # dark -> light

def plot_convergence(out, data_dir, atol_med=0.01, atol_avg=0.01, show_tol=False):
    """Plot counts of runs that stay within tolerance of their final signal from t onward."""

    def time_to_convergence(seq, tolerance):
        seq = np.asarray(seq)
        outside = np.flatnonzero(np.abs(seq - seq[-1]) > tolerance)
        return int(outside[-1] + 2) if outside.size else 1
    from matplotlib.ticker import MaxNLocator

    tolerances = {
        "median": TOL_median if atol_med is None else atol_med,
        "mean": TOL_avg if atol_avg is None else atol_avg,
    }
    for tolerance in tolerances.values():
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Tolerances must be finite and nonnegative")

    fig, axes = plt.subplots(len(CS), len(STATS), figsize=(7, 8),
                             sharex=True, squeeze=False, sharey=True)
    summary_rows = []
    for col, statistic in enumerate(STATS):
        tolerance = tolerances[statistic]
        axes[0, col].set_title(f"{statistic.capitalize()} dynamics{fr' ($\epsilon$={tolerance:g})' if show_tol else ''}")
        for row, c in enumerate(CS):
            ax = axes[row, col]
            max_sims = 0
            horizon = None
            for lam, color in zip(LAMBDAS, COLORS):
                path = Path(data_dir) / f"sim_{statistic}_c{c:.2f}_lambda{lam:.2f}.pkl"
                df_ = pd.DataFrame(pd.read_pickle(path))
                if df_.empty:
                    raise ValueError(f"No simulations in {path}")
                lengths = (df_["users"] if "users" in df_ else df_["results"].map(len)).to_numpy()
                if np.any(lengths != lengths[0]) or (horizon is not None and horizon != lengths[0]):
                    raise ValueError(f"Inconsistent trajectory lengths in {path}")
                horizon = int(lengths[0])
                if {"tolerance", "last_update"}.issubset(df_.columns) and (df_["tolerance"] == tolerance).all():
                    T = df_["last_update"].to_numpy(dtype=int)
                elif tolerance == 0 and "last_update_exact" in df_.columns:
                    T = df_["last_update_exact"].to_numpy(dtype=int)
                elif "results" in df_:
                    T = df_["results"].apply(
                        lambda seq: time_to_convergence(seq, tolerance=tolerance)
                    ).to_numpy(dtype=int)
                else:
                    raise ValueError(f"{path} lacks trajectories for the requested tolerance")
                max_sims = max(max_sims, len(T))
                del df_

                sorted_times = np.sort(T)
                rank95 = (95 * len(T) + 99) // 100
                summary_rows.append({
                    "statistic": statistic,
                    "c": c,
                    "lambda": lam,
                    "tolerance": tolerance,
                    "n_sims": len(T),
                    "median_time": float(np.median(T)),
                    "p95_time": int(sorted_times[rank95 - 1]),
                })

                times, counts = np.unique(T, return_counts=True)
                x = np.r_[1, times, horizon]
                y = np.r_[0, np.cumsum(counts), len(T)]
                ax.step(x, y, where="post", color=color, lw=2, label=f"λ={lam}", alpha=0.9)

            ax.set_xlim(1, horizon)
            ax.set_ylim(0, max_sims * 1.02)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            if col == 0:
                ax.set_ylabel(f"c = {c:.2f}\nSimulations converged")
            if row == len(CS) - 1:
                ax.set_xlabel("Timestep")
            ax.set_xscale("log")

            ax.set_yticks(np.linspace(0, max_sims, 5))

    axes[-1, -1].legend(loc="lower right")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"saved {out}")
    summary = pd.DataFrame(summary_rows)
    fig.convergence_summary = summary
    return fig
