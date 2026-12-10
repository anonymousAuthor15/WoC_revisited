import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.api import WLS, add_constant
import matplotlib.pyplot as plt
from adjustText import adjust_text

from general_utils import load_from_file
from config import AUXILIARY_DIR
from dataset_utils import df as crowd
import palette as pal

ORDERED_DOMAINS = load_from_file(f"{AUXILIARY_DIR}/ordered_domains.json")
C_PER_DOMAIN = load_from_file(f"{AUXILIARY_DIR}/c_per_domain.json")

def regression_line(results, fit_on, cluster):
    if fit_on == "all":
        x_fit = np.asarray(results["X_all"], dtype=float)
        y_fit = np.asarray(results["Y_all"], dtype=float)
        w_fit = None

    elif fit_on == "means":
        x_fit = np.asarray(results["X_means"], dtype=float)
        y_fit = np.asarray(results["Y_means"], dtype=float)
        w_fit = np.asarray(results["mean_weights"], dtype=float)

    else:
        raise ValueError(
            "fit_on must be one of: 'all', 'means'"
        )

    if len(x_fit) < 2:
        raise ValueError("Not enough points to fit a regression line.")


    X_fit = sm.add_constant(x_fit)

    if cluster:
        groups = np.asarray(results["G_all"])
        wls_results = WLS(y_fit, X_fit).fit(
            cov_type="cluster",
            cov_kwds={"groups": groups},
            use_t=True,
        )
    else:
        wls_results = WLS(y_fit, X_fit, weights=np.array(results["mean_weights"]) if fit_on == "means" else 1).fit()

    slope = wls_results.params[1]
    intercept = wls_results.params[0]
    r_squared = wls_results.rsquared
    p = wls_results.pvalues[1]
    r = wls_results.rsquared ** 0.5
    # se = wls_results.bse[0]
    ret = {
        "main": (slope, intercept, r_squared, p, r),
        "min_x_fit": np.min(x_fit),
        "max_x_fit": np.max(x_fit),
        "get_prediction": wls_results.get_prediction,
    }
    return ret

def compute_stats_for_regression(
        func_x,
        func_y,
        filter=lambda task_id: True,
        mae=True,                   # True -> MAE-like; False -> RMSE-like
        df=crowd
):
    X_all, Y_all, G_all = [], [], []

    X_means, Y_means = [], []
    mean_domain_ids = []
    mean_domain_names = []
    task_counts = []
    mean_weights = []

    domains_in_order = [
        d for d in ORDERED_DOMAINS.keys()
    ]

    eps = 1e-10

    for dom_idx, domain in enumerate(domains_in_order, start=1):
        task_ids = df.loc[
            df["domain_name"] == domain,
            "task_id"
        ].unique()

        y_list = None
        x_list = []
        n = 0

        for task_id in task_ids:

            # user-defined filtering
            if not filter(task_id):
                continue

            n += 1

            x = func_x(task_id)
            val = func_y(task_id) if mae else func_y(task_id) ** 2

            x_list.append(x)
            G_all.append(dom_idx)

            X_all.append(x)
            Y_all.append(
                val
                if not isinstance(val, (list, np.ndarray, tuple))
                else val[1] - val[0]
            )

            if y_list is None:
                y_list = np.array(
                    [val.copy()]
                    if isinstance(val, np.ndarray)
                    else [val]
                )
            else:
                y_list = np.append(
                    y_list,
                    np.array([val.copy()])
                    if isinstance(val, np.ndarray)
                    else np.array([val]),
                    axis=0
                )

        if n == 0:
            continue

        # ---------- domain means ----------
        domain_mean = (
            np.sum(y_list, axis=0) / n
            if mae
            else np.sqrt(np.sum(y_list, axis=0) / n)
        )

        y_mean = (
            domain_mean
            if isinstance(domain_mean, (int, float))
            else domain_mean[1] - domain_mean[0]
        )

        # IMPORTANT: use only tasks that passed the filters
        X_means.append(np.mean(x_list))
        Y_means.append(y_mean)

        mean_domain_ids.append(dom_idx)
        mean_domain_names.append(domain)
        task_counts.append(n)
        mean_weights.append(max(eps, n))  # weights for WLS

    return {
        "X_all": X_all,
        "Y_all": Y_all,
        "G_all": G_all,
        "X_means": X_means,
        "Y_means": Y_means,
        "mean_domain_ids": mean_domain_ids,
        "mean_domain_names": mean_domain_names,
        "task_counts": task_counts,
        "mean_weights": mean_weights,
    }


def all_tasks_regression(
    *,
    func_x,
    func_y,
    filter=lambda _: True,
    mae=True,

    ax=None,

    # labels / semantic options
    title=None,
    label=None,
    ylabel=None,
    xlabel="copying probability",
    color='black',

    # display options
    show_tasks=True,
    show_means=True,
    annotate_domain_means=True,
    empty_negatives=False,

    # regression
    fit_on="all",                # "all" | "means"
    cluster=False,
    show_fit=True,
    fit_label=True,
    box_fit_label=True,
    fit_label_scatter=True,
    show_corr=False,
    show_r_squared=False,
    joint_labels=False,
    conf_int=0.95,
    dashed_under_zero=False,

    # mean marker behavior
    equaldots=True,

    # extra
    xx = np.linspace(0.12, 0.68, 200),
    show_zero_line=False,
    return_data=False,

    # matplotlib kwargs
    task_args={},
    mean_args={},
    mean_label_args={},
    fit_args={},
    zero_line_args={},
    xlabel_args={},
    ylabel_args={},
    title_args={},
    grid_args={},
    legend_args={},
):
    """
    Plot task-level points, domain means, and regression fits.

    Set show_r_squared=True to label the fit with R² alone.

    Plot appearance is controlled through matplotlib kwargs dictionaries:

        task_args
        mean_args
        mean_label_args
        fit_args
        zero_line_args
        xlabel_args
        ylabel_args
        title_args
        grid_args
        legend_args

    Each dictionary starts from the old defaults and is updated with
    the supplied arguments.
    """

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    # ============================================================
    # Plot defaults
    # ============================================================

    default_task_args = {
        "s": 14,
        "alpha": 0.25,
        "color": color,
        "label": label if not (show_means or joint_labels) else None,
    }

    # Mean color keeps the old behavior: darker task color
    default_mean_color = color
    # make_color_darker(
    #     color,
    #     factor=0.7
    # )

    default_mean_args = {
        "s": 25,
        "marker": "h",
        "alpha": 0.9,
        "color": default_mean_color,
        "linewidths": 0.5,
        "label": label if not joint_labels else None
    }

    default_mean_label_args = {
        "fontsize": 10,
        "alpha": 0.7,
        "weight": "bold",
    }

    default_fit_args = {
        "color": color,
        "alpha": 0.7,
    }

    default_zero_line_args = {
        "color": "black",
        "ls": "--",
        "lw": 1,
    }

    default_xlabel_args = {
        "fontsize": 12,
    }

    default_ylabel_args = {
        "fontsize": 12,
    }

    default_title_args = {
        "fontsize": 14,
    }

    default_grid_args = {
        "visible": True,
        "axis": "both",
        "alpha": 0.25,
    }

    default_legend_args = {
        "fontsize": 10,
        "loc": "best",
        "frameon": True,
        "framealpha": 0.7,
    }    

    # ============================================================
    # Collect data
    # ============================================================

    results = compute_stats_for_regression(
        func_x=func_x,
        func_y=func_y,
        filter=filter,
        mae=mae,
    )

    # nothing to plot
    if (
        (not show_tasks or len(results["X_all"]) == 0)
        and
        (not show_means or len(results["X_means"]) == 0)
    ):
        print("No points to plot.")
        return ax

    # ============================================================
    # Plot tasks
    # ============================================================

    if show_tasks and len(results["X_all"]) > 0:
        ax.scatter(
            np.asarray(results["X_all"]),
            np.asarray(results["Y_all"]),
            **(default_task_args | task_args),
        )

    # ============================================================
    # Plot domain means
    # ============================================================

    current_mean_args = (default_mean_args | mean_args)
    mean_color = current_mean_args.get(
                "color",
                default_mean_color
            )

    if show_means and len(results["X_means"]) > 0:     
        # Preserve old equaldots behavior
        base_size = current_mean_args.pop("s")

        if equaldots:
            sizes = np.full(
                len(results["X_means"]),
                base_size,
                dtype=float
            )
        else:
            sizes = (
                base_size / 20
                * np.asarray(results["task_counts"], dtype=float)
            )

        current_mean_args["s"] = sizes

        # Preserve old hollow-negative behavior.
        # Only create facecolors automatically if the user did not
        # explicitly provide them.
        if "facecolors" not in current_mean_args:
            current_mean_args["facecolors"] = np.array([
                "white"
                if y < 0 and empty_negatives
                else mean_color
                for y in results["Y_means"]
            ])

        ax.scatter(
            np.asarray(results["X_means"]),
            np.asarray(results["Y_means"]),
            **current_mean_args,
        )

        # ---------- domain annotations ----------
        if annotate_domain_means:
            texts = []
            for x, domain, ym in zip(
                results["X_means"],
                results["mean_domain_names"],
                results["Y_means"],
            ):
                txt_label = (
                    ORDERED_DOMAINS[domain]
                    if domain in ORDERED_DOMAINS
                    else str(domain)
                )

                texts.append(
                    ax.text(
                    x,
                    ym,
                    txt_label,
                    **(default_mean_label_args | mean_label_args),
                    )
                )

            adjust_text(
                texts,
                ax=ax,
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    # ============================================================
    # Zero line
    # ============================================================

    if show_zero_line:
        ax.axhline(
            0,
            **(default_zero_line_args | zero_line_args),
        )

    # ============================================================
    # Regression
    # ============================================================

    slope = None
    intercept = None
    p = None
    r_squared = None

    if show_fit:
        try:
            regression_results = regression_line(results, fit_on, cluster)
            slope, intercept, r_squared, p, r = regression_results['main']

            lab = f"{label}\n" if joint_labels else ""

            if fit_label:
                if show_r_squared:
                    lab += rf"$R^2 = {r_squared:.2f}$"
                elif show_corr:
                    if r_squared is not None:
                        lab += (
                            f"ρ={r:.2g}"
                            f"{f', p={p:.2g}' if p is not None else ''}"
                        )
                    else:
                        lab += "ρ=N/A"
                else:
                    lab += (
                        f"β={slope:.2f}"
                        f"{f', p={p:.2g}' if p is not None else ''}"
                    )
            else:
                lab = None

            # put lab in a text box if it is not None
            if lab is not None and box_fit_label:
                ax.text(
                    0.03,
                    0.97,
                    lab,
                    transform=ax.transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.5),
                )

            current_fit_args = (default_fit_args 
                                | { 'color': mean_color } 
                                | fit_args)

            if str(xx) == 'default':
                xx = np.linspace(
                    regression_results['min_x_fit'],
                    regression_results['max_x_fit'],
                    200
                )

            if dashed_under_zero:
                # Create a mask for the part of the line that is below zero
                mask = (slope * xx + intercept) < 0
                ax.plot(
                    xx[~mask],
                    slope * xx[~mask] + intercept,
                    **current_fit_args,
                )
                ax.plot(
                    xx[mask],
                    slope * xx[mask] + intercept,
                    **(current_fit_args | {"ls": "--", 'label': None}),
                )
            else:
                ax.plot(
                    xx,
                    slope * xx + intercept,
                    **current_fit_args,
                )

            pred = regression_results['get_prediction'](add_constant(xx))
            band = pred.conf_int(alpha=1-conf_int)        # columns: lower, upper
            ax.fill_between(xx, band[:, 0], band[:, 1], color=mean_color, alpha=0.15)

            if not box_fit_label and fit_label:
                # add a legend entry for the regression line
                if fit_label_scatter:
                    ax.scatter(
                        [],
                        [],
                        alpha=current_mean_args.get("alpha", 0.9),
                        color=mean_color,
                        label=lab,
                        marker=current_mean_args.get("marker", "s"),
                        s=current_mean_args.get("s", 25)[0] if isinstance(current_mean_args.get("s", 25), (list, np.ndarray)) else current_mean_args.get("s", 25),
                        lw=current_fit_args.get("lw", current_fit_args.get("linewidth", 1)),
                    )
                else:
                    ax.plot(
                        [],
                        [],
                        alpha=current_fit_args.get("alpha", 0.7),
                        color=mean_color,
                        label=lab,
                        ls=current_fit_args.get("ls", "-"),
                        lw=current_fit_args.get("lw", current_fit_args.get("linewidth", 1)),
                    )
                

            
            # change the label marker to the marker used for the means, if any
            # but do not change the actual line marker, which is usually None
           

        except Exception as e:
            print("Not enough points for regression fit. Error: {}".format(e))

    # ============================================================
    # Axes
    # ============================================================

    ax.set_xlabel(
        xlabel if xlabel != "default" else "copying parameter",
        **(default_xlabel_args | xlabel_args),
    )

    ax.set_ylabel(
        ylabel if ylabel != "default" else "percentile score",
        **(default_ylabel_args | ylabel_args),
    )

    ax.set_title(
        title,
        **(default_title_args | title_args),
    )

    ax.grid(**(default_grid_args | grid_args))

    if ax.get_legend_handles_labels()[0]:
        ax.legend(**(default_legend_args | legend_args))

    # ============================================================
    # Return data
    # ============================================================    

    if return_data:
        return {
            "X_all": np.asarray(results["X_all"]),
            "Y_all": np.asarray(results["Y_all"]),
            "X_means": np.asarray(results["X_means"]),
            "Y_means": np.asarray(results["Y_means"]),
            "domains": list(results["mean_domain_names"]),
            "task_counts": np.asarray(results["task_counts"]),
            "mean_weights": np.asarray(results["mean_weights"]),
            "fitting": {
                "slope": slope,
                "intercept": intercept,
                "p_value": p,
                "r_squared": r_squared,
            },
        }

    return ax

def main_result(ax, task_params_dict,
                base2={}, func_y=None, 
                color_diff=pal.LIGHT_PURPLE,
                df=crowd):
    
    def my_func_y(id, task_id):
        if id < 2:
            return task_params_dict[task_id]['scores'][id]
        return task_params_dict[task_id]['scores'][1] - task_params_dict[task_id]['scores'][0]
    if func_y is not None:
        my_func_y = func_y

    base=dict( 
        title=None,
        fit_on="means",
        task_args={'alpha':0.0},
        mean_args=dict(alpha=0.6, marker='h', s=30),
        ylabel_args={
            'fontsize': 13,
        },
        xlabel_args={
            'fontsize': 13,
        },
        legend_args={
            'fontsize': 8,
        },
        grid_args={
            'alpha': 0.3,
            'axis' : 'x'
        },
        fit_args={
            'lw': 2,
        },
        ylabel='percentile score',

        show_fit=0,
        fit_label=0,
        conf_int=1,
        annotate_domain_means=0,

        ax=ax,
        # filter= lambda t: correct_dict[t] <= 0.1, #  and task_params_dict[t]['domain'] not in ['prediction_business'], # ['prediction_political', 'prediction_oscars'],
        # return_data=False,
        func_x=lambda task_id: task_params_dict[task_id]['c'],
        xx=np.linspace(0.1, 0.8, 100) 
    ) 

    all_tasks_regression(
        **(base | 
            dict( 
            func_y=lambda task_id: my_func_y(0, task_id),
            label='Control',
            color=pal.CONTROL,
            ) | base2
        )
    )

    all_tasks_regression(
        **(base | 
            dict( 
            func_y=lambda task_id: my_func_y(1, task_id),
            label='Social influence',
            color=pal.CONSENSUS,
            ) | base2
        )
    )

    all_tasks_regression( 
        func_y=lambda task_id: my_func_y(2, task_id),
        **(base | 
        dict(
            task_args={'alpha':0.05},
            show_zero_line=True,
            color=color_diff, # "#A841AE",
            label='Difference',
            show_fit=1,
            fit_label=1,
            box_fit_label=0, joint_labels=1,
            conf_int=0.95,
            annotate_domain_means=1,
            mean_label_args=dict(fontsize=9,),
            mean_args=dict(marker='D', alpha=0.7, s=15),
            ) | base2
        )
    )

    for domain in ORDERED_DOMAINS.keys():
        control_score = np.mean([task_params_dict[task]['scores'][0] for task in df.loc[df['domain_name'] == domain, 'task_id'].unique()])
        consensus_score = np.mean([task_params_dict[task]['scores'][1] for task in df.loc[df['domain_name'] == domain, 'task_id'].unique()])
        # make an arrow from the control score to the consensus score at the x position of c_per_domain[domain]
        # colored by whether the consensus score is higher or lower than the control score
        ax.annotate('', xy=(C_PER_DOMAIN[domain], consensus_score), xytext=(C_PER_DOMAIN[domain], control_score),
                    arrowprops=dict(arrowstyle='->', color=pal.CONSENSUS if consensus_score > control_score else pal.CONTROL, lw=1.5, alpha=0.8, 
                                    mutation_scale=4,  # smaller arrowhead
                                    ))

    ax.set_xlim(0.1,0.75)



def main_result_MSE(ax, task_params_dict, 
                    base2={}, func_y=None, color_diff="#0C0053"):
    def my_func_y(id, task_id):
        if id < 2:
            return task_params_dict[task_id]['scores'][id]
        return task_params_dict[task_id]['scores'][1] - task_params_dict[task_id]['scores'][0]
    if func_y is not None:
        my_func_y = func_y

    base=dict( 
        title=None,
        fit_on="means",
        task_args={'alpha':0.0},
        ylabel_args={
            'fontsize': 13,
        },
        xlabel_args={
            'fontsize': 13,
        },
        legend_args={
            'fontsize': 8,
        },
        grid_args={
            'alpha': 0.0,
        },
        fit_args={
            'lw': 2,
        },
        ylabel='percentile score',

        show_fit=0,
        fit_label=0,
        conf_int=1,
        annotate_domain_means=0,
        mean_args={
            'marker':'h',
            'alpha': 0.5,
            's': 30,
        },
        ax=ax,
        # filter= lambda t: correct_dict[t] <= 0.1, #  and task_params_dict[t]['domain'] not in ['prediction_business'], # ['prediction_political', 'prediction_oscars'],
        # return_data=False,
        func_x=lambda task_id: task_params_dict[task_id]['c'],
        xx=np.linspace(0.1, 0.8, 100) 
    ) 

    all_tasks_regression(
        **(base | 
            dict( 
            func_y=lambda task_id: my_func_y(0, task_id),
            label='Control',
            color=pal.CONTROL,
            dashed_under_zero=True,
            show_fit=True,
            fit_args={"lw": 1.2, "ls": "--"},
            conf_int=False,
            ) | base2
        )
    )

    all_tasks_regression(
        **(base | 
            dict( 
            func_y=lambda task_id: my_func_y(1, task_id),
            label='Social influence',
            color=pal.CONSENSUS,
            dashed_under_zero=True,
            show_fit=True,
            fit_args={"lw": 1.2, "ls": "--"},
            conf_int=False,
            ) | base2
        )
    )

    all_tasks_regression( 
        func_y=lambda task_id: my_func_y(2, task_id),
        **(base | 
        dict(
            task_args={'alpha':0.05},
            show_zero_line=True,
            color=color_diff, # "#A841AE",
            label='Difference',
            show_fit=1,
            fit_label=1,
            conf_int=0.95,
            annotate_domain_means=1,
            joint_labels=0,
            mean_args={
                'marker':'D',
                'alpha': 0.8,
                's' : 20,
            },
            mean_label_args=dict(fontsize=9,)
            ) | base2
        )
    )

    if 'mae' not in base2 or base2['mae'] == 1:
        func_aggr = np.mean
    else:
        # root mean square error
        func_aggr = lambda x: np.sqrt(np.mean(np.square(x)))

    for domain in ORDERED_DOMAINS.keys():
        control_score = func_aggr([my_func_y(0, task_id) for task_id in [t for t in task_params_dict.keys() if task_params_dict[t]['domain'] == domain]])
        consensus_score = func_aggr([my_func_y(1, task_id) for task_id in [t for t in task_params_dict.keys() if task_params_dict[t]['domain'] == domain]])
        ax.annotate('', xy=(C_PER_DOMAIN[domain], consensus_score), xytext=(C_PER_DOMAIN[domain], control_score),
                    arrowprops=dict(arrowstyle='->', color=pal.CONSENSUS if consensus_score < control_score else pal.CONTROL, lw=1.5, alpha=0.8, 
                                    mutation_scale=4,  # smaller arrowhead
                                )
                    )

    ax.set_xlim(0.1,0.75)

def start_cuttoff(task_params_dict, ps = [0.1, 0.25, 0.5], 
                  condition=0,
                  common_kwargs=None, 
                  ax=None, 
                  label=None,):
    """
    common_kwargs: dict of keyword args passed into plot_tasks_vs_mu_c for every subplot.
                  Per-subplot overrides (acc, ax, title, etc.) will still be applied.
    """
    if common_kwargs is None:
        common_kwargs = {}

    if ax is None:
        f, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True, sharex=True)
    
    ax = ax.reshape(1, 3)

    ax[0][0].set_ylim(0, 1.1)

    # defaults shared across all calls (you can override any via common_kwargs)
    base = dict(
        mae=1,
        ylabel=None,
        xlabel=None,
        show_tasks=True,
        show_means=True,
        annotate_domain_means=True,
        equaldots=1,
        fit_on="all",
        show_fit=True,
        
        task_args={'alpha':0.1,
                   's': 10},
        mean_args={'alpha':0.8, 
                   's': 20},
        mean_label_args={'alpha':0.7, 
                         'fontsize': 8},
        legend_args={'fontsize':8},
        grid_args={'axis': 'y', 'alpha': 0.2},
        fit_label_scatter=0,
    )
    base.update(common_kwargs)

    panels = [
        ((0, ps[0]),     ax[0][0], f"({0:.2f}, {ps[0]:.2f}]"),
        ((ps[0], ps[1]), ax[0][1], f"({ps[0]:.2f}, {ps[1]:.2f}]"),
        ((ps[1], 1),     ax[0][2], f"({ps[1]:.2f}, {1:.2f}]"),
    ]

    for acc_rng, ax_ij, ttl in panels:
        all_tasks_regression(
            **base,
            filter=lambda task_id: acc_rng[0] < task_params_dict[task_id]['starting_accuracy'][condition] <= acc_rng[1],
            ax=ax_ij,
            title=ttl,
            # label=label if ax_ij == ax[0][0] else None,
        )

    for j in range(3):
        ax[0][j].set_xlabel("")

    for j in range(1,3):
        ax[0][j].set_ylabel("")

    plt.tight_layout()
    # plt.show()
