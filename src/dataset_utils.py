import numpy as np
import pandas as pd

from scipy.stats import skew, gmean
from scipy.stats import wasserstein_distance

from general_utils import *
from config import *

conditions = {0: "Control", 1: "Consensus", 2: "Most recent", 3: "Most confident"}
conditions_idx = {key: i for i, key in conditions.items()}
try:
    ORDERED_DOMAINS = load_from_file(f"{AUXILIARY_DIR}/ordered_domains.json")
    C_PER_DOMAIN = load_from_file(f"{AUXILIARY_DIR}/c_per_domain.json")
    TASK_PARAMS_DICT = load_from_file(f"{AUXILIARY_DIR}/task_params.json")
    TASK_PARAMS_DICT = convert_keys(TASK_PARAMS_DICT, to_type=int)
except Exception as e:
    print("Error loading auxiliary files:", e)


# load experiment data
df = pd.read_pickle(f'{EXPERIMENT_DIR}/crowd_full.pkl')    # Ensure the correct path
tasks = pd.read_csv(f'{EXPERIMENT_DIR}/original/tasks.csv.zip')  
domains = pd.read_csv(f'{EXPERIMENT_DIR}/original/domains.csv.zip')

# simple get functions to retrieve data for a given task_id and condition
def get_prompt(task_id):
    result = tasks.loc[tasks['task_id'] == task_id, 'prompt']
    return result.iloc[0] if not result.empty else None  # Return first match or None if not found

def get_correct_answer(task_id):
    result = tasks.loc[tasks['task_id'] == task_id, 'correct_answer']
    return float(result.iloc[0]) if not result.empty else None  # Return the correct answer or None if not found

def get_answers(task_id, condition='Control', df=df):
    try:
        # get answers as an array
        return df[df['task_id'] == task_id].groupby(['experimental_condition'])['answer'].apply(list).to_dict()[condition]
    except Exception as e:
        print("Wrong task_id, condition or data type", e)
        return None
    
def domain_func(domain, func, **kwargs):
    task_ids = df[df['domain_name'] == domain]['task_id'].unique()
    results = {}
    for task_id in task_ids:
        results[int(task_id)] = func(task_id, **kwargs)
    return results

# build a dictionary with precomputed info for each task and condition
def build_task_params_df(df=df, c_tolerance=0):
    """
    Precompute and store parameters for all tasks into a DataFrame.
    This avoids repeated calls to get_params() and normalization functions.
    """
    task_array = []
    all_tasks = df['task_id'].unique()

    disp = DisplayProgressBar(total=len(df['task_id'].unique()), prefix='Progress:', suffix='Complete', length=50)

    for task_id in all_tasks:
        try:
            # Store essential values
            params = task_params(task_id, df=df, c_tolerance=c_tolerance)
            task_array.append(params)
        except Exception as e:
            print(f"Error computing parameters for task {task_id}: {e}")
            continue
        disp.update()
    
    res = pd.DataFrame(task_array)
    res.set_index('task_id', inplace=True)
    return res


def task_params(task_id, df=df, c_tolerance=0, confidence=0.9):
    control = get_answers(task_id, condition='Control', df=df)
    control_meds = pd.Series(control).expanding().median().values

    consensus_ans = get_answers(task_id, condition='Consensus', df=df)
    consensus_meds = pd.Series(consensus_ans).expanding().median().values

    correct = get_correct_answer(task_id)

    # compute basic stats
    mu, sigma = norm.fit(control)
    std_dev = np.std(control, ddof=1)
    skewness = skew(control)
    
    if c_tolerance == 0:
        c = sum(consensus_ans[i] == consensus_meds[i-1] for i in range(3, len(consensus_ans))) / (len(consensus_ans) - 3)
    else:
        c = sum(abs(consensus_ans[i] - consensus_meds[i-1])/(consensus_meds[i-1]+0.01) <= c_tolerance for i in range(3, len(consensus_ans))) / (len(consensus_ans) - 3)

    k = min(1, c / (1 - c + 1e-5))

    # compute L, U, interval
    try:
        a, b, c1, c2 = find_ms(control, k, confidence=confidence)
    except Exception as e:
        print("Error in find_ms for task", task_id, e)
        raise e
    try:
        if c > 1/3:
            a_p, b_p, c1_p, c2_p = find_ms(control, 2*k-1, confidence=0.9)
        else:
            a_p, b_p, c1_p, c2_p = None, None, None, None
    except Exception as e:
        print("Error in find_ms for dominant interval for task", task_id, e)
        a_p, b_p, c1_p, c2_p = (None, None, None, None)
    
    ctrl_distances = sorted(-abs(np.array(control) - correct))
    normalizer_dist = normalize_func('perc', ctrl_distances)
    linear_normalizer = normalize_func('perc', control)

    scores = np.zeros(len(conditions))
    scores_avg = np.zeros(len(conditions))
    scores_gmean = np.zeros(len(conditions))
    scores_abs = np.zeros(len(conditions))
    absolute_error = np.zeros(len(conditions))
    last_upd = np.zeros(len(conditions))
    correct_perc = np.zeros(len(conditions))
    starting_accuracy = np.zeros(len(conditions))
    scores_mode = np.zeros(len(conditions))

    for idx, condition in conditions.items():
        ans = get_answers(task_id, condition=condition)
        meds = pd.Series(ans).expanding().median().values
        mode = np.mean(pd.Series(ans).mode()) if len(pd.Series(ans).mode()) > 0 else np.nan
        # compute scores for social conditions
        # compute starting point accuracy
        [scores[idx], 
         scores_avg[idx], 
         scores_gmean[idx], 
         starting_accuracy[idx],
         scores_mode[idx]] = percentile_score([meds[-1], 
                                               np.mean(ans), 
                                               gmean(np.array(ans)[np.array(ans) > 0]), 
                                               np.median(ans[:3]),
                                               mode], correct, control)

        # compute scores with mse, mae
        scores_abs[idx] = (linear_normalizer(np.median(ans)) - linear_normalizer(correct))
        # compute last median updates
        last_upd[idx] = max((i for i in range(1,len(meds)) if meds[i] != meds[i-1]), default=0)
        # compute percentage of correct answers within 10% of the correct answer
        correct_perc[idx] = sum(abs(x - correct)/(correct + 1e-2) <= 0.001 for x in ans) / len(ans)
        # compute correct perc in terms of std dev
        correct_perc[idx] = sum(abs(x - correct)/(std_dev + 1e-2) <= 0.01 for x in ans) / len(ans)
        # compute absolute error
        absolute_error[idx] = abs(np.median(ans) - correct)

    return {'task_id' : task_id,
            "domain" : domains.loc[domains['domain_id'] == tasks.loc[tasks['task_id'] == task_id, 'domain_id'].values[0], 'domain_name'].values[0],
            "prompt": get_prompt(task_id),

            "cons_ans" : list(consensus_ans),
            "ctrl_ans" : list(control),
            "cons_meds" : list(consensus_meds),
            "ctrl_meds" : list(control_meds),

            "mean" : np.mean(control),
            "gmean" : gmean(np.array(control)[np.array(control) > 0]),
            "median" : np.median(control),
            "ctrl_mode": np.mean(pd.Series(control).mode()) if len(pd.Series(ans).mode()) > 0 else np.nan,
            "cons_mode": np.mean(pd.Series(consensus_ans).mode()) if len(pd.Series(ans).mode()) > 0 else np.nan,
            "variance" : np.var(control),
            "std_dev" : std_dev,
            "mu" : mu, "sigma" : sigma,
            "skewness" : skewness,
            
            "scores" : list(scores),
            "scores_avg" : list(scores_avg),
            "scores_gmean" : list(scores_gmean),
            "scores_abs" : list(scores_abs),
            'scores_mode' : list(scores_mode),
            "starting_accuracy" : list(starting_accuracy),
            "last_median_update": list(last_upd),
            "perc_of_corrects" : list(correct_perc),
            "absolute_error" : list(absolute_error),

            # "kde" : None if not distr else construct_distribution_kde(control, show_distr, correct),

            "c" : c, "k" : k, 
            "final_median" : consensus_meds[-1],
            "correct" : correct,
            "correct_perc" : sum((x - correct)/(correct + 1e-2) <= 0.1 for x in control) / len(control),
            "median_distance" : abs(np.median(control) - correct),
            "mean_distance" : abs(np.mean(control) - correct),

            "L" : a, "U" : b,
            "conf_minus" : c1, "conf_plus" : c2,
            "dom_int": (a_p, b_p, c1_p, c2_p),
            }



def build_task_params(load=True):
    if load:
        return pd.DataFrame.from_dict(TASK_PARAMS_DICT, orient='index')
    print("Building task_params_df from scratch...")
    task_params_df = build_task_params_df(df=df, c_tolerance=0)
    task_params_df.to_pickle(f"{AUXILIARY_DIR}/task_params_df.pkl")
    save_to_json(task_params_df.to_dict(orient='index'), f"{AUXILIARY_DIR}/task_params")
    return task_params_df


def compute_avg_c_per_domain(task_params_dict=TASK_PARAMS_DICT):
    mu_c_dict = {}
    ranges = {}
    for domain in df['domain_name'].unique():
        # print(f"Domain: {domain}")
        cs = 0
        max_c = 0
        min_c = 1
        for task in df[df['domain_name'] == domain]['task_id'].unique():
            params = task_params_dict[task]
            cs += params['c']
            max_c = max(max_c, params['c'])
            min_c = min(min_c, params['c'])
        avg_c = cs / len(df[df['domain_name'] == domain]['task_id'].unique())
        mu_c_dict[domain] = avg_c
        ranges[domain] = (avg_c - min_c, max_c - avg_c)
    return mu_c_dict, ranges




def compute_cleaned_consensus(task_id, task_params_dict=TASK_PARAMS_DICT):
    """
    Function to compute the cleaned consensus and meds for a given task by removing answers that are copying the previous median.

    """
    consensus = np.array(task_params_dict[task_id]['cons_ans'])
    consensus_meds = np.array(task_params_dict[task_id]['cons_meds'])

    cleaned = consensus[[x for x in range(1, len(consensus)) if consensus[x] != consensus_meds[x-1]]]
    meds = consensus_meds[[x-1 for x in range(1, len(consensus)) if consensus[x] != consensus_meds[x-1]]]

    return {'cleaned_consensus': cleaned, 'cleaned_meds': meds}

def compute_ctrl_lambda(task_id, lamda):
    """
    Function to compute the control answers for a given task and lambda by removing copying answers from the consensus and adjusting the meds accordingly.
    
    :param task_id: id of the task to compute control answers for
    :param lamda: lambda parameter for weighting the meds in the control calculation (0 <= lamda < 1)
    """
    cleaned, meds = compute_cleaned_consensus(task_id).values()
    control_lambda = sorted((cleaned - lamda * meds) / (1 - lamda))
    return control_lambda

methods = {
        'wasserstein': {'func': lambda x: estimate_lambda(x, method='wasserstein'),
                        'color': '#f78fa7'},
        }

def estimate_lambda(task_ids, method='wasserstein', 
                    return_debug=1, plot=False, ax=None,
                    task_params_dict=TASK_PARAMS_DICT):
    """
    Function to estimate the lambda parameter for a given set of task ids by comparing the control answers to the adjusted consensus answers 
    using a specified method (e.g. minimizing Wasserstein distance).
    
    :param task_ids: list of task ids to use for lambda estimation
    :param method: method to use for comparing control and adjusted consensus answers (default: 'wasserstein')
    :param return_debug: whether to return additional debug information (default: 1, returns dict with best_lambda and intermediate values; if 0, returns only best_lambda)
    :param plot: whether to plot the lambda estimation results (default: False)
    :param ax: matplotlib axis to use for plotting (default: None)
    """
    cleaned = np.zeros(len(task_ids), dtype=object)
    meds = np.zeros(len(task_ids), dtype=object)
    control = np.zeros(len(task_ids), dtype=object)

    for i, task_id in enumerate(task_ids):
        cleaned[i], meds[i] = compute_cleaned_consensus(task_id).values()
        control[i] = sorted(np.array(task_params_dict[task_id]['ctrl_ans']))

    vals = []
    for lamda in np.linspace(0, 1, 100, endpoint=False):
        value = 0
        for i, task_id in enumerate(task_ids):
            control_lamda = sorted((cleaned[i] - lamda * meds[i]) / (1 - lamda))
            if method == 'wasserstein':
                res = wasserstein_distance(control[i], control_lamda)
                value += res
            else:
                raise ValueError(f"Unknown method {method}")
        
        vals.append(value)
        if lamda == 0 or value < best_value:
            best_value = value
            best_lambda = lamda

    if plot:
        if ax is None:
            f, ax = plt.subplots(figsize=(8,4))
        ax.plot(np.linspace(0, 1, 100, endpoint=False), vals, color = methods[method]['color'],
                alpha=1, label=f'{method.upper()}, λ = {best_lambda:.2f}', lw=3)
        ax.grid(True)
        ax.legend()

    if return_debug:
        return {'best_lambda': best_lambda,
                'cleaned_consensus': cleaned,
                'cleaned_meds': meds
                }
    return best_lambda

def build_lambda_fitting_dict(load=True):
    """"
    Function to build a dictionary of lambda fitting results for each domain and task, using the specified estimation method.
    :param load: whether to load precomputed results from disk if available (default: True)
    """
    if load:
        try:
            lambda_fitting_dict = load_from_file(f'{AUXILIARY_DIR}/lambda_fitting_per_domain_and_task.json')
            print("Loaded precomputed lambda_fitting_dict from disk.")
            return lambda_fitting_dict
        except Exception as e:
            print("Error loading precomputed lambda_fitting_dict:", e)
    
    lambda_fitting_dict = {}

    print("Building lambda_fitting_dict from scratch...")
    for domain in df['domain_name'].unique():
        task_ids = df[df['domain_name'] == domain]['task_id'].unique()
        lambda_fitting_dict[domain] = {}
        for method_name, method_dict in methods.items():
            est = method_dict['func'](task_ids)
            lambda_fitting_dict[domain][method_name] = est['best_lambda']

        for task in task_ids:
            task = int(task)
            task_est = {}
            for method_name, method_dict in methods.items():
                est_method = method_dict['func']([task])
                task_est[method_name] = est_method['best_lambda']
            lambda_fitting_dict[domain][task] = task_est

    save_to_json(lambda_fitting_dict, f'{AUXILIARY_DIR}/lambda_fitting_per_domain_and_task')
    return lambda_fitting_dict


