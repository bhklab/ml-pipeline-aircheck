import yaml
import pandas as pd
import os
import re
from datetime import datetime
import warnings

# Every run folder lives under this one directory, so run output can be ignored by git once --
# `Runs/` in .gitignore -- instead of needing a new line for each run_name. Run folders hold models,
# prediction parquets and plots: output, never source, and far too big to belong in the repository.
RUNS_ROOT_DIRNAME = "Runs"


def run_folder_path(config):
    """Where this config's run output goes: Runs/<run_name>.

    An absolute run_name is honoured as given, for output kept outside the repository, and a
    run_name that already starts with Runs/ is not nested twice -- so an existing folder can be
    moved under Runs/ and keep working either way it is written.
    """
    run_name = str(config['run_name'])
    if os.path.isabs(run_name):
        return run_name
    normalised = os.path.normpath(run_name)
    if normalised.split(os.sep)[0] == RUNS_ROOT_DIRNAME:
        return normalised
    return os.path.join(RUNS_ROOT_DIRNAME, normalised)
#==============================================================================
def read_config(config_name):
    config = validate_config(config_name)
    print("Configuration file is valid and complete.----", config)
    
    '''with open(config_name, 'r') as file:
        config = yaml.safe_load(file)'''
        

    RunFolderName = run_folder_path(config)
    os.makedirs(RunFolderName, exist_ok=True)


    # Save config to this path
    config_path_in_folder = os.path.join(RunFolderName, config_name)
    with open(config_path_in_folder, 'w') as f:
        yaml.dump(config, f)

    return config, RunFolderName
#==============================================================================
def write_results_csv(experiment_results, RunFolderName):
    # Convert all values to strings, handling lists properly
    results_row = {
        k: ','.join(map(str, v)) if isinstance(v, list) else str(v) 
        for k, v in experiment_results.items()
    }
    
    results_csv_path = os.path.join(RunFolderName, "results.csv")
    
    # Add Date and Time
    now = datetime.now()
    results_row["Date"] = now.date().isoformat()
    results_row["Time"] = now.strftime("%H:%M:%S")

    # Create new file if needed
    if not os.path.exists(results_csv_path):
        df = pd.DataFrame(columns=list(results_row.keys()))
        df.to_csv(results_csv_path, index=False)
    
    # Append row
    df_existing = pd.read_csv(results_csv_path)
    df_existing = pd.concat([df_existing, pd.DataFrame([results_row])], ignore_index=True)
    df_existing.to_csv(results_csv_path, index=False)

#==============================================================================
# Function to validate the configuration file
def validate_config(config_path):
    errors = []
    #-------------------------------
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file) 
    #-------------------------------
    # Default values for missing keys
    default_values = {
        'run_name': 'Results',
        'protein_name': 'protein_name',
        'Train': 'N',
        'Test': 'N',
        'train_data': [],
        'test_data': [],
        'desired_columns': ['ECFP4'],
        'label_column_train': ['LABEL'],
        'label_column_test': ['LABEL'],
        'nrows_train': None,
        'nrows_test': None,
        'feature_fusion_method': 'None',
        'balance_flag': False,
        'balance_ratios': [1],
        'desired_models': ['rf'],
        'hyperparameters_tuning': 'N',
        'hyperparameters': {},
        'Nfold': 2,
        'trainfile_for_modelselection': [],
        'evaluationfile_for_modelselection': [],
        'evaluation_column': ['Test_F1 Score', 'Test_Precision', 'Test_Recall', 'Test_Accuracy', 'Test_PlatePPV', 'Test_DivPlatePPV'],
        'crossvalidation_column': ['CV_F1 Score', 'CV_Precision', 'CV_Recall', 'CV_Accuracy', 'CV_PlatePPV', 'CV_DivPlatePPV'],
        'Fusion': 'N',
        'num_top_models': 5,
        'conformal_prediction': 'N',
        'confromal_test_size': 0.3,
        'confromal_confidence_level': 0.95,
        'smiles_column': 'SMILES',
        'chemistry_filters': 'Y'
    }

    # Screening defaults, filled in SILENTLY. Every other missing key warns, but
    # these only matter to the screen-* steps: a config that never screens would
    # otherwise print a dozen warnings on every single run.
    screening_defaults = {
        'screen_data': [],
        'nrows_screen': None,
        'screen_selection_basis': 'test',
        'screen_selection_test_file': '',
        'screen_fingerprints': ['ECFP4'],
        'screen_fingerprint_batch_size': 10000,
        'screen_top_n_per_model': 1000,
        'screen_cluster_algorithm': 'leader',
        'screen_cluster_fingerprint': 'ECFP4',
        # Jaccard DISTANCE (1 - Tanimoto similarity), matching
        # code-clustering-Luca's --distance-threshold. 0.65 distance == 0.35 similarity.
        'screen_cluster_distance_threshold': 0.65,
        'screen_cluster_linkage': 'average',
        'screen_max_representatives': 0,
    }

    # Set default values and warn user
    for key, default_value in default_values.items():
        if key not in config:
            config[key] = default_value
            warnings.warn(f"Config key '{key}' missing. Default value '{default_value}' has been set.")

    for key, default_value in screening_defaults.items():
        config.setdefault(key, default_value)

    #--------------------------------

    # Validate Train and Test (Required)
    if config.get('Train') not in ['Y', 'N', 'n', 'y']:
        errors.append("The 'Train' field is required in the configuration file and must be set to 'Y/y' (yes) or 'N/n' (no).")

    if config.get('Test') not in ['Y', 'N', 'n', 'y']:
        errors.append("The 'Test' field is required in the configuration file and must be set to 'Y/y' (yes) or 'N/n' (no).")
        
    if config.get('chemistry_filters') not in ['Y', 'N', 'n', 'y']:
        errors.append("The 'chemistry_filters' field is required in the configuration file and must be set to 'Y/y' (yes) or 'N/n' (no).")

    # Validate the screening knobs. Checked even when screen_data is empty, so a
    # typo surfaces now rather than after a library has been fingerprinted.
    if str(config.get('screen_selection_basis')).lower() not in ['cv', 'test']:
        errors.append("'screen_selection_basis' must be 'cv' or 'test'. Got: "
                      f"{config.get('screen_selection_basis')}")

    if str(config.get('screen_cluster_algorithm')).lower() not in [
            'leader', 'butina', 'agglomerative']:
        errors.append("'screen_cluster_algorithm' must be 'leader', 'butina' or "
                      f"'agglomerative'. Got: {config.get('screen_cluster_algorithm')}")

    screen_distance = config.get('screen_cluster_distance_threshold')
    if not isinstance(screen_distance, (int, float)) or not (0 < screen_distance < 1):
        errors.append("'screen_cluster_distance_threshold' is a Jaccard DISTANCE "
                      "(1 - Tanimoto similarity) and must be between 0 and 1. "
                      f"Got: {screen_distance}")

    screen_top_n = config.get('screen_top_n_per_model')
    if not isinstance(screen_top_n, int) or screen_top_n <= 0:
        errors.append("'screen_top_n_per_model' must be a positive integer. "
                      f"Got: {screen_top_n}")

    if config.get('conformal_prediction') not in ['Y', 'N', 'n', 'y']:
        errors.append("The 'conformal_prediction' field is required in the configuration file and must be set to 'Y/y' (yes) or 'N/n' (no).")
    # Validate Conformal Test Size and Confidence Level
    for key in ['confromal_test_size', 'confromal_confidence_level']:
        value = config.get(key)
        if not isinstance(value, (float, int)) or not (0 < value < 1):
            errors.append(f"'{key}' must be a float between 0 and 1. Got: {value}")    
    
    # Validate Train and Test Data Paths (Required)
    if not isinstance(config.get('train_data'), list):
        errors.append("train_data must be a list of paths.")
    else:
        for path in config['train_data']:
            if not os.path.exists(path):
                errors.append(f"Train data path not found: {path}")

    if not isinstance(config.get('test_data'), list):
        errors.append("test_data must be a list of paths.")
    else:
        for path in config['test_data']:
            if not os.path.exists(path):
                errors.append(f"Test data path not found: {path}")

    # Validate Desired Columns (Default: Empty List)
    if not isinstance(config.get('desired_columns'), list):
        config['desired_columns'] = []  # Default value

    # Validate Label Columns (Required)
    if not isinstance(config.get('label_column_train'), list):
        errors.append("label_column_train must be a list.")
    if not isinstance(config.get('label_column_test'), list):
        errors.append("label_column_test must be a list.")

    # Validate Number of Rows for Train and Test (Default: None)
    if not isinstance(config.get('nrows_train'), (int, str)):
        config['nrows_train'] = None
    elif isinstance(config.get('nrows_train'), str) and config['nrows_train'].lower() == 'none':
        config['nrows_train'] = None

    if not isinstance(config.get('nrows_test'), (int, str)):
        config['nrows_test'] = None
    elif isinstance(config.get('nrows_test'), str) and config['nrows_test'].lower() == 'none':
        config['nrows_test'] = None

    # Validate Feature Fusion Method (Default: None). Accepts a single string or a list.
    valid_fusion_methods = ['None', 'All', 'Pairwise']
    fm = config.get('feature_fusion_method')
    if isinstance(fm, list):
        if not fm or not all(m in valid_fusion_methods for m in fm):
            config['feature_fusion_method'] = 'None'
    elif fm not in valid_fusion_methods:
        config['feature_fusion_method'] = 'None'

    # Validate Balance Settings (Defaults)
    if not isinstance(config.get('balance_flag'), bool):
        config['balance_flag'] = False

    if not isinstance(config.get('balance_ratios'), list):
        config['balance_ratios'] = [1, 2]

    # Validate Model Names (Required)
    supported_models = ['rf', 'lr', 'svc', 'nb',
                        'dt', 'knn', 'gb', 'ada', 'bag', 'mlp', 'lgbm', 'catboost', 'tf_ff', 'tf_cnn1D',
                        'lgbmregressor', 'rfregressor', 'xgbregressor', 'catboostregressor', 'ridge']
    tf_models=["tf_ff","tf_cnn1D"]
    config['tf_models']= tf_models
    # Registry of regression-task models (continuous target). Keep in sync with
    # the supported_models list above when adding new regressors.
    regressor_models = ['lgbmregressor', 'rfregressor', 'xgbregressor', 'catboostregressor', 'ridge']
    config['regressor_models'] = regressor_models

    if not isinstance(config.get('desired_models'), list):
        errors.append("desired_models must be a list.")
    else:
        for model in config['desired_models']:
            if model not in supported_models:
                errors.append(f"Unsupported model: {model}")

    # If any regressor is requested, the continuous TRAIN target column is required
    # (the regressor needs something to fit against). The TEST target column is
    # OPTIONAL — when missing/empty, the pipeline simply skips RMSE/MAE/R^2 in the
    # test phase and still computes ranking + threshold metrics against
    # label_column_test as usual.
    desired = config.get('desired_models', []) or []
    if any(m in regressor_models for m in desired):
        rc_train = config.get('regression_column_train')
        if not isinstance(rc_train, list) or not rc_train:
            errors.append(
                "regression_column_train must be a non-empty list (e.g. [pIC50]) when "
                f"desired_models contains a regressor ({[m for m in desired if m in regressor_models]})."
            )
        # regression_column_test is intentionally allowed to be [] — no enforcement here.

    # Default the regression threshold so it never trips downstream code on classifier-only runs.
    rt = config.get('regression_threshold', 'median')
    if isinstance(rt, str) and rt.lower() == 'median':
        config['regression_threshold'] = 'median'
    else:
        try:
            config['regression_threshold'] = float(rt)
        except (TypeError, ValueError):
            config['regression_threshold'] = 'median'

    # Validate Hyperparameters (Default: Empty Dict)
    if not isinstance(config.get('hyperparameters'), dict):
        config['hyperparameters'] = {}

    # Validate Hyperparameter Tuning (Default: 'none')
    valid_tuning_modes = {'none', 'n', 'no', 'bayesian', 'optuna', 'y', 'yes'}
    ht = config.get('hyperparameters_tuning')
    if not isinstance(ht, str) or ht.lower() not in valid_tuning_modes:
        config['hyperparameters_tuning'] = 'none'

    # Validate Cross-Validation (Default: 2)
    if not isinstance(config.get('Nfold'), int) or config['Nfold'] < 2:
        config['Nfold'] = 2

    # Validate Model Selection (Defaults)
    if not isinstance(config.get('trainfile_for_modelselection'), list):
        config['trainfile_for_modelselection'] = []

    if not isinstance(config.get('evaluationfile_for_modelselection'), list):
        config['evaluationfile_for_modelselection'] = []

    if not isinstance(config.get('evaluation_column'), list):
        config['evaluation_column'] = ['Test_F1 Score', 'Test_Precision', 'Test_Recall', 'Test_Accuracy', 'Test_PlatePPV', 'Test_DivPlatePPV']
        
    if not isinstance(config.get('crossvalidation_column'), list):
        config['crossvalidation_column'] = ['CV_F1 Score', 'CV_Precision', 'CV_Recall', 'CV_Accuracy', 'CV_PlatePPV', 'CV_DivPlatePPV']

    # Validate Fusion Settings (Defaults)
    if config.get('Fusion') not in ['Y', 'N', 'n', 'y']:
        errors.append("The 'Fusion' field is required in the configuration file and must be set to 'Y/y' (yes) or 'N/n' (no).")

    if not isinstance(config.get('num_top_models'), int) or config['num_top_models'] <= 0:
        config['num_top_models'] = 5

    # Substitute the literal token "K" in evaluation_column / crossvalidation_column
    # with the value of area_hits_K, so changing area_hits_K doesn't require
    # editing the column lists. e.g. "Test_AreaHitsAtK" -> "Test_AreaHitsAt500".
    area_K = config.get('area_hits_K', 500)
    try:
        area_K = int(area_K)
    except (TypeError, ValueError):
        area_K = 500
    config['area_hits_K'] = area_K

    # The placeholder is a K that ENDS its word: 'AreaHitsAtK', 'AreaHitsAtK_norm', 'NDCG_at_K'.
    # What precedes it varies ('AtK', 'at_K'), so only the character after it tells the
    # placeholder from a K inside a word. Replacing every 'K' in the string instead -- which this
    # used to do, despite a comment claiming otherwise -- turns the real column 'Cohen Kappa'
    # into 'Cohen 500appa' and silently drops it from the ranking.
    k_placeholder = re.compile(r'K(?![A-Za-z0-9])')

    def _sub_K(items):
        if not isinstance(items, list):
            return items
        return [k_placeholder.sub(str(area_K), s) if isinstance(s, str) else s
                for s in items]

    if 'evaluation_column' in config:
        config['evaluation_column'] = _sub_K(config['evaluation_column'])
    if 'crossvalidation_column' in config:
        config['crossvalidation_column'] = _sub_K(config['crossvalidation_column'])

    # Output errors or return validated config
    if errors:
        raise ValueError("Configuration Error:\n" + "\n".join(errors))

    print("Configuration is valid and complete.")
    return config
#==============================================================================

