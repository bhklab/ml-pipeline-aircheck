"""Model variants: expansion, recipe identity, and on-disk layout.

A *variant* is one trained model for a given (train file, model, column) combo.
Two variants of the same combo differ in how the model was fitted -- different
explicit hyperparameters, or HPO instead of fixed parameters.

Layout under a run folder:

    {run}/Models/{train_file}_{model}_{column}/
        v1/        recipe.json  config.yaml  model.pkl  model_fold1.pkl ...
        v2/        ...
        deep/      (named by the variant's `tag` when one is given)

Identity is the *recipe*: the normalized set of settings that determine the
fitted model. It is compared against the recipe.json files already on disk, so
re-running an unchanged config reuses its folder instead of creating a duplicate.
Anything that only affects reporting (thresholds used when scoring, which test
files are evaluated, plotting) is deliberately left out of the recipe so those
can be refreshed in place.

Comparison fails toward "different": a recipe file that is missing, unreadable
or not an exact match produces a NEW variant folder. An existing model is never
overwritten unless the caller passes force=True.
"""

import json
import os
import re

import yaml


RECIPE_FILENAME = "recipe.json"
CONFIG_FILENAME = "config.yaml"

# Keys that may appear beside `params` in a variant entry. Everything under
# `params` goes to the model constructor untouched, so metadata must never
# live there -- scikit-learn raises TypeError on an unexpected keyword.
VARIANT_META_KEYS = ("tag", "params", "train_neg_ratio")

# Sentinel for "no downsampling": keep every negative.
RATIO_FULL = None


def resolve_neg_ratios(config):
    """The negative-downsampling ratios to train, as a list.

        train_neg_ratio: [none, 1, 2]   -> [None, 1.0, 2.0]   (three variants)
        train_neg_ratio: 5              -> [5.0]
        (absent)                        -> falls back to the legacy
                                           cluster_fold_train_neg_ratio, else [None]

    None means "keep every negative". A ratio of n keeps all positives and n
    negatives per positive in each fold's TRAINING half; the held-out half is
    never touched, which is what makes the ratios comparable to each other.
    """
    if 'train_neg_ratio' in config:
        raw = config['train_neg_ratio']
    else:
        # Legacy name; it only ever applied to CV folds, never to the final fit.
        raw = config.get('cluster_fold_train_neg_ratio', None)

    values = raw if isinstance(raw, (list, tuple)) else [raw]
    ratios = []
    for value in values:
        ratios.append(_normalize_ratio(value))

    # Preserve order, drop duplicates (ratio is part of a variant's identity).
    seen, unique = set(), []
    for ratio in ratios:
        if ratio not in seen:
            seen.add(ratio)
            unique.append(ratio)
    return unique or [RATIO_FULL]


def _normalize_ratio(value):
    if value is None:
        return RATIO_FULL
    if isinstance(value, str):
        if value.strip().lower() in ('none', 'full', 'all', ''):
            return RATIO_FULL
        try:
            value = float(value)
        except ValueError as exc:
            raise ValueError(
                f"train_neg_ratio must be a number or 'none', got {value!r}"
            ) from exc
    value = float(value)
    if value <= 0:
        raise ValueError(f"train_neg_ratio must be > 0 or 'none', got {value}")
    return value


def ratio_label(ratio):
    """Readable name for a ratio, used when auto-tagging variants."""
    if ratio is None:
        return "negfull"
    if float(ratio).is_integer():
        return f"neg{int(ratio)}"
    return f"neg{ratio}".replace('.', 'p')


def expand_model_variants(config, model_name):
    """Return the list of variants requested for `model_name`.

    config['hyperparameters'][model_name] accepts either form:

        rf: {n_estimators: 500}                       # one untagged variant
        rf:
          - {tag: shallow, params: {n_estimators: 500}}
          - {tag: deep,    params: {n_estimators: 2000}}

    The flat dict is the historical form and still means exactly what it used
    to. A variant may also carry its own train_neg_ratio; otherwise the
    config-level train_neg_ratio list applies and CROSSES with the parameter
    variants (two parameter sets x three ratios = six variants).

    Returns a list of {'tag': str|None, 'params': dict, 'train_neg_ratio': ...}.
    """
    hyperparameters = config.get('hyperparameters') or {}
    entry = hyperparameters.get(model_name, {})

    if entry is None:
        base = [{'tag': None, 'params': {}, 'train_neg_ratio': 'inherit'}]
    elif isinstance(entry, dict):
        # Flat dict of scikit-learn parameters, or a single {tag, params} entry.
        if any(k in entry for k in VARIANT_META_KEYS):
            base = [_normalize_variant_entry(entry, model_name)]
        else:
            base = [{'tag': None, 'params': dict(entry),
                     'train_neg_ratio': 'inherit'}]
    elif isinstance(entry, list):
        if not entry:
            base = [{'tag': None, 'params': {}, 'train_neg_ratio': 'inherit'}]
        else:
            base = [_normalize_variant_entry(item, model_name) for item in entry]
            tags = [v['tag'] for v in base if v['tag']]
            if len(tags) != len(set(tags)):
                raise ValueError(
                    f"hyperparameters['{model_name}'] has duplicate tags: {tags}"
                )
    else:
        raise ValueError(
            f"hyperparameters['{model_name}'] must be a dict or a list of dicts, "
            f"got {type(entry).__name__}"
        )

    return _cross_with_ratios(base, resolve_neg_ratios(config))


def _cross_with_ratios(base_variants, config_ratios):
    """Expand variants that did not set their own ratio across the config list."""
    expanded = []
    for variant in base_variants:
        own = variant.get('train_neg_ratio', 'inherit')
        if own != 'inherit':
            expanded.append({**variant, 'train_neg_ratio': own})
            continue

        for ratio in config_ratios:
            tag = variant['tag']
            # Only decorate the name when the ratio actually distinguishes
            # variants, so a single-ratio config keeps the names you chose.
            if len(config_ratios) > 1:
                suffix = ratio_label(ratio)
                tag = f"{tag}_{suffix}" if tag else suffix
            expanded.append({**variant, 'tag': tag, 'train_neg_ratio': ratio})
    return expanded


def _normalize_variant_entry(item, model_name):
    if not isinstance(item, dict):
        raise ValueError(
            f"Each variant of hyperparameters['{model_name}'] must be a dict, "
            f"got {type(item).__name__}"
        )
    ratio = (_normalize_ratio(item['train_neg_ratio'])
             if 'train_neg_ratio' in item else 'inherit')

    if 'params' in item:
        params = item.get('params') or {}
        if not isinstance(params, dict):
            raise ValueError(
                f"hyperparameters['{model_name}'] -> params must be a dict, "
                f"got {type(params).__name__}"
            )
        unknown = [k for k in item if k not in VARIANT_META_KEYS]
        if unknown:
            raise ValueError(
                f"hyperparameters['{model_name}'] variant has unexpected key(s) "
                f"{unknown}. Put model parameters under 'params' so they are not "
                f"passed to the model constructor as metadata."
            )
        tag = item.get('tag')
    else:
        # {tag: x, n_estimators: 500} -- tolerated, metadata stripped from params.
        tag = item.get('tag')
        params = {k: v for k, v in item.items() if k not in VARIANT_META_KEYS}

    if tag is not None:
        tag = str(tag)
        if not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
            raise ValueError(
                f"variant tag {tag!r} may only contain letters, digits, dot, "
                f"underscore and hyphen (it becomes a folder name)."
            )
    return {'tag': tag, 'params': dict(params), 'train_neg_ratio': ratio}


def build_recipe(config, model_name, variant_params, train_neg_ratio=RATIO_FULL):
    """Normalized identity of one variant: what determines the fitted model.

    Deliberately excluded: binary_threshold / regression_threshold (scoring
    only), test_data, plotting and screening settings, parallelism. Those can
    change without invalidating a trained model.
    """
    hpo_mode = str(config.get('hyperparameters_tuning', 'N')).lower()
    if hpo_mode in ('y', 'bayesian'):
        hpo_mode = 'bayesian'
    elif hpo_mode == 'optuna':
        hpo_mode = 'optuna'
    else:
        hpo_mode = 'none'

    recipe = {
        'model': model_name,
        'hpo_mode': hpo_mode,
    }

    if hpo_mode == 'none':
        # The explicit parameters ARE the identity.
        recipe['params'] = _canonical(variant_params)
    elif hpo_mode == 'optuna':
        # The search definition is the identity; the parameters it lands on are
        # an outcome, recorded in the results table rather than in the name.
        recipe['optuna'] = {
            'n_trials': int(config.get('optuna_n_trials', 30)),
            'metric': str(config.get('optuna_metric', 'area_hits_at_k')),
            'K': int(config.get('optuna_K', 100)),
        }
        # A tagged variant under HPO still deserves its own study/folder.
        if variant_params:
            recipe['params'] = _canonical(variant_params)

    # Part of the identity: two ratios are two models, never one folder.
    recipe['train_neg_ratio'] = train_neg_ratio

    regressor_models = config.get('regressor_models', []) or []
    if model_name in regressor_models:
        recipe['regression_column_train'] = list(
            config.get('regression_column_train', []) or []
        )

    return recipe


def _canonical(value):
    """Make a value stable for comparison: sorted dict keys, lists as lists."""
    if isinstance(value, dict):
        return {k: _canonical(value[k]) for k in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


def recipe_fingerprint(recipe):
    """Canonical JSON text of a recipe; equality of this string is identity."""
    return json.dumps(_canonical(recipe), sort_keys=True, separators=(',', ':'))


def combo_name(train_filename, model_name, column_name):
    return f"{train_filename}_{model_name}_{column_name}"


def models_root(run_folder):
    return os.path.join(run_folder, "Models")


def find_variant(run_folder, train_filename, model_name, column_name, recipe):
    """Variant id already holding this exact recipe, or None. Creates nothing.

    Lets the train step decide whether there is any work to do for a column
    before paying to load its fingerprint matrix.
    """
    combo_dir = os.path.join(
        models_root(run_folder), combo_name(train_filename, model_name, column_name)
    )
    fingerprint = recipe_fingerprint(recipe)
    for variant_id, existing_fp in _read_existing_variants(combo_dir).items():
        if existing_fp is not None and existing_fp == fingerprint:
            return variant_id
    return None


def resolve_variant_dir(run_folder, train_filename, model_name, column_name,
                        recipe, tag=None, config=None, force=False):
    """Find or create the folder for this recipe.

    Returns (variant_dir, variant_id, status) where status is:
      'existing'  -- an identical recipe is already trained here
      'new'       -- a fresh folder was created for this recipe
      'retrain'   -- identical recipe, but force=True so it will be redone

    Writes recipe.json and (when `config` is given) config.yaml into a new
    folder, so every variant carries the config that produced it.
    """
    combo = combo_name(train_filename, model_name, column_name)
    combo_dir = os.path.join(models_root(run_folder), combo)
    os.makedirs(combo_dir, exist_ok=True)

    fingerprint = recipe_fingerprint(recipe)
    existing = _read_existing_variants(combo_dir)

    for variant_id, existing_fp in existing.items():
        if existing_fp is not None and existing_fp == fingerprint:
            variant_dir = os.path.join(combo_dir, variant_id)
            if force:
                _write_variant_metadata(variant_dir, recipe, config)
                return variant_dir, variant_id, 'retrain'
            return variant_dir, variant_id, 'existing'

    # No match -> new variant. A tag must not already be taken by a different
    # recipe, otherwise one config would silently land on another's model.
    if tag:
        if tag in existing:
            raise ValueError(
                f"variant tag '{tag}' already exists under {combo_dir} with a "
                f"different recipe. Rename the tag, or pass force to retrain it."
            )
        variant_id = tag
    else:
        variant_id = _next_version_id(existing)

    variant_dir = os.path.join(combo_dir, variant_id)
    os.makedirs(variant_dir, exist_ok=True)
    _write_variant_metadata(variant_dir, recipe, config)
    return variant_dir, variant_id, 'new'


def _read_existing_variants(combo_dir):
    """{variant_id: fingerprint or None} for every subfolder already present."""
    found = {}
    if not os.path.isdir(combo_dir):
        return found
    for name in sorted(os.listdir(combo_dir)):
        path = os.path.join(combo_dir, name)
        if not os.path.isdir(path):
            continue
        recipe_path = os.path.join(path, RECIPE_FILENAME)
        fingerprint = None
        if os.path.exists(recipe_path):
            try:
                with open(recipe_path, 'r') as f:
                    fingerprint = recipe_fingerprint(json.load(f))
            except (OSError, ValueError):
                # Unreadable recipe counts as "different" -- never match on it.
                fingerprint = None
        found[name] = fingerprint
    return found


def _next_version_id(existing):
    numbers = [
        int(m.group(1))
        for name in existing
        for m in [re.fullmatch(r"v(\d+)", name)]
        if m
    ]
    return f"v{max(numbers) + 1 if numbers else 1}"


def _write_variant_metadata(variant_dir, recipe, config):
    os.makedirs(variant_dir, exist_ok=True)
    with open(os.path.join(variant_dir, RECIPE_FILENAME), 'w') as f:
        json.dump(_canonical(recipe), f, indent=2, sort_keys=True)
    if config is not None:
        with open(os.path.join(variant_dir, CONFIG_FILENAME), 'w') as f:
            yaml.safe_dump(config, f, default_flow_style=False, sort_keys=True)


def artifact_prefix(train_filename, model_name, column_name, variant_id):
    """Filename stem for this variant's prediction parquets and plots.

    The variant id is part of the name so two variants of one combo cannot
    overwrite each other's predictions in the shared CVResults/Predictions
    folders.
    """
    return f"{combo_name(train_filename, model_name, column_name)}_{variant_id}"
