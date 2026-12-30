#!/usr/bin/env python
"""Group compounds into series/clusters and write the labels to JSON.

Two modes, selected with --mode:
  seriesfinder  MCS-based series search (src.seriesfinder)
  cluster       Agglomerative clustering on fingerprints (Jaccard distance)

Examples:
  python clustering.py --mode cluster --input hits.csv --distance-threshold 0.6
  python clustering.py --mode seriesfinder --input hits.csv \
      --reference-library ref.smi --library-file library.pkl
"""
import argparse
import json
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
def load_dataframe(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.parquet':
        return pd.read_parquet(path)
    if ext in ('.tsv'):
        return pd.read_csv(path, sep='\t')
    if ext in ('.csv'):
        return pd.read_csv(path)
    raise ValueError(f"{path} exension {ext} not recognized. The script supports parquet, tsv, and csv files.")


def compute_fingerprints(df, smiles_col, fingerprint):
    from rdkit import Chem
    from rdkit.Chem.rdFingerprintGenerator import (GetMorganGenerator,
                                                GetRDKitFPGenerator,
                                                GetAtomPairGenerator,
                                                GetTopologicalTorsionGenerator)

    FP_GENERATOR = {'ECFP4': GetMorganGenerator(radius=2,fpSize=2048),
                        'ECFP6': GetMorganGenerator(radius=3,fpSize=2048),
                        'rdkit': GetRDKitFPGenerator(fpSize=2048),
                        'ATOMPAIR': GetAtomPairGenerator(fpSize=2048),
                        'TOPTOR': GetTopologicalTorsionGenerator(fpSize=2048)}

    if args.fingerprint not in FP_GENERATOR:
            raise ValueError(f"The fingeprint {fingeprint} is not availalbe, available fingerprints: {','.join(FP_GENERATOR.keys())}")
        fpgen = FP_GENERATOR.get(fingerprint)()
                        
    for smi in df[smiles_col]:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            fps.append(np.zeros(n_bits, dtype=bool))
        else:
            fps.append(fpgen.GetFingerprintAsNumPy(m).astype(bool))
    return fps


# --------------------------------------------------------------------------- #
# Series finder
# --------------------------------------------------------------------------- #
def run_seriesfinder(args):
    from seriesfinder.find_series import FindSeries
    from seriesfinder.utils import prepare_library

    if args.library_file and os.path.isfile(args.library_file):
        with open(args.library_file, 'rb') as rb:
            library = pickle.load(rb)
    else:
        if args.reference_library is None:
            raise ValueError('--reference-library is required when --library-file '
                             'does not exist')
        library = prepare_library(args.reference_library, args.library_file)

    series_finder = FindSeries(args.input, fp_types=args.fingerprints)
    for fp in args.fingerprints:
        series_finder.search_mcs(library,
                                 min_size=args.min_series_size,
                                 score_th=args.maximum_hits,
                                 fp_type=fp)
    series, idxs = series_finder.extract_series(remove_subseries=True,
                                                score_th=args.maximum_hits,
                                                remove_duplicates=True)
    if args.series_file:
        series_finder.save_results(args.series_file)

    mol_clusters = defaultdict(list)
    for k, v in series.items():
        if k == 'Unique':
            for i, m in enumerate(v):
                mol_clusters[m.GetProp('_Name')].append((0, 'Unique', i))
        else:
            for m in v:
                mol_clusters[m.GetProp('_Name')].append(k)
    return dict(mol_clusters)


# --------------------------------------------------------------------------- #
# Agglomerative clustering
# --------------------------------------------------------------------------- #
def run_cluster(args):
    from sklearn.cluster import AgglomerativeClustering
    

    df = load_dataframe(args.input)

    if args.fingerprint not in df.columns:
        df[args.fingeprint] = compute_fingerprints(df, args.smiles_col, fingerprint)

    clustering = AgglomerativeClustering(n_clusters=None,
                                         metric='jaccard',
                                         linkage=args.linkage,
                                         distance_threshold=args.distance_threshold)
    X = np.stack(df[args.fingerprint].values).astype(bool)
    df['Cluster'] = clustering.fit_predict(X)
    return {str(k): int(v) for k, v in zip(df[args.mol_id], df['Cluster'])}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(args):
    args = parse_args()
    df = load_dataframe(args.input)

    if args.mode == 'seriesfinder':
        mol_cluster = run_seriesfinder(args)
    else:
        mol_cluster = run_cluster(args)

    with open(args.output, 'w') as out:
        json.dump(mol_cluster, out)
    print(f'Wrote {len(mol_cluster)} labels to {args.output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', required=True, choices=['seriesfinder', 'cluster'],
                   help='Grouping method to use')

    shared = p.add_argument_group('shared options')
    shared.add_argument('--input', required=True,
                        help='Input compounds table (.csv, .tsv, .pkl, .parquet)')
    shared.add_argument('--mol-id', default='ID',
                        help='Column with the molecule identifier (default: ID)')
    shared.add_argument('--smiles-col', default='SMILES',
                        help='Column with SMILES (default: SMILES)')
    shared.add_argument('--output', default='cluster_labels.json',
                        help='Output JSON file (default: cluster_labels.json)')

    sf = p.add_argument_group('seriesfinder options')
    sf.add_argument('--reference-library', default=None,
                    help='Reference library used to build the search library')
    sf.add_argument('--library-file', default='library.pkl',
                    help='Cached prepared library (loaded if exists, else created)')
    sf.add_argument('--fingerprints', nargs='+', default=['ECFP4'],
                    help='Fingerprint types used for the MCS search')
    sf.add_argument('--min-series-size', type=int, default=3,
                    help='Minimum number of compounds in a series')
    sf.add_argument('--maximum-hits', type=float, default=None,
                    help='Score threshold passed as score_th')
    sf.add_argument('--series-file', default=None,
                    help='Where to save the raw seriesfinder results')

    cl = p.add_argument_group('cluster options')
    cl.add_argument('--fingerprint', default='fingerprint',
                    help='Column holding fingerprint bit vectors; computed from '
                         'SMILES if missing (default: fingerprint)')
    cl.add_argument('--linkage', default='average',
                    choices=['complete', 'average', 'single'],
                    help='Linkage criterion (ward is not valid with jaccard)')
    cl.add_argument('--distance-threshold', type=float, default=0.68,
                    help='Jaccard distance threshold for merging clusters')
    args = p.parse_args()
    main(args)
