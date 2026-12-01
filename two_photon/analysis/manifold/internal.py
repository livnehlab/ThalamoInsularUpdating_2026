"""Manifold pipeline: store a dataset, process it step by step, and cluster it.

Used by the manifold creation scripts of water_food and opto_thalamus. A dataset
is a folder, named after it, inside the base directory set with
_set_base_directory. It holds the cells x time points matrix (base_mat.npy) and
the result of every processing step: binning (BIN), scaling (SCALE) and
dimensionality reduction (REDUCE, run by reduce_internal). Each result is named
after the steps and parameters that produced it, so a step already done is
loaded rather than computed again. process_cluster_map then clusters the
reduced data with k-means: it picks the number of clusters and of time points
to use from an elbow over many k-means runs, and assigns the final labels by
consensus over repeated k-means runs. Time points left out get the label -1.
"""
import os
import pickle
import numpy as np
from os.path import join
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform

from analysis.manifold import reduce_internal

# Threads used by k-means
os.environ['OMP_NUM_THREADS'] = '4'

BASE_DATASET = 'base_mat'
BASE_DATASET_NAME = f'{BASE_DATASET}.npy'
CLUSTER_MAP_BASE_DIRECTORY = 'cluster_map'
STOCHASTIC_CLUSTERING_LABELS_DIRECTORY = 'stochastic_clustering'

BIN = 0
SCALE = 1
REDUCE = 3

REQUIRED_OPERATION_PARAMETERS = ['opcode', 'params']

INTERNAL_VALIDATION = {BIN: {'expected_params': ['bin_size'], 'operation': 'binning matrix'},
                       SCALE: {'expected_params': ['scale'], 'operation': 'scaling matrix'}}

SCALING_METHODS = {'zscore': lambda vec: (vec - np.mean(vec)) / (np.std(vec))}

_base_directory = None


def _euc_distance(centroid, tp):
    """Euclidean distance between two points."""
    return np.linalg.norm(np.array(tp) - np.array(centroid))


def _raise_error(string_error, raise_exception=True):
    """Raise a ValueError with string_error, unless raise_exception is False."""
    if raise_exception:
        raise ValueError(string_error)


def _set_base_directory(base_directory):
    """Set the folder the datasets are read from and written to."""
    global _base_directory
    _base_directory = base_directory


def _get_base_directory():
    """Folder the datasets are read from and written to."""
    return _base_directory


def create_dataset(matrix, dataset_name):
    """Create the folder of a new dataset and save matrix in it as cells x time points."""
    dataset_directory = join(_get_base_directory(), dataset_name)
    os.makedirs(dataset_directory)

    if matrix.shape[0] > matrix.shape[1]:
        matrix = np.transpose(matrix)

    np.save(join(dataset_directory, BASE_DATASET_NAME), matrix)
    return matrix


def _save_intermediate_dataset(matrix, dataset_name, base=None, prefix=None, alias=None):
    """Save the result of a processing step, under its prefix and, if given, its alias."""
    dataset_directory = join(_get_base_directory(), dataset_name)

    if base is None:
        base = BASE_DATASET
    if prefix is None:
        prefix = ''

    if dataset_name not in os.listdir(_get_base_directory()):
        _raise_error(f'Dataset {dataset_name} does not exist')

    # Features over time points
    if matrix.shape[0] > matrix.shape[1]:
        matrix = np.transpose(matrix)

    np.save(join(dataset_directory, f'{base}{prefix}.npy'), matrix)

    if alias is not None:
        np.save(join(dataset_directory, f'{alias}.npy'), matrix)

    return matrix


def get_dataset(dataset_name, alias=None, prefix=None, raise_exception=True):
    """Load a matrix of a dataset: the base matrix, or the one saved under alias and prefix.

    Returns None if it does not exist and raise_exception is False.
    """
    dataset_directory = join(_get_base_directory(), dataset_name)

    matrix_name = BASE_DATASET
    if alias is not None:
        matrix_name = alias
    if prefix is not None:
        matrix_name = f'{matrix_name}{prefix}'

    matrix_file_name_to_load = f'{matrix_name}.npy'

    if matrix_file_name_to_load not in os.listdir(dataset_directory):
        _raise_error(f'Processed dataset alias {matrix_name} does not exist for {dataset_name}',
                     raise_exception=raise_exception)
        return None

    return np.load(join(dataset_directory, matrix_file_name_to_load))


def process_dataset(dataset_name, op_list, alias=None, prefix=None):
    """Run the processing steps of op_list on a dataset, one after the other.

    Each step is a dict with 'opcode' (BIN, SCALE or REDUCE), 'params' and
    optionally 'alias'. A step already saved is loaded instead of computed.
    Returns the result of the last step.
    """
    mat = get_dataset(dataset_name, alias=alias, prefix=prefix)
    base_intermediate_prefix = ''

    if type(op_list) is not list:
        _raise_error('Invalid `op_list` provided, must be a list')

    for op in op_list:
        if type(op) is not dict:
            _raise_error('Invalid operation format inserted operation must be a dictionary')

        if sum([key in op.keys() for key in REQUIRED_OPERATION_PARAMETERS]) != len(REQUIRED_OPERATION_PARAMETERS):
            _raise_error(f'Invalid operation format ({op}) inserted. '
                         f'Make sure operation contains ({", ".join(REQUIRED_OPERATION_PARAMETERS)})')

        _validate_opcode(mat, op['opcode'], op['params'])

        intermediate_prefix = _get_intermediate_prefix_name(op['opcode'], op['params'], base_intermediate_prefix)
        intermediate_dataset = get_dataset(dataset_name, alias=alias, prefix=intermediate_prefix, raise_exception=False)

        if intermediate_dataset is None:
            intermediate_dataset = _execute_opcode(mat, op['opcode'], op['params'])
            intermediate_alias = op['alias'] if 'alias' in op.keys() else None
            _save_intermediate_dataset(intermediate_dataset, dataset_name, alias, intermediate_prefix, intermediate_alias)

        base_intermediate_prefix = intermediate_prefix
        mat = intermediate_dataset

    if intermediate_dataset.shape[0] > intermediate_dataset.shape[1]:
        intermediate_dataset = np.transpose(intermediate_dataset)

    return intermediate_dataset


def _validate_opcode(matrix, opcode, params):
    """Raise an error if the parameters of a processing step are missing or invalid."""
    if opcode in INTERNAL_VALIDATION.keys():
        expected_params = INTERNAL_VALIDATION[opcode]['expected_params']
        operation = INTERNAL_VALIDATION[opcode]['operation']

        for expected in expected_params:
            if expected not in params.keys():
                _raise_error(f'Parameter `{expected}` must be defined when {operation}')

    elif opcode == REDUCE:
        reduce_internal._reduce_internal_validate_args(matrix, **params)
    else:
        _raise_error(f'Invalid opcode used {opcode}')

    if opcode == BIN:
        bin_size = params['bin_size']
        if bin_size <= 0:
            _raise_error(f'Invalid bin size {bin_size}')

    elif opcode == SCALE:
        scaling_method = params['scale'].lower()
        if scaling_method not in SCALING_METHODS.keys():
            _raise_error(f'Scaling method {scaling_method} unknown, '
                         f'use defined scaling methods ({", ".join(SCALING_METHODS.keys())})')


def _get_intermediate_prefix_name(opcode, params, base_prefix=''):
    """File name suffix of a processing step: the previous steps' suffix, then this step and its parameters."""
    if opcode not in INTERNAL_VALIDATION.keys() and opcode != REDUCE:
        _raise_error(f'Invalid opcode used {opcode}')

    if opcode == REDUCE:
        prefix = reduce_internal._reduce_internal_get_prefix(**params)
    else:
        prefix = '_'.join([f'{kw}{params[kw]}' for kw in INTERNAL_VALIDATION[opcode]['expected_params']])

    return f'{base_prefix}_{prefix}'


def _execute_opcode(matrix, opcode, params):
    """Run one processing step on matrix."""
    operation_functions = {BIN: _bin_matrix,
                           SCALE: _scale_matrix,
                           REDUCE: _reduce_matrix}

    if opcode not in operation_functions.keys():
        _raise_error(f'Invalid opcode used {opcode}')

    return operation_functions[opcode](matrix, **params)


def _bin_matrix(matrix, bin_size):
    """Average time points into bins of bin_size, dropping the remainder."""
    bin_size = int(bin_size)
    chunks = np.arange(0, ((matrix.shape[1] - matrix.shape[1] % bin_size) / bin_size))
    list_of_indices_to_bin = [np.arange((int(chunk_idx) * bin_size), ((int(chunk_idx) + 1) * bin_size))
                              for chunk_idx in chunks]
    binned_matrix = np.transpose(
        np.vstack([np.mean(matrix[:, indices_to_bin], axis=1) for indices_to_bin in list_of_indices_to_bin]))
    return binned_matrix


def _scale_matrix(matrix, scale):
    """Scale every feature with the scaling method named scale."""
    scale_func = SCALING_METHODS[scale.lower()]
    return np.apply_along_axis(scale_func, axis=1, arr=matrix)


def _reduce_matrix(matrix, **kwargs):
    """Reduce the dimensionality of matrix, see reduce_internal."""
    return reduce_internal._reduce_internal_main(matrix, **kwargs)


def _matrix_name(alias=None, prefix=None):
    """Name of a dataset matrix from its alias and prefix."""
    matrix_name = BASE_DATASET
    if alias is not None:
        matrix_name = alias
    if prefix is not None:
        matrix_name = f'{matrix_name}{prefix}'
    return matrix_name


def _load_or_prepare(dataset_name, directory_name, file_name):
    """Load a pickled result of a dataset, or return None, creating its folder if needed."""
    dataset_directory = join(_get_base_directory(), dataset_name)
    directory = join(dataset_directory, directory_name)

    if directory_name not in os.listdir(dataset_directory):
        os.makedirs(directory)

    if f'{file_name}.pkl' not in os.listdir(directory):
        return None

    with open(join(directory, f'{file_name}.pkl'), 'rb') as f:
        return pickle.load(f)


def _save_result(dataset_name, directory_name, file_name, result):
    """Pickle a result of a dataset into its folder."""
    with open(join(_get_base_directory(), dataset_name, directory_name, f'{file_name}.pkl'), 'wb') as f:
        pickle.dump(result, f)


def _stochastic_kmeans_clustering(dataset_name, alias, prefix, number_of_clusters, timepoints_to_include,
                                  stochastic_kmeans_reps=500):
    """Consensus cluster labels over repeated k-means runs.

    Only the timepoints_to_include time points farthest from the centroid are
    clustered, the others get the label -1. k-means runs stochastic_kmeans_reps
    times, and the final labels come from a hierarchical (Ward) clustering of
    the time points, each described by its squared distances to all the others
    in how they were labelled across the runs.
    """
    mat = get_dataset(dataset_name, alias=alias, prefix=prefix)

    cluster_labels_name = (f'tp{timepoints_to_include}_nc{number_of_clusters}_skr{stochastic_kmeans_reps}_'
                           f'{_matrix_name(alias, prefix)}')
    cluster_labels = _load_or_prepare(dataset_name, STOCHASTIC_CLUSTERING_LABELS_DIRECTORY, cluster_labels_name)

    if cluster_labels is not None:
        print(f'Cluster map {cluster_labels_name} already exists')
        return cluster_labels

    print(f'Cluster map {cluster_labels_name} does not exist creating')

    centroid = np.mean(mat, axis=1)
    distance_from_centroid = np.apply_along_axis(lambda tp: _euc_distance(centroid, tp), 0, mat)
    sorted_timepoints_indices_by_distance = np.argsort(-distance_from_centroid)

    included_pointcloud_mat = mat[:, sorted_timepoints_indices_by_distance[0:timepoints_to_include]]

    labels_matrix = np.array([
        KMeans(n_clusters=number_of_clusters, n_init='auto').fit(np.transpose(included_pointcloud_mat)).labels_
        for _ in range(stochastic_kmeans_reps)])

    distances = pdist(np.transpose(labels_matrix), metric='euclidean')
    distance_matrix = squareform(distances ** 2)

    # Ward linkage on the rows of the square distance matrix: each time point is
    # described by its squared distances to all the others
    hierarchical_tree = linkage(distance_matrix, method='ward')

    cluster_final_labels = fcluster(hierarchical_tree, number_of_clusters, criterion='maxclust')
    final_labels = np.repeat(-1, mat.shape[1])
    final_labels[sorted_timepoints_indices_by_distance[0:timepoints_to_include]] = cluster_final_labels

    print(f'\tStochastic k-means clustering {cluster_labels_name} of {dataset_name} is done')

    _save_result(dataset_name, STOCHASTIC_CLUSTERING_LABELS_DIRECTORY, cluster_labels_name, final_labels)
    return final_labels


def process_cluster_map(dataset_name, alias=None, prefix=None, max_cluster_number=20, min_num_of_frames=500,
                        timepoint_bins=40, nreps=20, stochastic_kmeans_reps=500):
    """Cluster a dataset and save the cluster map, or load it if it already exists.

    Runs k-means with 2 to max_cluster_number clusters, nreps times each, on
    timepoint_bins subsets of the time points farthest from the centroid, from
    min_num_of_frames to all of them. The elbow of the mean inertia gives the
    number of clusters and the number of time points. The labels then come from
    _stochastic_kmeans_clustering. The cluster map holds both numbers, the
    inertia matrix and the labels.
    """
    mat = get_dataset(dataset_name, alias=alias, prefix=prefix)

    cluster_map_name = (f'nreps{nreps}_tp{timepoint_bins}_mf{min_num_of_frames}_mc{max_cluster_number}_'
                        f'{_matrix_name(alias, prefix)}')
    cluster_map = _load_or_prepare(dataset_name, CLUSTER_MAP_BASE_DIRECTORY, cluster_map_name)

    if cluster_map is not None:
        print(f'Cluster map {cluster_map_name} already exists')
        return cluster_map

    print(f'Cluster map {cluster_map_name} does not exist creating')

    time_points_range = np.linspace(min_num_of_frames, mat.shape[1], timepoint_bins)
    number_of_time_points_to_include = [int(tp) for tp in np.round(time_points_range)]
    centroid = np.mean(mat, axis=1)
    distance_from_centroid = np.apply_along_axis(lambda tp: _euc_distance(centroid, tp), 0, mat)
    sorted_timepoints_indices_by_distance = np.argsort(-distance_from_centroid)

    mse_matrix = []
    for included in number_of_time_points_to_include:
        # Only the included time points farthest from the centroid
        included_pointcloud_mat = mat[:, sorted_timepoints_indices_by_distance[0:included]]

        included_pointcloud_mse = np.array([
            [KMeans(n_clusters=num_of_clusters, n_init='auto').fit(np.transpose(included_pointcloud_mat)).inertia_
             for _ in range(nreps)]
            for num_of_clusters in range(2, max_cluster_number + 1)])
        mse_matrix.append(np.mean(included_pointcloud_mse, axis=1))
    mse_matrix = np.array(mse_matrix)

    clust_mean = np.mean(mse_matrix, 0)
    clust_mean = (clust_mean - min(clust_mean)) / (max(clust_mean) - min(clust_mean))
    clust_mean = clust_mean * len(clust_mean)
    cluster_distances = [_euc_distance(np.array([0, 0]), np.array([idx + 1, clust_mean[idx]]))
                         for idx in range(0, len(clust_mean))]

    optimal_number_of_clusters = range(2, max_cluster_number + 1)[np.argmin(cluster_distances)]

    inclusion_mean = np.mean(mse_matrix, 1)
    inclusion_mean = (inclusion_mean - min(inclusion_mean)) / (max(inclusion_mean) - min(inclusion_mean))
    inclusion_mean = inclusion_mean * -1 + 1
    inclusion_mean = inclusion_mean * len(inclusion_mean)
    inclusion_distances = [_euc_distance(np.array([0, 0]), np.array([idx + 1, inclusion_mean[idx]]))
                           for idx in range(0, len(inclusion_mean))]

    optimal_number_of_timepoints_to_include = number_of_time_points_to_include[np.argmin(inclusion_distances)]

    cluster_labels = _stochastic_kmeans_clustering(dataset_name=dataset_name,
                                                   alias=alias,
                                                   prefix=prefix,
                                                   number_of_clusters=optimal_number_of_clusters,
                                                   timepoints_to_include=optimal_number_of_timepoints_to_include,
                                                   stochastic_kmeans_reps=stochastic_kmeans_reps)

    cluster_map = {'number_of_clusters': optimal_number_of_clusters,
                   'number_of_timepoints': optimal_number_of_timepoints_to_include,
                   'mse_matrix': mse_matrix,
                   'cluster_labels': cluster_labels}

    print(f'\tCreation of cluster map {cluster_map_name} for dataset {dataset_name} is done')

    _save_result(dataset_name, CLUSTER_MAP_BASE_DIRECTORY, cluster_map_name, cluster_map)
    return cluster_map
