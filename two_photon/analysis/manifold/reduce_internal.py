"""Dimensionality reduction steps of the manifold pipeline in internal.

Validates the parameters of a REDUCE step, names its result, and runs it:
Laplacian eigenmaps ('lem'), PCA ('pca') or Isomap ('isomap'). Each method has
parameters it needs, with a default used for the file name of its result, and
parameters it accepts, with the value used when they are not given.
"""
import numpy as np
from sklearn.manifold import SpectralEmbedding, Isomap
from sklearn.decomposition import PCA

from analysis.manifold import internal

_INTERNAL_VALIDATION = {'general': {'expected_params': ['method', 'ndim']},
                        'lem': {'expected_params': {'knn': 0.025},
                                'accepted_params': {'gamma': (1 / np.inf)}},
                        'pca': {'expected_params': {},
                                'accepted_params': {'whiten': False}},
                        'isomap': {'expected_params': {'n_neighbors': 100},
                                   'accepted_params': {'n_iter': None}}}


def _reduce_internal_main(matrix=None, verbose=True, **kwargs):
    """Reduce matrix (features x time points) with the method and parameters in kwargs."""
    method_specific_reduction = {'lem': _reduce_internal_lem,
                                 'pca': _reduce_internal_pca,
                                 'isomap': _reduce_internal_isomap}

    method = kwargs.pop('method')
    ndim = kwargs.pop('ndim')

    default_params = _INTERNAL_VALIDATION[method]['expected_params']
    reduction_params = default_params.copy()
    reduction_params.update(_INTERNAL_VALIDATION[method]['accepted_params'])

    altered_params = []
    for arg in kwargs.keys():
        altered_params.insert(0, f'{arg}={kwargs[arg]}')
        reduction_params[arg] = kwargs[arg]

    if verbose:
        print(f'Reducing matrix ({matrix.shape[0]}X{matrix.shape[1]}) using {method} '
              f'to target dimensionality {ndim}')
        if len(altered_params) > 0:
            print(f'\tAdjusted parameters: {", ".join(altered_params)}')

    reduced_matrix = method_specific_reduction[method](matrix, ndim, **reduction_params)

    if verbose:
        print('\tReduction done!')

    # Features over time points
    if reduced_matrix.shape[0] > reduced_matrix.shape[1]:
        reduced_matrix = np.transpose(reduced_matrix)

    return reduced_matrix


def _reduce_internal_validate_args(matrix, **kwargs):
    """Raise an error if the parameters of a REDUCE step are missing or invalid."""
    for expected in _INTERNAL_VALIDATION['general']['expected_params']:
        if expected not in kwargs.keys():
            internal._raise_error(f'Parameter `{expected}` must be defined when reducing dimensionality')

    method = kwargs.pop('method')
    ndim = kwargs.pop('ndim')

    if method not in _INTERNAL_VALIDATION.keys():
        methods = ', '.join([x for x in _INTERNAL_VALIDATION.keys()][1:])
        internal._raise_error(f'Invalid dimensionality reduction method {method}, please use either ({methods})')

    if ndim <= 1 or ndim >= matrix.shape[0]:
        internal._raise_error('Invalid target dimensionality, ndim must be > 1 and < number of neurons')

    expected_params = _INTERNAL_VALIDATION[method]['expected_params'].keys()
    accepted_params = _INTERNAL_VALIDATION[method]['accepted_params'].keys()

    for method_expected in expected_params:
        if method_expected not in kwargs.keys():
            internal._raise_error(f'Missing parameters when using `{method}`, '
                                  f'please enter all necessary parameters ({", ".join(expected_params)})')

    for arg in kwargs.keys():
        if arg not in accepted_params and arg not in expected_params:
            internal._raise_error(f'Parameter `{arg}` is not an accepted parameter for method `{method}`, '
                                  f'please use ({", ".join(accepted_params)})')

    method_specific_validation = {'lem': _reduce_internal_lem_validate_args,
                                  'pca': _reduce_internal_pca_validate_args,
                                  'isomap': _reduce_internal_isomap_validate_args}

    kwargs['ndim'] = ndim
    method_specific_validation[method](matrix, **kwargs)


def _reduce_internal_lem_validate_args(matrix, **kwargs):
    """Raise an error if knn is not a fraction."""
    if kwargs['knn'] < 0 or kwargs['knn'] > 1:
        internal._raise_error('Parameter knn must be in [0,1] when using lem')


def _reduce_internal_pca_validate_args(matrix, **kwargs):
    """Raise an error if whiten is not a boolean."""
    if 'whiten' in kwargs.keys():
        if type(kwargs['whiten']) != bool:
            internal._raise_error('Parameter whiten must be a boolean')


def _reduce_internal_isomap_validate_args(matrix, **kwargs):
    """Raise an error if n_neighbors or n_iter is negative."""
    if kwargs['n_neighbors'] < 0:
        internal._raise_error('Parameter n_neighbors must be positive')

    if 'n_iter' in kwargs.keys():
        if kwargs['n_iter'] is not None and kwargs['n_iter'] < 0:
            internal._raise_error('Parameter n_iter must be positive or set as None')


def _reduce_internal_get_prefix(**kwargs):
    """Part of the file name of a REDUCE result: method, dimensions and any non-default parameter."""
    method = kwargs.pop('method')
    ndim = kwargs.pop('ndim')

    expected_params = _INTERNAL_VALIDATION[method]['expected_params']
    accepted_params = _INTERNAL_VALIDATION[method]['accepted_params']

    default_args = True

    for arg in kwargs.keys():
        if arg in expected_params.keys():
            if kwargs[arg] != expected_params[arg]:
                default_args = False
                break

        if arg in accepted_params.keys():
            if kwargs[arg] != accepted_params[arg]:
                default_args = False
                break

    if default_args:
        arg_prefix = '_defargs'
    else:
        sorted_args = sorted(kwargs.keys())
        arg_prefix = ''.join([f'_{arg}{kwargs[arg]}' for arg in sorted_args])

    return f'reduce{method}_nd{ndim}{arg_prefix}'


def _reduce_internal_pca(matrix, ndim, **reduction_params):
    """PCA of matrix to ndim dimensions."""
    whiten = reduction_params['whiten']
    pca_embedding = PCA(n_components=ndim, whiten=whiten)
    reduced_matrix = pca_embedding.fit_transform(np.transpose(matrix))
    return reduced_matrix


def _reduce_internal_lem(matrix, ndim, **reduction_params):
    """Laplacian eigenmaps of matrix to ndim dimensions, with knn as a fraction of the time points."""
    n_neighbors = int(np.round(matrix.shape[1] * reduction_params['knn']))
    gamma = reduction_params['gamma']
    spectral_embedding = SpectralEmbedding(n_components=ndim,
                                           affinity='nearest_neighbors',
                                           n_neighbors=n_neighbors,
                                           gamma=gamma,
                                           n_jobs=-1)

    reduced_matrix = spectral_embedding.fit_transform(np.transpose(matrix))
    return reduced_matrix


def _reduce_internal_isomap(matrix, ndim, **reduction_params):
    """Isomap of matrix to ndim dimensions."""
    n_neighbors = reduction_params['n_neighbors']
    n_iter = reduction_params['n_iter']

    iso_embedding = Isomap(n_components=ndim,
                           max_iter=n_iter,
                           n_neighbors=n_neighbors)

    reduced_matrix = iso_embedding.fit_transform(np.transpose(matrix))
    return reduced_matrix
