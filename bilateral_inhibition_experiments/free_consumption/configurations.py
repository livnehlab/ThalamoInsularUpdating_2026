"""Shared mouse data and paths for the free_consumption analysis scripts."""

MAIN_FIG_PATH = r'...figures\free_consumption'
BASE_PATH = r'...\data_free_consumption'

FRAME_RATE = 1000  # Hz, sampling rate of the raw behavior recordings used here


# Free water consumption: control/opto recording days (as folder names under
# BASE_PATH/<mouse>/<day>) and body weight (%) on each day.
WATER_MICE = {
    'YP104': {'control': '20260503', 'opto': '20260507', 'BW': [92, 91]},
    'YP105': {'control': '20260503', 'opto': '20260507', 'BW': [88, 89]},
    'YP106': {'control': '20260503', 'opto': '20260507', 'BW': [86, 88]},
    'YP107': {'control': '20260503', 'opto': '20260507', 'BW': [85, 86]},
    'YP108': {'control': '20260503', 'opto': '20260507', 'BW': [90, 91]},
    'YP109': {'control': '20260503', 'opto': '20260507', 'BW': [88, 86]},
    'YP110': {'control': '20260503', 'opto': '20260507', 'BW': [91, 93]},
    'YP111': {'control': '20260503', 'opto': '20260507', 'BW': [87, 89]},
}


# Free food consumption: body weight (%), mouse weight (g), and per-day food
# remaining (g) for the control and opto sessions (first value = baseline).
FOOD_MICE = {
    'YP95': {
        'BW': [90, 89],
        'weight': [26.4, 26],
        'control': [5.67, 5.42, 5.01, 4.93, 4.75, 4.42, 4.22],
        'opto': [6.3, 5.73, 5.39, 5.04, 4.92, 4.78, 4.65]
    },
    'YP96': {
        'BW': [87, 87],
        'weight': [19.8, 19.5],
        'control': [6.44, 5.97, 5.62, 5.29, 5.01, 4.66, 4.5],
        'opto': [5.94, 5.05, 4.5, 4.08, 3.84, 3.24, 2.76]
    },
    'YP97': {
        'BW': [86, 86],
        'weight': [21.2, 21.4],
        'control': [5.53, 5.0, 4.41, 4.15, 3.65, 3.17, 2.9],
        'opto': [6.65, 5.9, 5.54, 5.18, 4.77, 4.22, 4.12]
    },
    'YP100': {
        'BW': [86, 87],
        'weight': [24.5, 23.8],
        'control': [6.00, 5.55, 5.26, 4.90, 4.62, 4.26, 3.92],
        'opto': [6.5, 5.75, 5.29, 4.75, 4.43, 3.92, 3.69]
    },
    'YP101': {
        'BW': [85, 84],
        'weight': [19.7, 19.4],
        'control': [6.53, 5.88, 5.53, 5.38, 5.14, 4.78, 4.7],
        'opto': [5.99, 5.35, 4.7, 4.49, 4.28, 3.89, 3.86]
    },
    'YP104': {
        'BW': [92, 89],
        'weight': [24.7, 25.3],
        'control': [5.86, 5.27, 4.99, 4.7, 4.27, 3.88, None],
        'opto': [6.45, 5.79, 5.28, 5.15, 4.91, 4.70, 4.48]
    },
    'YP105': {
        'BW': [87, 91],
        'weight': [24.8, 25],
        'control': [5.72, 5.41, 5.19, 4.90, 4.43, 4.42, 3.92],
        'opto': [5.17, 4.71, 4.40, 4.05, 3.90, 3.64, 3.47]
    },
    'YP106': {
        'BW': [84, 86],
        'weight': [22.2, 22.4],
        'control': [5.78, 5.03, 4.74, 4.39, 4.38, 4.04, 3.92],
        'opto': [5.92, 5.07, 4.81, 4.67, 4.34, 4.02, 3.73]
    },
    'YP107': {
        'BW': [86, 86],
        'weight': [21.3, 20.6],
        'control': [6.51, 5.54, 5.01, 4.84, 4.41, 4.35, 3.86],
        'opto': [6.23, 5.08, 4.64, 4.32, 3.61, 3.53, 3.26]
    },
    'YP108': {
        'BW': [89, 86],
        'weight': [22.2, 21.6],
        'control': [6.45, 5.4, 4.16, 3.8, 2.86, 2.33, None],
        'opto': [5.71, 4.43, 3.37, 2.4, 1.93, 1.35, 0.66]
    }
}


# Food consumption for satiated mice (short, 3-measurement sessions),
# used only by food_satiated_vs_hungry.py.
SATIATED_MICE = {
    # 'YP103': {'control': [4.06, 4.06, 4.02], 'opto': [5.12, 5.12, 5.12]},
    'YP104': {'control': [5.88, 5.88, 5.88], 'opto': [5.40, 5.40, 5.37]},
    'YP105': {'control': [4.90, 4.89, 4.86], 'opto': [4.12, 4.11, 4.06]},
    'YP106': {'control': [5.76, 5.75, 5.70], 'opto': [4.63, 4.63, 4.63]},
    'YP107': {'control': [6.68, 6.65, 6.61], 'opto': [4.68, 4.68, 4.67]},
    'YP108': {'control': [6.38, 6.33, 6.32], 'opto': [4.30, 4.30, 4.29]},
}
