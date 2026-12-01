
BASE_PATH = r'...\behavior_rig'


YP104 = {
    'name': 'YP104',
    'food_days': ['20260111', '20260112'],
    'food_days_weight': [91, 91],
    'water_days': ['20260216', '20260217'],
    'water_days_weight': [89, 88]
}

YP105 = {
    'name': 'YP105',
    'food_days': ['20260111', '20260112'],
    'food_days_weight': [89, 89],
    'water_days': ['20260225', '20260226'],
    'water_days_weight': [89, 87]
}

YP106 = {
    'name': 'YP106',
    'food_days': ['20260111', '20260112'],
    'food_days_weight': [86, 86],
    'water_days': ['20260216', '20260217'],
    'water_days_weight': [86, 85]
}

YP107 = {
    'name': 'YP107',
    'food_days': ['20260111', '20260112'],
    'food_days_weight': [87, 87],
    'water_days': ['20260225', '20260226'],
    'water_days_weight': [85, 84]
}

YP108 = {
    'name': 'YP108',
    'food_days': ['20260111', '20260112'],
    'food_days_weight': [86, 86],
    'water_days': ['20260225', '20260226'],
    'water_days_weight': [89, 88]
}

YP109 = {
    'name': 'YP109',
    'water_days': ['20260216', '20260217'],
    'water_days_weight': [87, 87]
}

YP110 = {
    'name': 'YP110',
    'water_days': ['20260216', '20260217'],
    'water_days_weight': [94, 94]
}

YP111 = {
    'name': 'YP111',
    'water_days': ['20260216', '20260217'],
    'water_days_weight': [91, 92]
}

YP112 = {
    'name': 'YP112',
    'water_days': ['20260216', '20260217'],
    'water_days_weight': [85, 84]
}


ALL_MICE = [YP104, YP105, YP106, YP107, YP108, YP109, YP110, YP111, YP112]

WATER_SIGNAL = 2
FOOD_SIGNAL = 1
NEUTRAL_SIGNAL = 3

# Trial outcome codes assigned by classify_trials.py and used to label
# each trial's 'trials_type' in the day data (e.g. for filtering trials
# in the downstream statistics/plotting scripts).
DRANK = 1
NOT_DRANK = 2
ATE = 3
NOT_ATE = 4
NEUTRAL = 5
PROBLEM = 6
DROPPED_PELLET = 7

FRAME_RATE = 20
