"""Fiber photometry mouse data: per-mouse control/opto recording days for
each condition (injection type or hunger state)."""

FIG_PATH = r'...\photometry_gcamp\figures'
BASE_PATH = r'...\photometry_gcamp'


YP95 = {
    'name': 'YP95',
    'NaCl': {'control': '20260414', 'opto': '20260416'},
    'CCK': {'control': '20260420', 'opto': '20260423'},
    'Exe4': {'control': '20260426', 'opto': '20260429'},
    'saline': {'control': '20260503', 'opto': '20260505'},
    'hunger': {'control': '20260507', 'opto': '20260526'}
}

YP96 = {
    'name': 'YP96',
    'NaCl': {'control': '20260414', 'opto': '20260416'},
    'CCK': {'control': '20260426', 'opto': '20260423'},
    'Exe4': {'control': '20260428', 'opto': '20260501'},
    'saline': {'control': '20260504', 'opto': '20260507'},
    'hunger': {'control': '20260525', 'opto': '20260526'}
}

YP97 = {
    'name': 'YP97',
    'NaCl': {'control': '20260414', 'opto': '20260416'},
    'CCK': {'control': '20260420', 'opto': '20260423'},
    'Exe4': {'control': '20260426', 'opto': '20260429'},
    'saline': {'control': '20260503', 'opto': '20260505'},
    'hunger': {'control': '20260507', 'opto': '20260528'}
}

YP100 = {
    'name': 'YP100',
    'CCK': {'control': '20260412', 'opto': '20260414'},
    'NaCl': {'control': '20260416', 'opto': '20260419'},
    'Exe4': {'control': '20260423', 'opto': '20260426'},
    'saline': {'control': '20260429', 'opto': '20260501'},
    'hunger': {'control': '20260503', 'opto': '20260524'}
}

YP101 = {
    'name': 'YP101',
    'CCK': {'control': '20260412', 'opto': '20260414'},
    'NaCl': {'control': '20260415', 'opto': '20260416'},
    'Exe4': {'control': '20260420', 'opto': '20260423'},
    'saline': {'control': '20260506', 'opto': '20260428'},
    'hunger': {'control': '20260503', 'opto': '20260524'}
}

ALL_MICE = [YP95, YP96, YP97, YP100, YP101]
