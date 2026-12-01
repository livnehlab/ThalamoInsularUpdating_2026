"""Static configuration for the 2-photon dataset: root paths, the mouse registry
and the mouse groups.

Part of core/, and imported with * by every script. Cue codes live in
experiment_constants.py.

Each mouse is a dict describing where its data lives and which sessions belong to
which experiment. Keys are optional -- a mouse only carries the ones for the
experiments it took part in.

    path                Root folder of the mouse.
    location            Implant coordinates: bregma and height in micrometers,
                        rotate in degrees.
    <experiment>_week   Name of the week folder holding the experiment.
    <experiment>_days   Day folders belonging to that week, in recording order.

Experiment types:

    needs               Hunger / thirst sessions.
    cell_types          Cell-type characterisation sessions.
    opto_water          Optogenetics sessions with water reward.
    opto_food           Optogenetics sessions with food reward.
    opto_no_behavior    Optogenetics control / test sessions without behavior.

Naming conventions: week folders are 'YYYYMM_DD_DD' (year and month of the first
day, then the first and last day of the recording week). Day folders are
'YYYYMMDD', with an 'a' / 'b' suffix when two separate recording sessions were
held on the same date - each is its own day folder and its own Day.

Mouse groups, iterated over by the scripts:

    ALL_MICE            Every mouse.
    OPTO_MICE           Mice of the optogenetic inhibition experiments.
    OPTO_CONTROL_MICE   Control mice of the optogenetic experiments.
    ALL_OPTO_RELEVANT   Both of the above.
    CELL_TYPES_MICE     Mice with cell-type characterisation sessions.

The three paths below are placeholders. Point them at the local data, results and
manifold-data directories before running anything.
"""
from os.path import join

BASE_PATH = r'...\2p_data'
RESULTS_PATH = r'...\figures'
MANIFOLD_PATH = r'...\manifold_data'


# Mice paths
MOUSE1 = {'path': join(BASE_PATH, 'YP02_01'),
          'location': {'bregma': -400, 'height': -3360, 'rotate': 308},
          'needs_week': '202206_12_16',
          'needs_days': ('20220612', '20220613', '20220614', '20220615a', '20220615b')
          }

MOUSE2 = {'path': join(BASE_PATH, 'YP02_02'),
          'location': {'bregma': -1250, 'height': -3600, 'rotate': 41},
          'needs_week': '202206_12_16',
          'needs_days': ('20220612', '20220613', '20220614', '20220615a', '20220615b')
          }

MOUSE3 = {'path': join(BASE_PATH, 'YP02_03'),
          'location': {'bregma': -600, 'height': -2900, 'rotate': 306},
          'needs_week': '202206_12_16',
          'needs_days': ('20220612', '20220613', '20220614', '20220615a', '20220615b')
          }

MOUSE_SS4 = {'path': join(BASE_PATH, 'SS4'),
             'location': {'bregma': 1005, 'height': -3800, 'rotate': 19},
             'needs_week': '202301_01_05',
             'needs_days': ('20230101', '20230102', '20230103', '20230104a', '20230104b'),
             'cell_types_week': '202301_30_03',
             'cell_types_days': ('20230130', '20230201a', '20230201b')
             }

MOUSE_SS6 = {'path': join(BASE_PATH, 'SS6_Yael'),
             'opto_water_week': '202401_14_16',
             'opto_water_days': ('20240114', '20240115', '20240116'),
             'opto_no_behavior_week': '202401_17_18',
             'opto_no_behavior_days': ('20240117', '20240118')
             }

MOUSE_SS37 = {'path': join(BASE_PATH, 'SS37_Yael'),
              'opto_water_week': '202408_07_09',
              'opto_water_days': ('20240807', '20240808', '20240809'),
              'opto_no_behavior_week': '202412_27_28',
              'opto_no_behavior_days': ('20241227', '20241228')
              }

MOUSE_SS38 = {'path': join(BASE_PATH, 'SS38_Yael'),
              'opto_water_week': '202408_07_09',
              'opto_water_days': ('20240807', '20240808', '20240809'),
              'opto_no_behavior_week': '202412_27_28',
              'opto_no_behavior_days': ('20241227', '20241228')
              }

MOUSE_YP64 = {'path': join(BASE_PATH, 'YP64'),
              'location': {'bregma': -560, 'height': -3600, 'rotate': 24},
              'needs_week': '202305_07_11',
              'needs_days': ('20230507', '20230508', '20230509', '20230510a', '20230510b'),
              'cell_types_week': '202305_23_27',
              'cell_types_days': ('20230523', '20230525a', '20230525b'),
              'opto_water_week': '202312_19_21',
              'opto_water_days': ('20231219', '20231220', '20231221'),
              'opto_no_behavior_week': '202312_27_28',
              'opto_no_behavior_days': ('20231227', '20231228')
              }

MOUSE_YP79 = {'path': join(BASE_PATH, 'YP79'),
              'location': {'bregma': 320, 'height': -3400, 'rotate': 318},
              'needs_week': '202308_26_30',
              'needs_days': ('20230826', '20230827', '20230828', '20230829a', '20230829b'),
              'opto_water_week': '202309_04_06',
              'opto_water_days': ('20230904', '20230905', '20230906'),
              'opto_food_week': '202309_10_14',
              'opto_food_days': ('20230910a', '20230910b', '20230912a', '20230912b', '20230914a', '20230914b'),
              'cell_types_week': '202309_26_28',
              'cell_types_days': ('20230926', '20230928a', '20230928b'),
              'opto_no_behavior_days': ('20231105', '20231106'),
              'opto_no_behavior_week': '202311_05_06'
              }

MOUSE_YP81 = {'path': join(BASE_PATH, 'YP81'),
              'location': {'bregma': -700, 'height': -4000, 'rotate': 331},
              'opto_water_week': '202312_19_21',
              'opto_water_days': ('20231219', '20231220', '20231221'),
              'opto_no_behavior_week': '202312_27_28',
              'opto_no_behavior_days': ('20231227', '20231228')
              }

MOUSE_YP82 = {'path': join(BASE_PATH, 'YP82'),
              'location': {'bregma': 360, 'height': -3700, 'rotate': 324},
              'needs_week': '202311_05_09',
              'needs_days': ('20231105', '20231106', '20231107', '20231108a', '20231108b'),
              'opto_water_week': '202312_25_27',
              'opto_water_days': ('20231225', '20231226', '20231227'),
              'opto_food_week': '202311_19_23',
              'opto_food_days': ('20231119a', '20231119b', '20231121a', '20231121b', '20231123a', '20231123b'),
              'cell_types_week': '202312_03_05',
              'cell_types_days': ('20231203', '20231205a', '20231205b'),
              'opto_no_behavior_days': ('20231213', '20231214'),
              'opto_no_behavior_week': '202312_13_14'
              }

MOUSE_YP83 = {'path': join(BASE_PATH, 'YP83'),
              'location': {'bregma': -500, 'height': -2900, 'rotate': 316},
              'needs_week': '202311_05_09',
              'needs_days': ('20231105', '20231106', '20231107', '20231108a', '20231108b'),
              'opto_water_week': '202311_14_16',
              'opto_water_days': ('20231114', '20231115', '20231116'),
              'opto_food_week': '202312_24_28',
              'opto_food_days': ('20231224a', '20231224b', '20231226a', '20231226b', '20231228a', '20231228b'),
              'cell_types_week': '202312_03_05',
              'cell_types_days': ('20231203', '20231205a', '20231205b'),
              'opto_no_behavior_days': ('20231213', '20231214'),
              'opto_no_behavior_week': '202312_13_14'
              }

MOUSE_YP84 = {'path': join(BASE_PATH, 'YP84'),
              'location': {'bregma': -700, 'height': -3200, 'rotate': 317},
              'needs_week': '202308_26_30',
              'needs_days': ('20230826', '20230827', '20230828', '20230829a', '20230829b'),
              'opto_water_week': '202309_04_06',
              'opto_water_days': ('20230904', '20230905', '20230906'),
              'opto_food_week': '202309_10_14',
              'opto_food_days': ('20230910a', '20230910b', '20230912a', '20230912b', '20230914a', '20230914b'),
              'cell_types_week': '202309_26_28',
              'cell_types_days': ('20230926', '20230928a', '20230928b'),
              'opto_no_behavior_days': ('20231107', '20231108'),
              'opto_no_behavior_week': '202311_07_08'
              }

MOUSE_YP86 = {'path': join(BASE_PATH, 'YP86'),
              'location': {'bregma': -780, 'height': -3400, 'rotate': 323},
              'needs_week': '202308_26_30',
              'needs_days': ('20230826', '20230827', '20230828', '20230829a', '20230829b'),
              'opto_water_week': '202309_04_06',
              'opto_water_days': ('20230904', '20230905', '20230906'),
              'opto_food_week': '202309_10_14',
              'opto_food_days': ('20230910a', '20230910b', '20230912a', '20230912b', '20230914a', '20230914b'),
              'cell_types_week': '202310_01_03',
              'cell_types_days': ('20231001', '20231003a', '20231003b'),
              'opto_no_behavior_days': ('20231105', '20231106'),
              'opto_no_behavior_week': '202311_05_06'
              }


# Mouse groups used by the analysis scripts
ALL_MICE = [MOUSE1, MOUSE2, MOUSE3, MOUSE_SS4, MOUSE_SS6, MOUSE_SS37, MOUSE_SS38, MOUSE_YP64, MOUSE_YP79,
            MOUSE_YP81, MOUSE_YP82, MOUSE_YP83, MOUSE_YP84, MOUSE_YP86]
OPTO_MICE = [MOUSE_YP64, MOUSE_YP79, MOUSE_YP81, MOUSE_YP82, MOUSE_YP83, MOUSE_YP84, MOUSE_YP86]
OPTO_CONTROL_MICE = [MOUSE_SS6, MOUSE_SS37, MOUSE_SS38]
ALL_OPTO_RELEVANT = OPTO_MICE + OPTO_CONTROL_MICE
CELL_TYPES_MICE = [MOUSE_SS4, MOUSE_YP64, MOUSE_YP79, MOUSE_YP82, MOUSE_YP83, MOUSE_YP84, MOUSE_YP86]
