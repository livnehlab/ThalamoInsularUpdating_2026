from os.path import join

BASE_PATH = r'...\dopamine_data'
FIGURES_PATH = r'...\figures\dopamine'

# Mice paths
MOUSE_YP75 = {'path': join(BASE_PATH, 'YP75'), 'days': ('20230612', '20230621', '20230614', '20230615')}
MOUSE_YP76 = {'path': join(BASE_PATH, 'YP76'), 'days': ('20230827', '20230828', '20230829', '20230830')}
MOUSE_YP77 = {'path': join(BASE_PATH, 'YP77'), 'days': ('20230827', '20230828', '20230829', '20230830')}
MOUSE_IP3 = {'path': join(BASE_PATH, 'IP3'), 'days': ('20231217', '20231218', '20231220', '20231221')}
MOUSE_IP6 = {'path': join(BASE_PATH, 'IP6'), 'days': ('20231217', '20231218', '20231219', '20231220')}


ALL_MICE = [MOUSE_YP75, MOUSE_YP76, MOUSE_YP77, MOUSE_IP3, MOUSE_IP6]
