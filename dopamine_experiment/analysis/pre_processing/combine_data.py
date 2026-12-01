import numpy as np
from os.path import join

from core.configurations import *
from core.mouse import Mouse


def analyze_day(day):
    photometry_data = np.load(join(day.path, 'photometry_data_by_trials.npy'), allow_pickle=True)[()]['data']
    behavior_data = np.load(join(day.path, 'behavioral_data.npy'), allow_pickle=True)[()]
    behavior_data['data_trials'] = photometry_data
    assert len(photometry_data) == len(behavior_data['cues'])

    save_path = join(day.path, 'combined_data.npy')
    np.save(save_path, behavior_data)
    print(f'finished analyzing {day.mouse_name} {day.name}')


def main():
    for m in ALL_MICE:
        mouse = Mouse(m)
        for day in mouse.days:
            analyze_day(day)


if __name__ == '__main__':
    main()
