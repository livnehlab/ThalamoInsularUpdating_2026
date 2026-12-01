from os import listdir
from os.path import basename, join

from .day import Day


class Mouse(object):

    def __init__(self, mouse_dict):
        self.path = mouse_dict['path']
        self.name = basename(mouse_dict['path'])
        self.days_paths = self.find_days(mouse_dict['days'])
        self.days = [Day(i) for i in self.days_paths]

    def find_days(self, days_list):
        all_files = listdir(self.path)
        days_paths = [join(self.path, day) for day in days_list if day in all_files]
        assert len(days_list) == len(days_paths)
        return days_paths
