from .day import Day


class Mouse:

    def __init__(self, mouse_dict, day_list):
        self.name = mouse_dict['name']
        self.days = [Day(self.name, day) for day in day_list]
