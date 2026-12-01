"""Align the cells of every day of a week to the same cell order.

Three stages, set in STAGE and run one at a time, with CellReg and a manual
selection in between (see cells_alligment.txt):

    1  write the matlab files CellReg aligns
    2  keep the cells CellReg matched on every day, and write a new iscell for the
       reference (week) day
    3  after the reference day was sorted by hand, write for every day
       iscell_relevant_cells.npy, F_reindex.npy and Fneu_reindex.npy, holding the
       matched cells in the reference day order
"""
import mat73
import numpy as np
from os import mkdir, listdir
from scipy.io import savemat
from os.path import join, isdir, dirname

from core.config import *
from core.mouse import Mouse

STAGE = 3
CELLS_SCORES_THRESH = 0.5

EXPERIMENT = 'needs'
MICE = ALL_MICE


class CellAlignment:
    """The alignment of one mouse's week to its reference (week) day. See the module docstring for the stages."""

    def __init__(self, mouse_dict, stage, experiment=EXPERIMENT):
        self.mouse_dict = mouse_dict
        self.stage = stage
        # The reference has to come first: everything below treats days[0] as it.
        self.days_names = [mouse_dict[f'{experiment}_week'], *mouse_dict[f'{experiment}_days']]
        self.mouse = Mouse(mouse_dict, self.days_names)
        self.mouse_reference = self.mouse.days[0]

    def analysis(self):
        """Run the stage set in STAGE. See the module docstring for the order."""
        mat_data_path = join(self.mouse_reference.path, 'matlab_analysis')
        results_path = join(mat_data_path, 'output')
        cells_dict_path = join(results_path, 'relevant_cells.npy')

        # Stage 1 - Creates matlab files for the alignment between days
        if self.stage == 1:
            isdir(mat_data_path) or mkdir(mat_data_path)
            isdir(results_path) or mkdir(results_path)
            self.create_cellreg_files(mat_data_path)
            print('stage 1 finished')

        # After CellReg processing
        # Stage 2 - Creates dictionary with all the cells that appeared in all of the days. Pythonic indexes.
        #         - Creates new "iscell.npy" for the reference day
        elif self.stage == 2:
            self.process_matlab_output(cells_dict_path, self.days_names)
            self.create_reference_day_iscell_file(cells_dict_path, self.mouse_reference)
            print('stage 2 finished')

        # After manual sorting
        # Stage 3 - creates "iscell.npy" new file by the new reference day classification.
        #         - creates new F.npy and Fneu.npy files - by new order
        elif self.stage == 3:
            self.find_matching_roi(self.mouse.days[1:], cells_dict_path, self.mouse_reference)
            print('stage 3 finished')

    # Stage 1 - write the matlab files CellReg aligns

    def create_cellreg_files(self, output_dir_path):
        """Write a CellReg input file for every day, and save all their index mappings together."""
        all_days_indexes = {}
        for day in self.mouse.days:
            correct_index = self.save_day_cellreg_file(day, output_dir_path)
            all_days_indexes[day.name] = correct_index
        np.save(join(output_dir_path, 'correct_indexes.npy'), all_days_indexes)

    def save_day_cellreg_file(self, day, output_dir_path):
        """Save the ROIs of one day as the matlab (.mat) file CellReg aligns.

        Returns the mapping between the ROI numbering inside that file and the
        numbering suite2p used, which differ because only accepted cells are
        written.
        """
        isdir(dirname(output_dir_path)) or mkdir(dirname(output_dir_path))

        file_name = join(output_dir_path, f'detected_roi_{day.name}.mat')
        suite2p_data = day.load_suite2p_output(['stat.npy', 'iscell.npy', 'ops.npy'])
        mat_lab_file, correct_indexes = self.build_cellreg_roi_matrix(suite2p_data)
        savemat(file_name, mat_lab_file)
        print(f'matlab file with roi matrix was saved in {file_name}')
        return correct_indexes

    @staticmethod
    def build_cellreg_roi_matrix(suite2p_data):
        """Turn the ROIs of one day into the matrix CellReg expects, under the
        allFiltersMat key it reads.

        Every accepted cell is drawn onto its own image of the field of view,
        each pixel carrying how strongly it belongs to that cell. Returns the
        matrix together with the mapping between the position of a cell in it and
        the number suite2p gave that cell, since only accepted cells are drawn.
        """
        roi, iscell, ops = suite2p_data
        ops_dict = ops[()]
        xpix = ops_dict['Lx']
        ypix = ops_dict['Ly']
        mask_coordinates = []
        correct_indexes = []
        current_cell_index = 0

        for i in range(len(roi)):
            if iscell[i][0] == 1.0:
                new_matrix = np.zeros([xpix, ypix])
                roi_x = roi[i]['xpix']
                roi_y = roi[i]['ypix']
                pixels_weights = roi[i]['lam']
                for pixel in range(len(roi_x)):
                    new_matrix[roi_y[pixel], roi_x[pixel]] = pixels_weights[pixel]
                mask_coordinates.append(new_matrix)
                correct_indexes.append([current_cell_index, i])
                current_cell_index += 1

        return {'allFiltersMat': np.array(mask_coordinates)}, correct_indexes

    # Stage 2 - keep the cells CellReg matched

    def process_matlab_output(self, results_path, days):
        """Keep the cells CellReg matched across days, and save their indexes.

        A cell is kept when CellReg found it on every day and scored the match
        above CELLS_SCORES_THRESH. Matlab counts from one, so the indexes are
        shifted down by one on the way in, and then mapped back from the CellReg
        numbering to the suite2p one.
        """
        mat_path = [join(dirname(results_path), file)
                    for file in listdir(dirname(results_path)) if 'cellReg' in file][0]
        data = mat73.loadmat(mat_path)
        cells_mapping = data['cell_registered_struct']['cell_to_index_map']
        pythonic_mapping = [[int(j) - 1 for j in i] for i in cells_mapping]
        cell_scores = data['cell_registered_struct']['cell_scores']
        relevant_cells = [v for i, v in enumerate(pythonic_mapping)
                          if -1 not in v and cell_scores[i] > CELLS_SCORES_THRESH]

        correct_index_path = join(dirname(dirname(results_path)), 'correct_indexes.npy')
        correct_indexes_data = np.load(correct_index_path, allow_pickle=True)[()]
        fixed_cells = []
        for i in range(len(relevant_cells)):
            correct_cell_index = []
            for j, day in enumerate(days):
                current_index = relevant_cells[i][j]
                correct_index = correct_indexes_data[day][current_index][1]
                correct_cell_index.append(correct_index)
            fixed_cells.append(correct_cell_index)
        np.save(results_path, fixed_cells)

    @staticmethod
    def create_reference_day_iscell_file(dict_path, reference_day):
        """Write an iscell file for the reference day holding only the matched cells.

        Saved beside the original as iscell_reference_day.npy, to be sorted by
        hand and then put in place of it.
        """
        data_location = reference_day.suite2p_path()
        new_iscell_location = join(data_location, 'iscell_reference_day.npy')

        cells_data = np.load(dict_path, allow_pickle=True)
        reference_day_cells = [int(cells_data[i][0]) for i in range(len(cells_data))]
        iscell_reference_day = reference_day.load_suite2p_output(['iscell.npy'])[0]
        new_iscell = iscell_reference_day.copy()

        for i in range(len(iscell_reference_day)):
            if i in reference_day_cells:
                new_iscell[i][0] = 1.0
            else:
                new_iscell[i][0] = 0.0

        np.save(new_iscell_location, new_iscell)

    # Stage 3 - rewrite every day to follow the reference

    @staticmethod
    def find_matching_roi(days, dict_path, reference_day):
        """Rewrite each day to follow the cells kept on the reference day.

        Every day gets an iscell file marking only its matched cells, and copies
        of its fluorescence and neuropil holding just those cells, reordered so
        that position n means the same cell on every day of the experiment.

        The first index of each entry in the matched-cells file belongs to the
        reference day, and the days that follow it come in the order they were
        aligned in.
        """
        cells_data = np.load(dict_path, allow_pickle=True)

        iscell_reference_day = reference_day.load_suite2p_output(['iscell.npy'])[0]
        all_reference_day_cells = np.array([cells_data[i][0] for i in range(len(cells_data))])

        # Selecting all the cells from reference day "iscell" file
        reference_day_index = []
        for i in range(len(iscell_reference_day)):
            if iscell_reference_day[i][0] == 1.0:
                reference_day_index.append(i)

        missing_cells = [i for i in reference_day_index if i not in all_reference_day_cells]
        if missing_cells:
            raise ValueError(f'cells accepted on the reference day but missing from {dict_path}: {missing_cells}')

        reference_day_cells = set(reference_day_index)
        for day_i, day in enumerate(days):
            suite2p_path = day.suite2p_path()
            new_iscell_location = join(suite2p_path, 'iscell_relevant_cells.npy')
            iscell_data, cells_activity_data, cells_neuropil_data = day.load_suite2p_output(
                ['iscell.npy', 'F.npy', 'Fneu.npy'])
            current_day_final_iscell_data = iscell_data.copy()
            # reminder, first number is reference day
            current_day_indexes = [roi[day_i + 1] for roi in cells_data if roi[0] in reference_day_cells]
            # creating new activity and neuropil files of only relevant cells, reordered by the REFERENCE day
            new_activity = [cells_activity_data[i] for i in current_day_indexes]
            new_neuropil = [cells_neuropil_data[i] for i in current_day_indexes]
            matched_cells = set(current_day_indexes)
            for cell in range(len(iscell_data)):
                if cell in matched_cells:
                    current_day_final_iscell_data[cell][0] = 1.0
                else:
                    current_day_final_iscell_data[cell][0] = 0.0

            np.save(new_iscell_location, current_day_final_iscell_data)
            np.save(join(suite2p_path, 'F_reindex.npy'), new_activity)
            np.save(join(suite2p_path, 'Fneu_reindex.npy'), new_neuropil)


def main(stage, mice):
    for mouse_dict in mice:
        if f'{EXPERIMENT}_week' not in mouse_dict:
            continue
        process = CellAlignment(mouse_dict, stage)
        process.analysis()


if __name__ == '__main__':
    main(STAGE, MICE)
