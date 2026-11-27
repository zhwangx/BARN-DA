import os
from os.path import join
from typing import List, Any

import numpy as np
from scipy.io import loadmat


class EEGDatasetLoader:
	def __init__(self, data_root: str = 'datasets'):
		self.data_root = data_root
		self._dataset_method_map = {
			'bcic_iii_4a': self.get_bcic_iii_4a,
			'bcic_iv_2a': self.get_bcic_iv_2a,
			'bcic_iv_2b': self.get_bcic_iv_2b,
			'shu': self.get_shu,
		}

	def get_bcic_iii_4a(self, subject: int):
		data_path = join(self.data_root, 'BCIC-III-4a')
		sub_suffix = {1: 'aa', 2: 'al', 3: 'av', 4: 'aw', 5: 'ay'}
		if subject not in sub_suffix:
			raise ValueError(f'BCIC III 4a only supports subjects 1-5, got {subject}')

		eeg_path = os.path.join(
			data_path,
			f'data_set_IVa_{sub_suffix[subject]}_mat',
			'100Hz',
			f'data_set_IVa_{sub_suffix[subject]}.mat',
		)
		label_path = os.path.join(data_path, f'true_labels_{sub_suffix[subject]}.mat')

		if not os.path.exists(eeg_path):
			raise FileNotFoundError(f'BCIC III 4a data file not found: {eeg_path}')
		if not os.path.exists(label_path):
			raise FileNotFoundError(f'BCIC III 4a label file not found: {label_path}')

		mat_eeg = loadmat(eeg_path)
		mat_labels = loadmat(label_path)

		data = mat_eeg['cnt'].T
		markers = mat_eeg['mrk'][0][0][0]
		y = mat_labels['true_y']
		test_idx = mat_labels['test_idx'][0, 0]

		sfreq = mat_eeg['nfo']['fs'][0][0][0][0]

		start = int(sfreq * 0.0)
		stop = int(sfreq * 3.5)
		trial_length = stop - start
		n_trials = y.shape[-1]
		n_channels = data.shape[0]

		X = np.zeros((n_trials, n_channels, trial_length))
		for i, marker in enumerate(markers[0]):
			X[i, :, :] = data[:, marker + start : marker + stop]

		X = np.expand_dims(X, axis=1)
		y = y - 1

		X_train, X_test = X[: test_idx - 1], X[test_idx - 1 :]
		y_train, y_test = y[0, : test_idx - 1], y[0, test_idx - 1 :]

		return X_train, y_train, X_test, y_test

	def get_bcic_iv_2b(self, subject: int):
		data_path = join(self.data_root, 'BCIC-IV-2b')
		if not (1 <= subject <= 9):
			raise ValueError(f'BCIC IV 2b only supports subjects 1-9, got {subject}')

		fs = 250
		n_channels = 3
		window_length = 7 * fs
		t1, t2 = 3 * fs, 7 * fs
		T = t2 - t1

		train_file = f'{data_path}/B0{subject}T.mat'
		test_file = f'{data_path}/B0{subject}E.mat'
		if not os.path.exists(train_file):
			raise FileNotFoundError(f'BCIC IV 2b training file not found: {train_file}')
		if not os.path.exists(test_file):
			raise FileNotFoundError(f'BCIC IV 2b test file not found: {test_file}')

		train_data = np.zeros((500, n_channels, window_length))
		train_labels = np.zeros(500)
		train_valid_trials = 0

		test_data = np.zeros((500, n_channels, window_length))
		test_labels = np.zeros(500)
		test_valid_trials = 0

		mat_train = loadmat(train_file)['data']
		for i in range(mat_train.size):
			trial_data = mat_train[0, i][0, 0][0]
			trial_indices = mat_train[0, i][0, 0][1]
			trial_labels = mat_train[0, i][0, 0][2]

			for trial in range(trial_indices.size):
				start_idx = int(trial_indices[trial].item())
				end_idx = start_idx + window_length
				train_data[train_valid_trials] = np.transpose(
					trial_data[start_idx:end_idx, :n_channels]
				)
				train_labels[train_valid_trials] = int(trial_labels[trial].item())
				train_valid_trials += 1

		mat_test = loadmat(test_file)['data']
		for i in range(mat_test.size):
			trial_data = mat_test[0, i][0, 0][0]
			trial_indices = mat_test[0, i][0, 0][1]
			trial_labels = mat_test[0, i][0, 0][2]

			for trial in range(trial_indices.size):
				start_idx = int(trial_indices[trial].item())
				end_idx = start_idx + window_length
				test_data[test_valid_trials] = np.transpose(
					trial_data[start_idx:end_idx, :n_channels]
				)
				test_labels[test_valid_trials] = int(trial_labels[trial].item())
				test_valid_trials += 1

		X_train = train_data[:train_valid_trials, :, t1:t2].reshape(
			train_valid_trials, 1, n_channels, T
		)
		y_train = (train_labels[:train_valid_trials] - 1).astype(int)

		X_test = test_data[:test_valid_trials, :, t1:t2].reshape(
			test_valid_trials, 1, n_channels, T
		)
		y_test = (test_labels[:test_valid_trials] - 1).astype(int)

		return X_train, y_train, X_test, y_test

	def get_bcic_iv_2a(self, subject: int):
		data_path = join(self.data_root, 'BCIC-IV-2a')
		if not (1 <= subject <= 9):
			raise ValueError(f'BCIC IV 2a only supports subjects 1-9, got {subject}')

		fs = 250
		n_channels = 22
		window_length = 7 * fs
		t1, t2 = 2 * fs, 6 * fs
		T = t2 - t1

		train_file = f'{data_path}/A0{subject}T.mat'
		test_file = f'{data_path}/A0{subject}E.mat'
		if not os.path.exists(train_file):
			raise FileNotFoundError(f'BCIC IV 2a training file not found: {train_file}')
		if not os.path.exists(test_file):
			raise FileNotFoundError(f'BCIC IV 2a test file not found: {test_file}')

		train_data = np.zeros((500, n_channels, window_length))
		train_labels = np.zeros(500)
		train_valid_trials = 0

		test_data = np.zeros((500, n_channels, window_length))
		test_labels = np.zeros(500)
		test_valid_trials = 0

		mat_train = loadmat(train_file)['data']
		for i in range(mat_train.size):
			trial_data = mat_train[0, i][0, 0][0]
			trial_indices = mat_train[0, i][0, 0][1]
			trial_labels = mat_train[0, i][0, 0][2]

			for trial in range(trial_indices.size):
				start_idx = int(trial_indices[trial].item())
				end_idx = start_idx + window_length
				train_data[train_valid_trials] = np.transpose(
					trial_data[start_idx:end_idx, :n_channels]
				)
				train_labels[train_valid_trials] = int(trial_labels[trial].item())
				train_valid_trials += 1

		mat_test = loadmat(test_file)['data']
		for i in range(mat_test.size):
			trial_data = mat_test[0, i][0, 0][0]
			trial_indices = mat_test[0, i][0, 0][1]
			trial_labels = mat_test[0, i][0, 0][2]

			for trial in range(trial_indices.size):
				start_idx = int(trial_indices[trial].item())
				end_idx = start_idx + window_length
				test_data[test_valid_trials] = np.transpose(
					trial_data[start_idx:end_idx, :n_channels]
				)
				test_labels[test_valid_trials] = int(trial_labels[trial].item())
				test_valid_trials += 1

		X_train = train_data[:train_valid_trials, :, t1:t2].reshape(
			train_valid_trials, 1, n_channels, T
		)
		y_train = (train_labels[:train_valid_trials] - 1).astype(int)

		X_test = test_data[:test_valid_trials, :, t1:t2].reshape(
			test_valid_trials, 1, n_channels, T
		)
		y_test = (test_labels[:test_valid_trials] - 1).astype(int)

		return X_train, y_train, X_test, y_test

	def get_shu(self, subject: int):
		data_path = join(self.data_root, 'SHU')
		subject_str = f'{subject:03d}'
		if not (1 <= subject <= 25):
			raise ValueError(f'SHU only supports subjects 1-25, got {subject}')

		train_sessions = ['01', '02', '03']
		test_sessions = ['04', '05']

		X_train_list, y_train_list = [], []
		X_test_list, y_test_list = [], []

		for ses in train_sessions:
			file_path = join(data_path, f'sub-{subject_str}_ses-{ses}_task_motorimagery_eeg.mat')
			mat_data = loadmat(file_path)
			X_train_list.append(np.array(mat_data['data']))
			y_train_list.append(np.array(mat_data['labels']).squeeze())

		for ses in test_sessions:
			file_path = join(data_path, f'sub-{subject_str}_ses-{ses}_task_motorimagery_eeg.mat')
			mat_data = loadmat(file_path)
			X_test_list.append(np.array(mat_data['data']))
			y_test_list.append(np.array(mat_data['labels']).squeeze())

		X_train = np.concatenate(X_train_list, axis=0)
		y_train = np.concatenate(y_train_list, axis=0)
		X_test = np.concatenate(X_test_list, axis=0)
		y_test = np.concatenate(y_test_list, axis=0)

		X_train = np.expand_dims(X_train, axis=1)
		X_test = np.expand_dims(X_test, axis=1)

		if np.min(y_train) == 1:
			y_train = y_train - 1
		if np.min(y_test) == 1:
			y_test = y_test - 1

		return X_train, y_train, X_test, y_test

	def get_dataset(self, dataset_name: str, subject: int):
		dataset_name_lower = dataset_name.strip().lower()

		if dataset_name_lower not in self._dataset_method_map:
			supported_datasets = ', '.join(self._dataset_method_map.keys())
			raise ValueError(
				f'Unsupported dataset: {dataset_name}. Supported datasets are: {supported_datasets}'
			)

		load_method = self._dataset_method_map[dataset_name_lower]
		return load_method(subject=subject)


def load_subject_data(
	loader: Any, dataset_name: str, test_subject: int, all_subjects: List[int], cross_subject: bool
):
	if cross_subject:
		train_subjects = [s for s in all_subjects if s != test_subject]

		X_train_list = []
		y_train_list = []

		for subject in train_subjects:
			X1, y1, X2, y2 = loader.get_dataset(dataset_name=dataset_name, subject=subject)
			X_combined = np.concatenate([X1, X2], axis=0)
			y_combined = np.concatenate([y1, y2], axis=0)

			X_train_list.append(X_combined)
			y_train_list.append(y_combined)

		X_train = np.concatenate(X_train_list, axis=0)
		y_train = np.concatenate(y_train_list, axis=0)

		X_test1, y_test1, X_test2, y_test2 = loader.get_dataset(
			dataset_name=dataset_name, subject=test_subject
		)
		X_test = np.concatenate([X_test1, X_test2], axis=0)
		y_test = np.concatenate([y_test1, y_test2], axis=0)

		return X_train, y_train, X_test, y_test

	else:
		X_train, y_train, X_test, y_test = loader.get_dataset(
			dataset_name=dataset_name, subject=test_subject
		)
		return X_train, y_train, X_test, y_test