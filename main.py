import argparse
import json
import logging
import os
import random
import re
import warnings
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

from barnda import BARNDA
from loaddata import EEGDatasetLoader, load_subject_data

warnings.filterwarnings('ignore')

_DEFAULT_SUBJECTS = {
	'bcic_iv_2a': list(range(1, 10)),
	'bcic_iv_2b': list(range(1, 10)),
	'bcic_iii_4a': list(range(1, 6)),
	'shu': list(range(1, 26)),
}


def parse_args():
	parser = argparse.ArgumentParser(description='MI-EEG Training Pipeline')

	parser.add_argument('--mode', type=str, default='within', choices=['within', 'cross'])
	parser.add_argument('--dataset-name', type=str, default='bcic_iv_2a')
	parser.add_argument('--data-root', type=str, default='./datasets')
	parser.add_argument('--base-dir', type=str, default='./_runs_/')
	parser.add_argument('--subjects', type=int, nargs='+', default=None)

	parser.add_argument('--epochs', type=int, default=300)
	parser.add_argument('--batch-size', type=int, default=64)
	parser.add_argument('--lr', type=float, default=0.002)
	parser.add_argument('--device', type=str, default='cuda')
	parser.add_argument('--seeds', type=int, nargs='+', default=[2026])

	parser.add_argument('--mmd-weight', type=float, default=1.0)

	return parser.parse_args()


def _evaluate(model, X, y, device):
	model.eval()
	with torch.no_grad():
		logits = model(X)
		preds = torch.argmax(logits, dim=1).cpu().numpy()

	acc = float(accuracy_score(y, preds))
	kappa = float(cohen_kappa_score(y, preds))
	return acc, kappa


def _save_history(save_path: str, history: dict):
	with open(save_path, 'w', encoding='utf-8') as f:
		json.dump(history, f, default=float, indent=2)


def set_seed(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed(seed)
		torch.cuda.manual_seed_all(seed)
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False


def create_experiment_dir(base_dir):
	os.makedirs(base_dir, exist_ok=True)
	existing_exps = []
	for entry in os.scandir(base_dir):
		if entry.is_dir():
			match = re.match(r'exp(\d+)', entry.name)
			if match:
				existing_exps.append(int(match.group(1)))
	new_exp_num = max(existing_exps) + 1 if existing_exps else 1
	exp_dir = os.path.join(base_dir, f'exp{new_exp_num}')
	os.makedirs(exp_dir)
	return exp_dir


def setup_logger(save_dir):
	log_dir = save_dir
	os.makedirs(log_dir, exist_ok=True)
	timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
	log_file = f'{log_dir}/train_{timestamp}.log'
	logger = logging.getLogger('train')
	logger.setLevel(logging.INFO)
	file_handler = logging.FileHandler(log_file)
	console_handler = logging.StreamHandler()
	formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
	file_handler.setFormatter(formatter)
	console_handler.setFormatter(formatter)
	logger.addHandler(file_handler)
	logger.addHandler(console_handler)
	return logger


def train_one_run(
	model,
	source_loader,
	target_loader,
	X_test,
	y_test,
	criterion_ce,
	optimizer,
	epochs: int,
	mmd_weight: float,
	device: str,
	subject: int,
	seed: int,
	run_dir: str,
	logger,
) -> dict:
	"""
	Train one epoch.
	"""
	history = {
		'train_loss': [],
		'test_acc': [],
		'test_kappa': [],
	}

	best_test_acc = 0.0
	final_test_acc = 0.0
	best_test_kappa = 0.0
	final_test_kappa = 0.0
	best_test_epoch = 0

	final_model_path = os.path.join(run_dir, 'final_model.pth')

	logger.info(f'[S{subject} Seed={seed}] === Starting Training ({epochs} epochs) ===')

	pbar = tqdm(
		range(epochs),
		desc=f'S{subject:02d}s{seed}',
		ncols=140,
		bar_format='{desc:12s}{percentage:4.0f}%|{bar:30}| {elapsed}<{remaining} {postfix}',
	)

	target_iter = iter(target_loader)

	for epoch in pbar:
		model.train()
		total_loss = 0.0

		for source_inputs, source_labels in source_loader:
			source_inputs, source_labels = source_inputs.to(device), source_labels.to(device)
			source_size = source_inputs.size(0)

			try:
				target_batch = next(target_iter)
			except StopIteration:
				target_iter = iter(target_loader)
				target_batch = next(target_iter)

			target_inputs = target_batch[0].to(device)

			if target_inputs.size(0) >= source_size:
				indices = torch.randperm(target_inputs.size(0))[:source_size]
				target_inputs = target_inputs[indices]
			else:
				repeat_times = (source_size + target_inputs.size(0) - 1) // target_inputs.size(0)
				target_inputs = target_inputs.repeat(repeat_times, *[1] * (target_inputs.dim() - 1))
				target_inputs = target_inputs[:source_size]

			source_logits, mmd_loss = model(source_inputs, target_inputs)
			cls_loss = criterion_ce(source_logits, source_labels)
			loss = cls_loss + mmd_weight * mmd_loss

			optimizer.zero_grad()
			loss.backward()
			optimizer.step()

			total_loss += loss.item() * source_inputs.size(0)

		avg_loss = total_loss / len(source_loader.dataset)
		history['train_loss'].append(float(avg_loss))

		test_acc, test_kappa = _evaluate(model, X_test, y_test, device)
		history['test_acc'].append(test_acc)
		history['test_kappa'].append(test_kappa)

		if test_acc > best_test_acc:
			best_test_acc = test_acc
			best_test_kappa = test_kappa
			best_test_epoch = epoch + 1

		if epoch == epochs - 1:
			final_test_acc, final_test_kappa = test_acc, test_kappa
			torch.save(model.state_dict(), final_model_path)

		_save_history(os.path.join(run_dir, 'history.json'), history)

		pbar.set_postfix_str(
			f'L={avg_loss:.3f} | TA={test_acc:.3f} BK={best_test_acc:.3f}@{best_test_epoch}'
		)

	logger.info(
		f'[S{subject} Seed={seed}] Best Test: Acc={best_test_acc:.4f} '
		f'Kappa={best_test_kappa:.4f} @E{best_test_epoch}'
	)
	logger.info(
		f'[S{subject} Seed={seed}] Final Test (last epoch): '
		f'Acc={final_test_acc:.4f}  Kappa={final_test_kappa:.4f}'
	)

	return {
		'best_test_acc': best_test_acc,
		'best_test_kappa': best_test_kappa,
		'best_test_epoch': best_test_epoch,
		'final_test_acc': final_test_acc,
		'final_test_kappa': final_test_kappa,
		'history': history,
	}


def main():
	args = parse_args()

	ds_key = args.dataset_name.strip().lower()
	if ds_key not in _DEFAULT_SUBJECTS and args.subjects is None:
		raise SystemExit(f"No default subjects for '{ds_key}'. Use --subjects.")
	all_subjects = _DEFAULT_SUBJECTS[ds_key]
	if args.subjects is None:
		args.subjects = all_subjects[:]

	save_dir = create_experiment_dir(os.path.join(args.base_dir, ds_key, args.mode))
	logger = setup_logger(save_dir)
	logger.info(f'Dataset={ds_key} | Mode={args.mode} | Random Seeds={args.seeds}')
	logger.info(f'Training Epochs: {args.epochs} epochs')
	logger.info(f'Experiment Output Directory: {save_dir}')

	loader = EEGDatasetLoader(data_root=args.data_root)

	final_results = {}

	for subject in args.subjects:
		logger.info(f'\n{"=" * 50}\nSUBJECT {subject}\n{"=" * 50}')

		if args.mode == 'within':
			source_x_train, source_y_train, target_x_data, target_y_data = load_subject_data(
				loader=loader,
				dataset_name=ds_key,
				test_subject=subject,
				all_subjects=all_subjects,
				cross_subject=False,
			)
		else:
			source_x_train, source_y_train, target_x_data, target_y_data = load_subject_data(
				loader=loader,
				dataset_name=ds_key,
				test_subject=subject,
				all_subjects=all_subjects,
				cross_subject=True,
			)

		n_classes = len(np.unique(source_y_train))
		n_ch, n_sp = source_x_train.shape[2], source_x_train.shape[3]
		logger.info(
			f'Train Shape={source_x_train.shape}  '
			f'Test Shape={target_x_data.shape}  '
			f'Num Classes={n_classes}'
		)

		source_x_train_t = torch.FloatTensor(source_x_train).to(args.device)
		source_y_train_t = torch.LongTensor(source_y_train.flatten()).to(args.device)
		target_x_data_t = torch.FloatTensor(target_x_data).to(args.device)
		target_y_data_np = target_y_data.flatten()

		final_results[subject] = []

		for seed in args.seeds:
			set_seed(seed)
			model = BARNDA(
				num_channels=n_ch,
				num_classes=n_classes,
				time_points=n_sp,
			).to(args.device)

			source_dataset = torch.utils.data.TensorDataset(source_x_train_t, source_y_train_t)
			source_loader = torch.utils.data.DataLoader(
				source_dataset, batch_size=args.batch_size, shuffle=True
			)

			target_dataset = torch.utils.data.TensorDataset(target_x_data_t)
			target_loader = torch.utils.data.DataLoader(
				target_dataset, batch_size=args.batch_size, shuffle=True
			)

			criterion_ce = nn.CrossEntropyLoss().to(args.device)
			optimizer = Adam(model.parameters(), lr=args.lr)

			run_dir = os.path.join(save_dir, f'sub{subject:02d}_seed{seed}')
			os.makedirs(run_dir, exist_ok=True)

			run_output = train_one_run(
				model=model,
				source_loader=source_loader,
				target_loader=target_loader,
				X_test=target_x_data_t,
				y_test=target_y_data_np,
				criterion_ce=criterion_ce,
				optimizer=optimizer,
				epochs=args.epochs,
				mmd_weight=args.mmd_weight,
				device=args.device,
				subject=subject,
				seed=seed,
				run_dir=run_dir,
				logger=logger,
			)

			final_results[subject].append(
				(run_output['final_test_acc'], run_output['final_test_kappa'])
			)

	final_file = os.path.join(save_dir, 'final_test_results.txt')
	with open(final_file, 'w', encoding='utf-8') as f:
		f.write(f'Dataset: {ds_key}  Training Mode: {args.mode}\n')
		f.write(f'Training Epochs: {args.epochs} epochs\n')
		f.write(f'Random Seeds: {args.seeds}\n')
		f.write('=' * 60 + '\n')
		f.write('FINAL (LAST EPOCH) TEST RESULTS (Acc/Kappa per subject per seed)\n')
		f.write('=' * 60 + '\n\n')

		all_accs = []
		for subject in args.subjects:
			records = final_results[subject]
			acc_list = [r[0] for r in records]
			kappa_list = [r[1] for r in records]
			mean_acc = np.mean(acc_list)
			std_acc = np.std(acc_list, ddof=1) if len(acc_list) > 1 else 0.0
			mean_kappa = np.mean(kappa_list)
			std_kappa = np.std(kappa_list, ddof=1) if len(kappa_list) > 1 else 0.0
			all_accs.append(mean_acc)

			f.write(
				f'Subject {subject:2d}: Acc={mean_acc:.4f}±{std_acc:.4f}  Kappa={mean_kappa:.4f}±{std_kappa:.4f}\n'
			)
			f.write(f'     Per seed Acc: {[f"{x:.4f}" for x in acc_list]}\n')
			f.write(f'     Per seed Kappa: {[f"{x:.4f}" for x in kappa_list]}\n\n')

		global_mean = np.mean(all_accs)
		global_std = np.std(all_accs, ddof=1) if len(all_accs) > 1 else 0.0
		f.write('=' * 60 + '\n')
		f.write(f'GLOBAL AVERAGE ACC: {global_mean:.4f}±{global_std:.4f}\n')

	logger.info(f'\n{"=" * 50}\nOVERALL EXPERIMENT SUMMARY\n{"=" * 50}')
	logger.info(f'Result file saved to: {save_dir}')
	logger.info(f' final_test_results.txt - Final (last epoch) on test set')


if __name__ == '__main__':
	main()