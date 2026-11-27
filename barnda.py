import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function


def qr_alg(matrix, max_iter=2):
	dim = matrix.shape[1]
	curr_mat = matrix.clone().to(matrix.device)
	cum_ortho = torch.eye(dim, device=matrix.device)
	for _ in range(max_iter):
		ortho_mat, upper_tri = torch.linalg.qr(curr_mat)
		curr_mat = upper_tri @ ortho_mat
		cum_ortho = cum_ortho @ ortho_mat
	return torch.diagonal(curr_mat, dim1=1, dim2=2), cum_ortho


def ensure_sym(matrix):
	return 0.5 * (matrix + matrix.transpose(-1, -2))


class CenteredGramMatrix(nn.Module):
	@staticmethod
	def create_cent_mat(num_samples, device, dtype):
		ones = torch.ones(num_samples, num_samples, device=device, dtype=dtype)
		eye = torch.eye(num_samples, num_samples, device=device, dtype=dtype)
		return (1.0 / num_samples) * eye - (1.0 / (num_samples**2)) * ones

	def batch_cent_gram(self, x):
		b, c, m = x.size()
		cent_mat = self.create_cent_mat(m, x.device, x.dtype)
		batch_cent_mat = cent_mat.view(1, m, m).repeat(b, 1, 1)
		gram = x @ batch_cent_mat @ x.mT
		return gram + torch.eye(c, device=x.device, dtype=x.dtype) * 1e-8

	def forward(self, x):
		return self.batch_cent_gram(x)


class SymEigenDecomp:
	@staticmethod
	def forward(mat, func, ensure_psd=False):
		eig_vals, eig_vecs = qr_alg(mat)
		if ensure_psd:
			eps = torch.finfo(eig_vals.dtype).eps
			eig_vals = eig_vals.clamp(min=eps)
		eig_vals_mod = func(eig_vals)
		out_mat = eig_vecs @ torch.diag_embed(eig_vals_mod) @ eig_vecs.transpose(-1, -2)
		return out_mat, eig_vals, eig_vals_mod, eig_vecs

	@staticmethod
	def backward(d_out, eig_vals, eig_vals_mod, eig_vecs, func_der):
		eps = torch.finfo(eig_vals.dtype).eps
		denom = eig_vals[..., None] - eig_vals[..., None].transpose(-1, -2)
		is_eq = denom.abs() < eps
		denom[is_eq] = 1.0
		num_ne = eig_vals_mod[..., None] - eig_vals_mod[..., None].transpose(-1, -2)
		num_ne[is_eq] = 0
		eig_der = func_der(eig_vals)
		num_eq = 0.5 * (eig_der[..., None] + eig_der[..., None].transpose(-1, -2))
		num_eq[~is_eq] = 0
		coeff = (num_ne + num_eq) / denom
		d_mat = (
			eig_vecs
			@ (coeff * (eig_vecs.transpose(-1, -2) @ ensure_sym(d_out) @ eig_vecs))
			@ eig_vecs.transpose(-1, -2)
		)
		return d_mat


class SymMatrixLog(Function):
	@staticmethod
	def value(eig_vals):
		eps = torch.finfo(eig_vals.dtype).eps
		return eig_vals.clamp(min=eps).log()

	@staticmethod
	def derivative(eig_vals):
		eps = torch.finfo(eig_vals.dtype).eps
		eig_der = eig_vals.reciprocal()
		eig_der[eig_vals <= eps] = 0
		return eig_der

	@staticmethod
	def forward(ctx, mat):
		out_mat, eig_vals, eig_vals_mod, eig_vecs = SymEigenDecomp.forward(mat, SymMatrixLog.value)
		ctx.save_for_backward(eig_vals, eig_vals_mod, eig_vecs)
		return out_mat

	@staticmethod
	def backward(ctx, *grad_outputs):
		d_out = grad_outputs[0]
		eig_vals, eig_vals_mod, eig_vecs = ctx.saved_tensors
		return SymEigenDecomp.backward(
			d_out, eig_vals, eig_vals_mod, eig_vecs, SymMatrixLog.derivative
		), None


class SPDTransform(nn.Module):
	def __init__(self):
		super().__init__()

	@staticmethod
	def forward(x):
		return SymMatrixLog.apply(x)


class SPDVectorize(nn.Module):
	def __init__(self, in_size):
		super().__init__()
		mask = torch.triu(torch.ones([in_size, in_size], dtype=torch.bool), diagonal=0)
		self.register_buffer('mask', mask)

	def forward(self, x):
		x = x[..., self.mask]
		return x


class Conv1dWithConstraint(nn.Conv1d):
	def __init__(self, *args, max_norm=None, **kwargs):
		self.max_norm = max_norm
		super().__init__(*args, **kwargs)

	def forward(self, x):
		if self.max_norm is not None:
			self.weight.data = torch.renorm(
				self.weight.data, p=2, dim=0, maxnorm=float(self.max_norm)
			)
		return super().forward(x)


class LightweightConv1d(nn.Module):
	def __init__(
		self,
		in_channels,
		kernel_size,
		depth_multiplier,
		padding='same',
	):
		super().__init__()
		self.in_channels = in_channels
		self.padding = padding

		out_channels = depth_multiplier
		self.weight = nn.Parameter(torch.Tensor(out_channels, 1, kernel_size))
		self.bias = nn.Parameter(torch.Tensor(out_channels))

		nn.init.xavier_uniform_(self.weight)
		nn.init.constant_(self.bias, 0.0)

	def forward(self, x):
		B, C, T = x.shape
		x = x.reshape(B * C, 1, T)

		x = F.conv1d(x, self.weight, bias=self.bias, padding=self.padding)
		# x shape: (B*C, depth_multiplier, T_out)

		return x.view(B, C * self.weight.size(0), -1)


class BandAwareModule(nn.Module):
	def __init__(self, num_channels, seq_length, sampling_rate=250.0):
		super().__init__()
		self.num_channels = num_channels
		self.seq_length = seq_length
		self.sampling_rate = sampling_rate
		self.bands = {
			'delta': (0.5, 4),
			'theta': (4, 8),
			'alpha': (8, 13),
			'beta': (13, 30),
			'gamma': (30, 45),
		}
		self.channel_wise_conv = nn.Conv1d(
			in_channels=1,
			out_channels=1,
			kernel_size=self._get_kernel_size(),
			padding=self._get_kernel_size() // 2,
			bias=False,
			dtype=torch.float32,
		)
		self.sigmoid = nn.Sigmoid()
		self.alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))
		self.norm = nn.LayerNorm(seq_length, dtype=torch.float32)

	def _get_kernel_size(self, gamma=2, b=1):
		k = max(math.floor((int(math.log2(self.num_channels) + b)) / gamma), 1)
		return k if k % 2 == 1 else k + 1

	def get_band_mask(self, freqs, band: str):
		low, high = self.bands[band]
		return ((freqs >= low) & (freqs <= high)).to(dtype=freqs.dtype)

	def forward(self, x):
		identity = x
		X = torch.fft.rfft(x, dim=-1)
		freqs = torch.fft.rfftfreq(self.seq_length, 1 / self.sampling_rate).to(
			x.device, dtype=x.dtype
		)

		band_features = {}
		band_powers = []
		for band in self.bands.keys():
			mask = self.get_band_mask(freqs, band).to(x.device)
			X_band = X * mask.unsqueeze(0).unsqueeze(0)
			band_features[band] = X_band
			power = torch.sum(torch.abs(X_band).pow(2), dim=-1)
			band_powers.append(power)
		band_powers = torch.stack(band_powers, dim=-1)

		channel_feat = band_powers.mean(dim=-1)
		channel_feat = channel_feat.unsqueeze(1)
		channel_feat = self.channel_wise_conv(channel_feat)

		channel_weights = self.sigmoid(channel_feat)
		channel_weights = channel_weights.squeeze(1).unsqueeze(-1)

		X_combined = torch.zeros_like(X, dtype=torch.complex64)
		for band in self.bands.keys():
			channel_weights_complex = channel_weights.to(dtype=torch.complex64)
			X_combined += band_features[band] * channel_weights_complex

		output = torch.fft.irfft(X_combined, n=self.seq_length, dim=-1)
		output = self.norm(output)

		alpha = torch.sigmoid(self.alpha)
		output = alpha * output + (1 - alpha) * identity

		extracted_features = {
			'band_features': band_features,
			'band_powers': band_powers,
			'channel_weights': channel_weights,
		}

		return output, extracted_features


class RiemannianMMDAlignment(nn.Module):
	def __init__(self, feature_dim, kernel_mul=2.0, kernel_num=5):
		super().__init__()
		self.feature_dim = feature_dim
		self.kernel_mul = kernel_mul
		self.kernel_num = kernel_num

		self.spd_transform = SPDTransform()
		self.spd_vectorizer = SPDVectorize(in_size=feature_dim)

	def _compute_mmd(self, source, target):
		n_s = source.size(0)
		n_t = target.size(0)
		total = torch.cat([source, target], dim=0)
		total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), -1)
		total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), -1)

		L2_distance = ((total0 - total1) ** 2).sum(2)

		bandwidth = torch.sum(L2_distance.data) / ((n_s + n_t) ** 2 - (n_s + n_t))
		bandwidth /= self.kernel_mul ** (self.kernel_num // 2)
		bandwidth_list = [bandwidth * (self.kernel_mul**i) for i in range(self.kernel_num)]

		kernel_val = [torch.exp(-L2_distance / bw) for bw in bandwidth_list]
		kernels = sum(kernel_val)

		XX = kernels[:n_s, :n_s]
		YY = kernels[n_s:, n_s:]
		XY = kernels[:n_s, n_s:]

		mmd_loss = torch.mean(XX) + torch.mean(YY) - 2 * torch.mean(XY)

		return mmd_loss

	def forward(self, source_spd, target_spd):
		source_feat = self.spd_vectorizer(self.spd_transform(source_spd))
		target_feat = self.spd_vectorizer(self.spd_transform(target_spd))

		mmd_loss = self._compute_mmd(source_feat, target_feat)

		return source_feat, target_feat, mmd_loss


class BARNDA(nn.Module):
	def __init__(
		self,
		num_channels=22,
		num_classes=4,
		time_points=1000,
		kernel_size=45,
		depth_multiplier=9,
		filter_dim=60,
	):
		super().__init__()
		self.num_channels = num_channels
		self.num_classes = num_classes
		self.time_points = time_points
		self.kernel_size = kernel_size
		self.depth_multiplier = depth_multiplier
		self.filter_dim = filter_dim

		self.temporal_spatial_block = self._build_temporal_spatial_block()

		self.band_aware_module = BandAwareModule(
			num_channels=self.filter_dim, seq_length=self.time_points
		)

		kernels = [3, 5, 7]
		self.multi_scale = nn.ModuleList(
			[
				Conv1dWithConstraint(
					in_channels=self.filter_dim,
					out_channels=self.filter_dim,
					kernel_size=kernel,
					padding='same',
					groups=self.filter_dim,
				)
				for kernel in kernels
			]
		)
		self.fuse = nn.Sequential(
			nn.LayerNorm(normalized_shape=self.time_points),
			Conv1dWithConstraint(
				in_channels=self.filter_dim * len(kernels),
				out_channels=self.filter_dim,
				kernel_size=1,
				padding='same',
			),
		)

		self.gram_matrix = CenteredGramMatrix()
		self.alignment = RiemannianMMDAlignment(feature_dim=filter_dim)

		self.classifier_head = self._build_classifier_head()

		self.apply(self._initialize_parameters)

	def _build_temporal_spatial_block(self):
		return nn.Sequential(
			LightweightConv1d(
				in_channels=self.num_channels,
				kernel_size=self.kernel_size,
				depth_multiplier=self.depth_multiplier,
				padding='same',
			),
			Conv1dWithConstraint(
				in_channels=self.num_channels * self.depth_multiplier,
				out_channels=self.filter_dim,
				kernel_size=1,
				padding='same',
			),
		)

	def _build_classifier_head(self):
		return nn.Sequential(
			nn.Linear(self.filter_dim * (self.filter_dim + 1) // 2, self.num_classes),
		)

	@staticmethod
	def _initialize_parameters(layer):
		if isinstance(layer, nn.Conv1d):
			nn.init.kaiming_uniform_(layer.weight, mode='fan_in', nonlinearity='relu')

	def forward(self, x_source, x_target=None):
		if x_source.dim() == 4:
			x_source = x_source.squeeze(1)
		if x_target is not None and x_target.dim() == 4:
			x_target = x_target.squeeze(1)

		x_s = self.temporal_spatial_block(x_source)
		x_s, _ = self.band_aware_module(x_s)
		x_s = self.fuse(torch.cat([conv(x_s) for conv in self.multi_scale], dim=1))
		gram_s = self.gram_matrix(x_s)

		if x_target is not None:
			x_t = self.temporal_spatial_block(x_target)
			x_t, _ = self.band_aware_module(x_t)
			x_t = self.fuse(torch.cat([conv(x_t) for conv in self.multi_scale], dim=1))
			gram_t = self.gram_matrix(x_t)
		else:
			gram_t = None

		if x_target is not None:
			source_feat, target_feat, mmd_loss = self.alignment(gram_s, gram_t)
			logits = self.classifier_head(source_feat)
			return logits, mmd_loss
		else:
			source_feat = self.alignment.spd_vectorizer(self.alignment.spd_transform(gram_s))
			logits = self.classifier_head(source_feat)
			return logits