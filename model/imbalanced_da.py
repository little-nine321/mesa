import copy

import cvxpy as cp
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATv2Conv, SAGEConv
from torch_geometric.utils import dropout_edge, mask_feature

from .metrics import eval_macro_f1_per_class, eval_micro_f1, eval_roc_auc_ovo
from .mmd import MMD_classwise_global, MMD_weighted_source_global

EPS = 1e-12


# ======================== Encoders ========================

class GraphSAGEEncoder(nn.Module):
    def __init__(self, in_dim, hid_dim, num_layers=2, dropout=0.1, act=F.relu):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        self.act = act
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(SAGEConv(in_dim if i == 0 else hid_dim, hid_dim))

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < self.num_layers - 1:
                x = self.act(x)
                x = self.dropout(x)
        return x


class GATEncoder(nn.Module):
    def __init__(self, in_dim, hid_dim, num_layers=2, heads=1, dropout=0.1, act=F.elu):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        self.act = act
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(GATv2Conv(in_dim if i == 0 else hid_dim,
                                         hid_dim // heads, heads=heads, dropout=dropout))

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < self.num_layers - 1:
                x = self.act(x)
                x = self.dropout(x)
        return x


class MLPEncoder(nn.Module):
    def __init__(self, in_dim, hid_dim, num_layers=2, dropout=0.1, act=F.relu):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        self.act = act
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(nn.Linear(in_dim if i == 0 else hid_dim, hid_dim))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < self.num_layers - 1:
                x = self.act(x)
                x = self.dropout(x)
        return x


# ======================== Expert Head ========================

class Expert(nn.Module):
    def __init__(self, feature_dim, class_num, hid_dim=128, dropout=0.1, act=F.relu):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.act = act
        self.layer1 = nn.Linear(feature_dim, hid_dim)
        self.layer2 = nn.Linear(hid_dim, class_num)

    def forward(self, emb):
        h = self.act(self.layer1(emb))
        return self.layer2(self.dropout(h))


# ======================== ImbalancedDA ========================

class ImbalancedDA:
    """
    Imbalanced Graph Domain Adaptation with Multi-Expert MoE,
    EMA Teacher, Consistency Learning, Label Reweighting,
    Weighted MMD, Class-wise MMD, and Learnable Gate Aggregation.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        num_classes,
        dropout=0.,
        encoder_type='gat',
        num_layers=2,
        weight_decay=0.,
        act=F.relu,
        lr=1e-3,
        epochs=800,
        device='cuda:0',
        pseudo_threshold=0.8,
        source_end=300,
        dropout_edge_rate=0.4,
        mask_feat_rate=0.4,
        source_kl_start=300,
        target_kl_start=300,
        source_kl_weight=0.2,
        target_kl_weight=0.2,
        lw_type="pseudo",
        lw_start=300,
        lw_freq=1,
        ma=0.0,
        lw_lambda=0.005,
        wmmd=True,
        wmmd_start=300,
        wmmd_weight=0.3,
        mmd_classwise=True,
        mmd_classwise_start=300,
        mmd_classwise_weight=0.3,
        moe_lambda=3.0,
        gate_start=250,
        gate_lr=0.001,
        gate_entropy_weight=0.3,
        gate_marginal_weight=0.3,
        gate_mask_start=9999,
        gate_logits_init=None,
    ):
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.act = act
        self.lr = lr
        self.epochs = epochs
        self.device = torch.device(device) if isinstance(device, str) else device
        self.encoder_type = encoder_type

        self.pseudo_threshold = pseudo_threshold
        self.source_end = source_end
        self.teacher_momentum = 0.99

        self.dropout_edge_rate = dropout_edge_rate
        self.mask_feat_rate = mask_feat_rate

        self.source_kl_start = source_kl_start
        self.target_kl_start = target_kl_start
        self.source_kl_weight = source_kl_weight
        self.target_kl_weight = target_kl_weight

        self.lw_type = lw_type
        self.lw_start = lw_start
        self.lw_freq = lw_freq
        self.ma = ma
        self.lw_lambda = lw_lambda

        self.wmmd = wmmd
        self.wmmd_start = wmmd_start
        self.wmmd_weight = wmmd_weight

        self.mmd_classwise = mmd_classwise
        self.mmd_classwise_start = mmd_classwise_start
        self.mmd_classwise_weight = mmd_classwise_weight

        self.moe_lambda = moe_lambda

        self.gate_start = gate_start
        self.gate_lr = gate_lr
        self.gate_entropy_weight = gate_entropy_weight
        self.gate_marginal_weight = gate_marginal_weight
        self.gate_mask_start = gate_mask_start
        self.gate_logits_init = gate_logits_init

        # Build encoder
        self.encoder = self._build_encoder()

        # Multi-expert heads
        self.expert1 = Expert(hid_dim, num_classes, hid_dim, dropout, act).to(self.device)
        self.expert2 = Expert(hid_dim, num_classes, hid_dim, dropout, act).to(self.device)
        self.expert3 = Expert(hid_dim, num_classes, hid_dim, dropout, act).to(self.device)

        # EMA teacher (frozen copy of student)
        self.teacher_encoder = copy.deepcopy(self.encoder).to(self.device)
        self.teacher_expert1 = copy.deepcopy(self.expert1).to(self.device)
        self.teacher_expert2 = copy.deepcopy(self.expert2).to(self.device)
        self.teacher_expert3 = copy.deepcopy(self.expert3).to(self.device)
        self._freeze_teacher()
        self.teacher_initialized = False

        # Learnable gate logits
        if self.gate_logits_init is not None:
            _init = torch.tensor(self.gate_logits_init, dtype=torch.float32, device=self.device)
        else:
            _init = torch.zeros(3, device=self.device)
        self.gate_logits = nn.Parameter(_init)

    # -------------------- Builder helpers --------------------

    def _build_encoder(self):
        if self.encoder_type == 'graphsage':
            return GraphSAGEEncoder(self.in_dim, self.hid_dim, self.num_layers,
                                    self.dropout, self.act).to(self.device)
        elif self.encoder_type == 'gat':
            return GATEncoder(self.in_dim, self.hid_dim, self.num_layers,
                              heads=2, dropout=self.dropout, act=self.act).to(self.device)
        elif self.encoder_type == 'mlp':
            return MLPEncoder(self.in_dim, self.hid_dim, self.num_layers,
                              self.dropout, self.act).to(self.device)
        else:
            raise ValueError(f"Unknown encoder type: {self.encoder_type}")

    # -------------------- Teacher EMA --------------------

    def _freeze_teacher(self):
        for m in (self.teacher_encoder, self.teacher_expert1,
                  self.teacher_expert2, self.teacher_expert3):
            for p in m.parameters():
                p.requires_grad = False
            m.eval()

    def _copy_student_to_teacher(self):
        self.teacher_encoder.load_state_dict(self.encoder.state_dict())
        self.teacher_expert1.load_state_dict(self.expert1.state_dict())
        self.teacher_expert2.load_state_dict(self.expert2.state_dict())
        self.teacher_expert3.load_state_dict(self.expert3.state_dict())
        self._freeze_teacher()

    def _update_teacher(self):
        if not self.teacher_initialized:
            return
        mu = self.teacher_momentum
        with torch.no_grad():
            for t_mod, s_mod in zip(
                [self.teacher_encoder, self.teacher_expert1, self.teacher_expert2, self.teacher_expert3],
                [self.encoder, self.expert1, self.expert2, self.expert3],
            ):
                for tp, sp in zip(t_mod.parameters(), s_mod.parameters()):
                    tp.data.mul_(mu).add_(sp.data, alpha=1 - mu)
                for tb, sb in zip(t_mod.buffers(), s_mod.buffers()):
                    tb.data.copy_(sb.data)
        self._freeze_teacher()

    # -------------------- Forward helpers --------------------

    def encode(self, data, aug=False, use_teacher=False):
        encoder = self.teacher_encoder if use_teacher else self.encoder
        if aug:
            return encoder(data.x2, data.edge_index2) if self.encoder_type != 'mlp' else encoder(data.x2)
        else:
            return encoder(data.x, data.edge_index) if self.encoder_type != 'mlp' else encoder(data.x)

    def _compute_gate_logits(self, z1, z2, z3):
        gate_w = F.softmax(self.gate_logits, dim=0)
        return gate_w[0] * z1 + gate_w[1] * z2 + gate_w[2] * z3

    def cls(self, emb, prior, inverse_prior, adjust=True, use_teacher=False):
        experts = ([self.teacher_expert1, self.teacher_expert2, self.teacher_expert3]
                   if use_teacher else [self.expert1, self.expert2, self.expert3])

        logits = [e(emb) for e in experts]

        if not adjust:
            return *logits, (logits[0] + logits[1] + logits[2]) / 3.0

        adj = [
            logits[0],
            logits[1] + torch.log(prior + EPS),
            logits[2] + torch.log(prior + EPS) - self.moe_lambda * torch.log(inverse_prior + EPS),
        ]
        return *adj, (adj[0] + adj[1] + adj[2]) / 3.0

    def data_augment(self, data, drop_edge_rate=0.2, mask_feat_rate=0.2):
        if drop_edge_rate > 0:
            ei, _ = dropout_edge(data.edge_index, p=drop_edge_rate, force_undirected=True)
            data.edge_index2 = ei.to(self.device)
        else:
            data.edge_index2 = data.edge_index
        if mask_feat_rate > 0:
            x, _ = mask_feature(data.x, p=mask_feat_rate)
            data.x2 = x.to(self.device)
        else:
            data.x2 = data.x
        return data

    # -------------------- Consistency loss --------------------

    def _consistency_loss(self, student_aug_list, teacher_list, mask):
        if mask.sum() == 0:
            return torch.tensor(0.0, device=self.device)
        kl = torch.nn.KLDivLoss(reduction='batchmean')
        loss = sum(
            kl(F.log_softmax(sa[mask], dim=1), F.softmax(tl[mask].detach(), dim=1))
            for sa, tl in zip(student_aug_list, teacher_list)
        )
        return loss

    # -------------------- Reference outputs --------------------

    def _get_reference_outputs(self, source_data, target_data, prior, inverse_prior,
                               source_features, target_features,
                               s_logits, t_logits, target_softmax):
        if self.teacher_initialized:
            with torch.no_grad():
                sf_t = self.encode(source_data, use_teacher=True)
                tf_t = self.encode(target_data, use_teacher=True)

                sr1 = self.teacher_expert1(sf_t)
                sr2_raw = self.teacher_expert2(sf_t)
                sr3_raw = self.teacher_expert3(sf_t)
                s_ref_logits = sr2_raw  # for label weight estimation

                sr1_adj = sr1
                sr2_adj = sr2_raw + torch.log(prior + EPS)
                sr3_adj = sr3_raw + torch.log(prior + EPS) - self.moe_lambda * torch.log(inverse_prior + EPS)

                tr1 = self.teacher_expert1(tf_t)
                tr2 = self.teacher_expert2(tf_t)
                tr3 = self.teacher_expert3(tf_t)
                t_ref_logits = self._compute_gate_logits(tr1, tr2, tr3)
                t_ref_softmax = F.softmax(t_ref_logits, dim=1)

            return (sr1_adj, sr2_adj, sr3_adj, s_ref_logits,
                    tr1, tr2, tr3, t_ref_logits, t_ref_softmax,
                    sf_t, tf_t)
        else:
            t_ref_logits = (t_logits[0] + t_logits[1] + t_logits[2]) / 3.0
            return (s_logits[0], s_logits[1], s_logits[2], None,
                    t_logits[0], t_logits[1], t_logits[2], t_ref_logits, target_softmax,
                    source_features, target_features)

    # -------------------- Confidence masks --------------------

    def _compute_masks(self, source_data, sr1, sr2, sr3, tr1, tr2, tr3, epoch):
        source_mask = (
            (sr1.argmax(1) == source_data.y) &
            (sr2.argmax(1) == source_data.y) &
            (sr3.argmax(1) == source_data.y)
        )

        if epoch >= self.gate_mask_start and self.teacher_initialized:
            with torch.no_grad():
                gate_logits = self._compute_gate_logits(tr1, tr2, tr3)
            gate_conf = F.softmax(gate_logits, dim=1).max(dim=1)[0]
            target_mask = gate_conf > self.pseudo_threshold
        else:
            c1 = F.softmax(tr1, dim=1).max(1)[0]
            c2 = F.softmax(tr2, dim=1).max(1)[0]
            c3 = F.softmax(tr3, dim=1).max(1)[0]
            same = (tr1.argmax(1) == tr2.argmax(1)) & (tr2.argmax(1) == tr3.argmax(1))
            target_mask = (c1 > self.pseudo_threshold) & (c2 > self.pseudo_threshold) & \
                          (c3 > self.pseudo_threshold) & same

        return source_mask, target_mask

    # -------------------- Label reweighting --------------------

    def calc_true_lw(self, src, tgt):
        oh_s = F.one_hot(src.y, num_classes=self.num_classes).float()
        oh_t = F.one_hot(tgt.y, num_classes=self.num_classes).float()
        dist_s = oh_s.sum(0) / src.x.shape[0]
        dist_t = oh_t.sum(0) / tgt.x.shape[0]
        src.true_lw = (dist_t / dist_s.clamp_min(EPS)).detach()
        src.lw = torch.ones_like(src.true_lw)

    def update_lw(self, src, tgt, pred_src, pred_tgt):
        yhat_tgt = F.softmax(pred_tgt, dim=1).mean(0)
        y_src_oh = F.one_hot(src.y, num_classes=self.num_classes).float().to(self.device)
        y_src = y_src_oh.mean(0)
        y_src_pred = F.softmax(pred_src, dim=1)
        cov = (y_src_pred.T @ y_src_oh) / src.x.shape[0]
        return self._solve_lw(y_src, yhat_tgt, cov, self.lw_lambda)

    def _solve_lw(self, y_src, y_hat_tgt, cov, lam):
        y_src = y_src.cpu().detach().numpy().astype(np.double)
        y_hat_tgt = y_hat_tgt.cpu().detach().numpy().astype(np.double)
        cov = cov.cpu().detach().numpy().astype(np.double)

        x0 = np.ones(cov.shape[1])
        x = cp.Variable(cov.shape[1])
        objective = cp.Minimize(cp.norm(cov @ x - y_hat_tgt, 2) ** 2 + lam * cp.norm(x - x0, 2) ** 2)
        constraints = [y_src @ x == 1, 0 <= x]
        cp.Problem(objective, constraints).solve(solver=cp.SCS)

        if x.value is None:
            return np.ones(cov.shape[1], dtype=np.float64)
        val = np.maximum(np.asarray(x.value, dtype=np.float64).reshape(-1), 0.0)
        return val if np.isfinite(val).all() else np.ones(cov.shape[1], dtype=np.float64)

    # -------------------- Evaluation --------------------

    def _evaluate(self, target_data, prior, inverse_prior):
        self.encoder.eval()
        self.expert1.eval()
        self.expert2.eval()
        self.expert3.eval()

        with torch.no_grad():
            feat = self.encode(target_data)
            l1, l2, l3, _ = self.cls(feat, prior, inverse_prior, adjust=False)
            if self.teacher_initialized:
                logits = self._compute_gate_logits(l1, l2, l3)
            else:
                logits = (l1 + l2 + l3) / 3.0
            preds = logits.argmax(dim=1)

            micro = eval_micro_f1(target_data.y, preds)
            macro, macro_pc = eval_macro_f1_per_class(target_data.y, preds)
            auc = eval_roc_auc_ovo(target_data.y, logits)

        return micro, macro, macro_pc, auc

    # -------------------- Main training loop --------------------

    def fit(self, source_data, target_data):
        """
        Train the model and return best metrics.

        Returns
        -------
        dict with keys: best_micro_f1, best_macro_f1, best_auc_roc,
                        last_micro_f1, last_macro_f1, last_auc_roc,
                        and their corresponding epochs.
        """
        _, src_counts = torch.unique(source_data.y, return_counts=True)
        src_counts = src_counts.float().to(self.device)

        prior = src_counts / src_counts.sum()
        value, idx0 = torch.sort(prior)
        _, idx1 = torch.sort(idx0)
        inverse_prior = value.index_select(0, prior.shape[0] - 1 - idx1)

        best = {'micro_f1': 0, 'micro_ep': 0, 'macro_f1': 0, 'macro_ep': 0, 'auc': 0, 'auc_ep': 0}

        optimizer = torch.optim.Adam([
            {'params': self.encoder.parameters()},
            {'params': self.expert1.parameters()},
            {'params': self.expert2.parameters()},
            {'params': self.expert3.parameters()},
        ], lr=self.lr, weight_decay=self.weight_decay)
        gate_optimizer = torch.optim.Adam([self.gate_logits], lr=self.gate_lr)

        self.calc_true_lw(source_data, target_data)

        for epoch in range(self.epochs):
            total_loss = torch.tensor(0.0, device=self.device)

            self.encoder.train()
            self.expert1.train()
            self.expert2.train()
            self.expert3.train()

            # Forward pass (original)
            src_feat = self.encode(source_data)
            tgt_feat = self.encode(target_data)

            # Augmentation
            self.data_augment(source_data, self.dropout_edge_rate, self.mask_feat_rate)
            self.data_augment(target_data, self.dropout_edge_rate, self.mask_feat_rate)
            src_feat_aug = self.encode(source_data, aug=True)
            tgt_feat_aug = self.encode(target_data, aug=True)

            # Expert logits
            sl1, sl2, sl3, sl_agg = self.cls(src_feat, prior, inverse_prior)
            tl1, tl2, tl3, tl_agg = self.cls(tgt_feat, prior, inverse_prior, adjust=False)
            sl1a, sl2a, sl3a, _ = self.cls(src_feat_aug, prior, inverse_prior)
            tl1a, tl2a, tl3a, _ = self.cls(tgt_feat_aug, prior, inverse_prior, adjust=False)

            tgt_softmax = F.softmax(tl_agg, dim=1)

            # Teacher init
            if not self.teacher_initialized and epoch >= self.source_end:
                self._copy_student_to_teacher()
                self.teacher_initialized = True

            # Reference outputs
            (sr1, sr2, sr3, s_ref_logits,
             tr1, tr2, tr3, t_ref_logits, t_ref_softmax,
             s_ref_feat, t_ref_feat) = self._get_reference_outputs(
                source_data, target_data, prior, inverse_prior,
                src_feat, tgt_feat, (sl1, sl2, sl3), (tl1, tl2, tl3), tgt_softmax)

            t_ref_pred = t_ref_logits.argmax(dim=1)
            src_mask, tgt_mask = self._compute_masks(source_data, sr1, sr2, sr3, tr1, tr2, tr3, epoch)

            # Cross-entropy loss
            CE = torch.nn.CrossEntropyLoss(reduction="mean")
            ce_loss = CE(sl1, source_data.y) + CE(sl2, source_data.y) + CE(sl3, source_data.y)
            total_loss = total_loss + ce_loss

            # Consistency loss (KL divergence)
            kl_loss = torch.tensor(0.0, device=self.device)
            if epoch >= self.source_end and epoch >= self.source_kl_start:
                kl_loss = kl_loss + self.source_kl_weight * self._consistency_loss(
                    [sl1a, sl2a, sl3a], [sr1, sr2, sr3], src_mask)
            if epoch >= self.source_end and epoch >= self.target_kl_start:
                kl_loss = kl_loss + self.target_kl_weight * self._consistency_loss(
                    [tl1a, tl2a, tl3a], [tr1, tr2, tr3], tgt_mask)
            total_loss = total_loss + kl_loss

            # Label weight update
            if epoch >= self.source_end and epoch >= self.lw_start and (epoch - self.lw_start) % self.lw_freq == 0:
                if self.lw_type == "true":
                    source_data.lw = source_data.true_lw
                else:
                    with torch.no_grad():
                        new_lw = torch.as_tensor(
                            self.update_lw(source_data, target_data, s_ref_logits, t_ref_logits),
                            dtype=torch.float32, device=self.device
                        ).clamp_min(EPS)
                    source_data.lw = new_lw if epoch == self.lw_start else \
                        self.ma * source_data.lw + (1 - self.ma) * new_lw

            # Weighted MMD
            if self.wmmd and epoch >= self.source_end and epoch >= self.wmmd_start and self.wmmd_weight > 0:
                total_loss = total_loss + self.wmmd_weight * MMD_weighted_source_global(
                    src_feat, tgt_feat, source_data.y, source_data.lw)

            # Class-wise MMD
            if self.mmd_classwise and epoch >= self.source_end and epoch >= self.mmd_classwise_start and self.mmd_classwise_weight > 0:
                total_loss = total_loss + self.mmd_classwise_weight * MMD_classwise_global(
                    src_feat, tgt_feat, source_data.y, t_ref_softmax, tgt_mask)

            # Gate training (detached from experts)
            if epoch >= self.gate_start:
                z_det = [tl1.detach(), tl2.detach(), tl3.detach()]
                gate_w = F.softmax(self.gate_logits, dim=0)
                z_gate = gate_w[0] * z_det[0] + gate_w[1] * z_det[1] + gate_w[2] * z_det[2]
                p_gate = F.softmax(z_gate, dim=1)
                ent = -(p_gate * torch.log(p_gate + EPS)).sum(1).mean()
                mean_p = p_gate.mean(0)
                marginal_ent = -(mean_p * torch.log(mean_p + EPS)).sum()
                gate_loss = self.gate_entropy_weight * ent - self.gate_marginal_weight * marginal_ent
                gate_optimizer.zero_grad()
                gate_loss.backward()
                gate_optimizer.step()

            # Backward
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            if epoch >= self.source_end:
                self._update_teacher()

            # Evaluate
            micro, macro, macro_pc, auc = self._evaluate(target_data, prior, inverse_prior)

            if micro > best['micro_f1']:
                best['micro_f1'], best['micro_ep'] = micro, epoch
            if macro > best['macro_f1']:
                best['macro_f1'], best['macro_ep'] = macro, epoch
            if auc > best['auc']:
                best['auc'], best['auc_ep'] = auc, epoch

            if epoch % 50 == 0 or epoch == self.epochs - 1:
                print(f"Epoch {epoch:03d} | Loss {total_loss.item():.4f} | "
                      f"Micro-F1 {micro:.4f} | Macro-F1 {macro:.4f} | AUC {auc:.4f}")

        return {
            'best_micro_f1': best['micro_f1'], 'best_micro_epoch': best['micro_ep'],
            'best_macro_f1': best['macro_f1'], 'best_macro_epoch': best['macro_ep'],
            'best_auc_roc': best['auc'], 'best_auc_epoch': best['auc_ep'],
            'last_micro_f1': micro, 'last_macro_f1': macro, 'last_auc_roc': auc,
        }
