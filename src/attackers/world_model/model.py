"""15-host Vector prototype reusing CyberWorld RSSM and reward/continue heads."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from torch.nn import functional as F
from models.rssm import RSSM, RSSMConfig
from models.heads import RewardHead, ContinueHead


@dataclass(frozen=True)
class RedModelConfig:
    observation_dim: int
    action_dim: int
    embed_dim: int = 32
    deter_dim: int = 32
    groups: int = 4
    classes: int = 4
    hidden: int = 48
    prior_prediction_weight: float = 0.0
    escalation_reward: bool = False
    action_event_model: bool = False
    imagination_horizon: int = 1
    discovery_threshold: float = .5
    movement_threshold: float = .95
    multistep_transition_weight: float = 0.0
    multistep_transition_horizon: int = 5
    use_swept_discovery: bool = False
    swept_discovery_min_probability: float = 0.0

    def __post_init__(self):
        if (not math.isfinite(self.prior_prediction_weight)
                or self.prior_prediction_weight < 0):
            raise ValueError('prior_prediction_weight must be finite and non-negative')
        if not 1 <= self.imagination_horizon <= 15:
            raise ValueError('imagination_horizon must be between 1 and 15')
        if not 0 <= self.discovery_threshold <= 1 or not 0 <= self.movement_threshold <= 1:
            raise ValueError('transition thresholds must be probabilities')
        if (not math.isfinite(self.multistep_transition_weight)
                or self.multistep_transition_weight < 0
                or not 2 <= self.multistep_transition_horizon <= 15):
            raise ValueError('invalid multistep transition objective')
        if self.multistep_transition_weight > 0 and self.imagination_horizon == 1:
            raise ValueError('multistep transition objective requires legal heads')
        if not 0 <= self.swept_discovery_min_probability <= 1:
            raise ValueError('invalid swept-discovery probability threshold')


def tensor_batch(batch):
    return {k: torch.as_tensor(v) for k, v in batch.items()}


def masked_mean(elements, mask):
    mask = mask.to(elements.dtype)
    return (elements * mask).sum() / mask.sum().clamp_min(1)


class BinaryEscalationHead(nn.Module):
    """Predict the first-escalation event probability from a latent state."""

    def __init__(self, feat_dim: int, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, feat):
        return self.net(feat).squeeze(-1).sigmoid()

    def loss(self, feat, target, *, valid=None, **_):
        logits = self.net(feat).squeeze(-1)
        target = target.reshape(-1).float()
        if not torch.isin(target, torch.tensor([0., 1.], device=target.device)).all():
            raise ValueError('binary escalation reward must be 0 or 1')
        mask = torch.ones_like(target, dtype=torch.bool) if valid is None else valid.bool().reshape(-1)
        if not mask.any():
            return logits.sum() * 0
        positives = ((target > 0) & mask).sum()
        negatives = ((target == 0) & mask).sum()
        pos_weight = (negatives / positives.clamp_min(1)).clamp(max=100).to(logits.dtype)
        element = F.binary_cross_entropy_with_logits(logits, target, reduction='none',
                                                     pos_weight=pos_weight)
        return masked_mean(element, mask)


class ActionEventHead(nn.Module):
    """Predict first-escalation reward from a current latent and Red action ID."""

    def __init__(self, feat_dim: int, action_dim: int, hidden: int = 48):
        super().__init__()
        self.action_dim = action_dim
        self.kind = nn.Embedding(7, 8)
        self.host_slot = nn.Embedding((action_dim + 5) // 6 + 1, 8)
        self.net = nn.Sequential(nn.Linear(feat_dim + 16, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))

    def logits(self, feat, action_ids):
        action_ids = action_ids.long().reshape(-1)
        if ((action_ids < 0) | (action_ids >= self.action_dim)).any():
            raise ValueError('action ID outside Red vocabulary')
        kind = torch.where(action_ids == self.action_dim - 1, 6, action_ids % 6)
        host = action_ids // 6
        return self.net(torch.cat((feat, self.kind(kind), self.host_slot(host)), -1)).squeeze(-1)

    def forward(self, feat, action_ids):
        return self.logits(feat, action_ids).sigmoid()

    def loss(self, feat, action_ids, target, *, valid):
        logits = self.logits(feat, action_ids)
        target = target.float().reshape(-1)
        mask = valid.bool().reshape(-1)
        if not mask.any():
            return logits.sum() * 0
        positives = ((target > 0) & mask).sum()
        negatives = ((target == 0) & mask).sum()
        weight = (negatives / positives.clamp_min(1)).clamp(max=100).to(logits.dtype)
        element = F.binary_cross_entropy_with_logits(logits, target,
                                                     reduction='none', pos_weight=weight)
        return masked_mean(element, mask)


class StructuredLegalHead(nn.Module):
    """Predict per-host action availability under CyberWheel's six-action layout."""

    def __init__(self, feat_dim: int, action_dim: int, hidden: int):
        super().__init__()
        if action_dim < 7:
            raise ValueError('structured Red mask requires six actions and no-op')
        self.action_dim = action_dim
        self.slots = (action_dim - 1) // 6
        self.net = nn.Sequential(nn.Linear(feat_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, self.slots * 3))

    def logits(self, feat):
        return self.net(feat).reshape(-1, self.slots, 3)

    def labels(self, masks):
        blocks = masks.bool()[:, :self.slots * 6].reshape(-1, self.slots, 6)
        absent = ~blocks.any(-1)
        remote = blocks[:, :, :4].all(-1) & ~blocks[:, :, 4:].any(-1)
        current = blocks.all(-1)
        if not (absent | remote | current).all():
            raise ValueError('native Red mask does not follow six-action host layout')
        return current.long() * 2 + remote.long()

    def loss(self, feat, masks, *, valid):
        labels = self.labels(masks)
        elements = F.cross_entropy(self.logits(feat).transpose(1, 2), labels,
                                   reduction='none', weight=torch.tensor(
                                       [1., 8., 16.], device=feat.device))
        return masked_mean(elements, valid.bool().reshape(-1, 1).expand_as(elements))

    def predict(self, feat, previous_mask, action=None, *,
                discovery_count=None, movement_probability=None,
                movement_threshold=.95):
        """Constrain mask changes by the Red action that led to this state."""
        if previous_mask.shape != (feat.shape[0], self.action_dim):
            raise ValueError('previous legal mask shape mismatch')
        probs = self.logits(feat).softmax(-1)
        prior_blocks = previous_mask[:, :self.slots * 6].reshape(-1, self.slots, 6)
        if action is None:
            pingsweep = torch.zeros(feat.shape[0], dtype=torch.bool, device=feat.device)
            lateral = torch.zeros_like(pingsweep)
            target_slot = torch.zeros(feat.shape[0], dtype=torch.long, device=feat.device)
        else:
            action_id = (action.argmax(-1) if action.ndim == 2 else action.long().reshape(-1))
            if action_id.shape[0] != feat.shape[0]:
                raise ValueError('action batch mismatch')
            pingsweep = (action_id != self.action_dim - 1) & (action_id % 6 == 0)
            lateral = (action_id != self.action_dim - 1) & (action_id % 6 == 3)
            target_slot = (action_id // 6).clamp(max=self.slots - 1)
        # A false legal action can make an imagined trajectory impossible in
        # CyberWheel. Calibration on held-out Red transitions showed .99 was
        # too permissive after longer training; keep the observed mask until
        # evidence is overwhelming.
        present = prior_blocks[:, :, :4].all(-1)
        if discovery_count is not None:
            if discovery_count.shape != (feat.shape[0],):
                raise ValueError('discovery count shape mismatch')
            rank = torch.arange(self.slots, device=feat.device)[None, :]
            next_slots = (rank >= present.sum(-1, keepdim=True)) & (
                rank < present.sum(-1, keepdim=True) + discovery_count[:, None])
            present = present | (pingsweep[:, None] & next_slots)
        else:
            present = present | (pingsweep[:, None] & (probs[:, :, 1:].sum(-1) >= .999))
        target = F.one_hot(target_slot, self.slots).bool()
        old_current = prior_blocks[:, :, 4:].all(-1)
        if movement_probability is not None:
            if movement_probability.shape != (feat.shape[0],):
                raise ValueError('movement probability shape mismatch')
            move = lateral & (movement_probability >= movement_threshold)
            # A failed lateral action leaves Red on its previous host. The
            # simulator does not clear the current-host bit on failure.
            current = torch.where(move[:, None], target, old_current)
        else:
            move = lateral & (target & (probs[:, :, 2] >= .999)).any(-1)
            current = torch.where(move[:, None], target, old_current)
        current = present & current
        blocks = torch.cat((present.unsqueeze(-1).expand(-1, -1, 4),
                            current.unsqueeze(-1).expand(-1, -1, 2)), -1)
        result = torch.zeros_like(previous_mask, dtype=torch.bool)
        result[:, :self.slots * 6] = blocks.reshape(-1, self.slots * 6)
        result[:, -1] = True
        return result


class ActionTransitionHead(nn.Module):
    """Predict discovered-host count and lateral-movement success."""

    def __init__(self, feat_dim: int, action_dim: int, hidden: int):
        super().__init__()
        self.action_dim = action_dim
        self.net = nn.Sequential(nn.Linear(feat_dim + action_dim, hidden), nn.SiLU())
        self.discover = nn.Linear(hidden, 16)
        self.move = nn.Linear(hidden, 1)

    def forward(self, feat, action):
        joint = self.net(torch.cat((feat, action.float()), -1))
        return self.discover(joint), self.move(joint).squeeze(-1)

    @staticmethod
    def progress_from_values(values, action_dim):
        """Red-visible swept, scanned and discovered bits, padded to action slots."""
        hosts = (values.shape[-1] - 1) // 7
        slots = (action_dim - 1) // 6
        if hosts > slots or values.shape[-1] != hosts * 7 + 1:
            raise ValueError('incompatible Red progress layout')
        result = torch.zeros(*values.shape[:-1], slots, 3,
                             dtype=torch.bool, device=values.device)
        result[..., :hosts, :] = values[..., :-1].reshape(
            *values.shape[:-1], hosts, 7)[..., 1:4] > .5
        return result

    @staticmethod
    def advance_progress(count_logits, action, previous_mask, progress, *,
                         min_positive_probability):
        """Apply Red-visible action preconditions to imagined progress."""
        action_dim = previous_mask.shape[-1]
        slots = (action_dim - 1) // 6
        if (progress.shape != (len(action), slots, 3)
                or count_logits.shape != (len(action), 16)):
            raise ValueError('incompatible imagined Red progress')
        action_id = action.argmax(-1) if action.ndim == 2 else action.long().reshape(-1)
        target_slot = (action_id // 6).clamp(max=slots - 1)
        target = F.one_hot(target_slot, slots).bool()
        blocks = previous_mask[:, :slots * 6].reshape(-1, slots, 6).bool()
        present = blocks[:, :, 0].gather(1, target_slot[:, None]).squeeze(1)
        current = blocks[:, :, 4].gather(1, target_slot[:, None]).squeeze(1)
        swept, scanned, discovered = (
            progress[:, :, i].gather(1, target_slot[:, None]).squeeze(1)
            for i in range(3))
        kind = action_id % 6
        real_action = action_id != action_dim - 1
        first_sweep = real_action & (kind == 0) & present & ~swept
        scan = real_action & (kind == 1) & present & swept & ~scanned
        discover = real_action & (kind == 2) & present & swept & scanned & ~discovered
        move = (real_action & (kind == 3) & present & swept & scanned
                & discovered & ~current)
        positive_probability = 1 - count_logits.softmax(-1)[:, 0]
        count = torch.where(
            first_sweep & (positive_probability >= min_positive_probability),
            count_logits[:, 1:].argmax(-1) + 1,
            torch.zeros_like(action_id))
        next_progress = progress.clone()
        for index, update in enumerate((first_sweep, scan, discover)):
            next_progress[:, :, index] |= target & update[:, None]
        return count, move.float(), next_progress

    @staticmethod
    def discovery_from_swept(count_logits, action, swept, *, action_dim,
                             min_positive_probability=0.0):
        """Use Red-visible sweep history to distinguish new from repeated sweeps."""
        action_id = action.argmax(-1) if action.ndim == 2 else action.long().reshape(-1)
        if count_logits.shape != (len(action_id), 16) or swept.shape[0] != len(action_id):
            raise ValueError('incompatible discovery inputs')
        target_slot = (action_id // 6).clamp(max=swept.shape[1] - 1)
        ping = (action_id % 6 == 0) & (action_id != action_dim - 1)
        already_swept = swept.gather(1, target_slot[:, None]).squeeze(1)
        positive_probability = 1 - count_logits.softmax(-1)[:, 0]
        first_sweep = ping & ~already_swept & (
            positive_probability >= min_positive_probability)
        positive_count = count_logits[:, 1:].argmax(-1) + 1
        count = torch.where(first_sweep, positive_count, torch.zeros_like(positive_count))
        next_swept = swept.clone()
        next_swept.scatter_(1, target_slot[:, None],
                            already_swept[:, None] | ping[:, None])
        return count, next_swept

    def loss(self, feat, action, previous_mask, next_mask, *, valid):
        discovery_logits, movement_logits = self(feat, action)
        slots = (self.action_dim - 1) // 6
        old = previous_mask[:, :slots * 6].bool().reshape(-1, slots, 6)
        new = next_mask[:, :slots * 6].bool().reshape(-1, slots, 6)
        added = new[:, :, 0].sum(-1).long() - old[:, :, 0].sum(-1).long()
        if ((added[valid.bool()] < 0).any() or
                (added[valid.bool()] >= 16).any()):
            raise ValueError('unsupported discovered-host count transition')
        added = added.clamp(0, 15)
        action_id = action.argmax(-1)
        ping_valid = valid.bool() & (action_id != self.action_dim - 1) & (action_id % 6 == 0)
        lateral_valid = valid.bool() & (action_id != self.action_dim - 1) & (action_id % 6 == 3)
        count_weight = torch.ones(16, device=feat.device)
        count_weight[1:] = 4.
        count_loss = masked_mean(F.cross_entropy(discovery_logits, added,
                                weight=count_weight, reduction='none'), ping_valid)
        moved = (old[:, :, 4] != new[:, :, 4]).any(-1).float()
        positives = ((moved > 0) & lateral_valid).sum()
        negatives = ((moved == 0) & lateral_valid).sum()
        positive_weight = (negatives / positives.clamp_min(1)).clamp(max=20).to(feat.dtype)
        movement_loss = masked_mean(F.binary_cross_entropy_with_logits(
            movement_logits, moved, reduction='none', pos_weight=positive_weight),
            lateral_valid)
        return count_loss, movement_loss


class RedWorldModel(nn.Module):
    def __init__(self, cfg: RedModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(nn.Linear(2 * cfg.observation_dim, cfg.embed_dim),
                                     nn.LayerNorm(cfg.embed_dim), nn.SiLU())
        self.rssm = RSSM(RSSMConfig(deter_dim=cfg.deter_dim, n_groups=cfg.groups,
                        n_classes=cfg.classes, hidden=cfg.hidden), cfg.action_dim, cfg.embed_dim)
        dim = self.rssm.cfg.feat_dim
        self.observation_head = nn.Linear(dim, cfg.observation_dim)
        self.known_head = nn.Linear(dim, cfg.observation_dim)
        self.reward_head = (BinaryEscalationHead(dim, hidden=cfg.hidden)
                            if cfg.escalation_reward else RewardHead(dim, hidden=cfg.hidden, n_bins=51))
        self.action_event_head = (ActionEventHead(dim, cfg.action_dim, hidden=cfg.hidden)
                                  if cfg.action_event_model else None)
        self.cont_head = ContinueHead(dim, hidden=cfg.hidden)
        self.legal_head = (StructuredLegalHead(dim, cfg.action_dim, cfg.hidden)
                           if cfg.imagination_horizon > 1 else None)
        self.transition_head = (ActionTransitionHead(dim, cfg.action_dim, cfg.hidden)
                                if cfg.imagination_horizon > 1 else None)

    def encode(self, values, known):
        # Explicit allowlist: no reward, terminal labels, masks, or Blue data.
        known = known.bool()
        values = torch.where(known, values.float(), 0.)
        return self.encoder(torch.cat((values, known.float()), -1))

    def observe(self, batch):
        return self.rssm.observe(self.encode(batch['values'], batch['known']), batch['action'].float())

    def prior_prediction_losses(self, batch, prior):
        """Supervise causal one-step forecasts, not the current posterior.

        Labels are used only after prior construction. Past posterior states
        remain in the recurrent graph; no current observation enters prior[t].
        Reset/padding and transitions after an episode boundary are not targets.
        The final terminal/truncated transition itself remains a valid target.
        """
        b, t, fields = batch['values'].shape
        valid = batch['valid'].bool()
        transitions = torch.zeros_like(valid)
        transitions[:, 1:] = valid[:, 1:] & valid[:, :-1]
        ended = batch['terminated'].bool() | batch['truncated'].bool()
        transitions[:, 1:] &= ~(ended.long().cumsum(1)[:, :-1] > 0)
        transitions = transitions.reshape(-1)
        known = batch['known'].bool().reshape(-1, fields)
        target = batch['values'].float().reshape(-1, fields)
        observation = masked_mean(F.smooth_l1_loss(
            self.observation_head(prior.feat), target, reduction='none'),
            known & transitions[:, None])
        known_loss = masked_mean(F.binary_cross_entropy_with_logits(
            self.known_head(prior.feat), known.float(), reduction='none'),
            transitions[:, None].expand_as(known))
        return observation, known_loss

    def multistep_transition_loss(self, batch, post):
        """Supervise open-loop masks and transitions using only past observations.

        Each rollout starts from a detached real posterior, then consumes real
        actions without observing any subsequent frame. Future masks appear
        only as labels, never as recurrent inputs.
        """
        b, t = batch['valid'].shape
        horizon = min(self.cfg.multistep_transition_horizon, t - 1)
        starts = torch.arange(t - horizon, device=post.feat.device)
        if not starts.numel():
            return post.feat.sum() * 0
        episodes = torch.arange(b, device=starts.device)[:, None].expand(b, len(starts)).reshape(-1)
        times = starts[None, :].expand(b, len(starts)).reshape(-1)
        state = post.detach()[episodes * t + times]
        live = batch['valid'][episodes, times].bool()
        losses = []
        for depth in range(1, horizon + 1):
            target_time = times + depth
            live = live & batch['valid'][episodes, target_time].bool()
            action = batch['action'][episodes, target_time]
            state = self.rssm.img_step(state, action.float(), sample=False)
            if depth == 1:
                continue  # existing one-step losses already supervise this step
            previous_mask = batch['mask'][episodes, target_time - 1]
            target_mask = batch['mask'][episodes, target_time]
            legal = self.legal_head.loss(state.feat, target_mask, valid=live)
            discover, move = self.transition_head.loss(
                state.feat, action, previous_mask, target_mask, valid=live)
            losses.append(legal + discover + move)
        return torch.stack(losses).mean() if losses else post.feat.sum() * 0

    def loss(self, batch):
        post, prior = self.observe(batch)
        b, t, fields = batch['values'].shape
        feat = post.feat
        valid = batch['valid'].bool().reshape(-1)
        known = batch['known'].bool().reshape(-1, fields)
        target = batch['values'].float().reshape(-1, fields)
        recon = masked_mean(F.smooth_l1_loss(self.observation_head(feat), target, reduction='none'),
                            known & valid[:, None])
        known_loss = masked_mean(F.binary_cross_entropy_with_logits(self.known_head(feat),
                                known.float(), reduction='none'), valid[:, None].expand_as(known))
        reward_mask = valid & batch['reward_valid'].bool().reshape(-1)
        reward_feature = prior.feat if self.cfg.escalation_reward else feat
        reward = self.reward_head.loss(reward_feature, batch['reward'].float().reshape(-1), valid=reward_mask)
        event_loss = torch.zeros_like(reward)
        if self.action_event_head is not None:
            previous_feature = post.feat.reshape(b, t, -1)[:, :-1].reshape(-1, post.feat.shape[-1])
            taken_action = batch['action'][:, 1:].argmax(-1).reshape(-1)
            event_target = batch['reward'][:, 1:].reshape(-1)
            event_valid = (batch['valid'][:, :-1].bool() & batch['valid'][:, 1:].bool()
                           & batch['reward_valid'][:, 1:].bool()).reshape(-1)
            event_loss = self.action_event_head.loss(previous_feature, taken_action,
                                                     event_target, valid=event_valid)
        cont = self.cont_head.loss(feat, batch['cont'].float().reshape(-1), valid=reward_mask)
        legal_loss = torch.zeros_like(reward)
        discovery_loss = torch.zeros_like(reward)
        movement_loss = torch.zeros_like(reward)
        if self.legal_head is not None:
            transition_mask = torch.zeros_like(batch['valid'].bool())
            transition_mask[:, 1:] = batch['valid'][:, 1:].bool() & batch['valid'][:, :-1].bool()
            labels = batch['mask'].reshape(-1, self.cfg.action_dim)
            legal_loss = self.legal_head.loss(prior.feat, labels,
                                              valid=transition_mask.reshape(-1))
            previous_mask = torch.cat((batch['mask'][:, :1], batch['mask'][:, :-1]),
                                      dim=1).reshape(-1, self.cfg.action_dim)
            discovery_loss, movement_loss = self.transition_head.loss(
                prior.feat, batch['action'].reshape(-1, self.cfg.action_dim),
                previous_mask, labels, valid=transition_mask.reshape(-1))
        kl, _ = self.rssm.kl_loss(post, prior, valid)
        loss = (recon + known_loss + reward + event_loss + cont + kl + legal_loss
                + discovery_loss + movement_loss)
        # Default zero bypasses all auxiliary computation: preserve historical
        # arithmetic, RNG consumption, log keys and gradients exactly.
        prior_logs = {}
        if self.cfg.prior_prediction_weight > 0:
            prior_observation, prior_known = self.prior_prediction_losses(batch, prior)
            prior_loss = prior_observation + prior_known
            prior_logs = {'base_loss': float(loss.detach()),
                          'prior_observation': float(prior_observation.detach()),
                          'prior_known': float(prior_known.detach()),
                          'prior_prediction_loss': float(prior_loss.detach()),
                          'prior_prediction_weight': self.cfg.prior_prediction_weight}
            loss = loss + self.cfg.prior_prediction_weight * prior_loss
        multistep_logs = {}
        if self.cfg.multistep_transition_weight > 0:
            multistep = self.multistep_transition_loss(batch, post)
            loss = loss + self.cfg.multistep_transition_weight * multistep
            multistep_logs = {'multistep_transition_loss': float(multistep.detach()),
                              'multistep_transition_weight': self.cfg.multistep_transition_weight}
        logs = {name: float(value.detach()) for name, value in
            {'loss': loss, 'observation': recon, 'known': known_loss,
             'action_event': event_loss,
             'reward': reward, 'cont': cont, 'kl': kl, 'legal': legal_loss,
             'discovery': discovery_loss, 'movement': movement_loss}.items()}
        return loss, {**logs, **prior_logs, **multistep_logs}

    def config_dict(self): return asdict(self.cfg)
