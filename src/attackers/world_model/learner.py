"""Bounded Red optimizer/checkpoint integration, not a validated training recipe."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
from models.actorcritic import Actor, Critic, ActorCriticConfig, ReturnNorm, lambda_return
from online.wm_step import WorldModelStepper
from red_world_model.legal import semantic_mask_torch
from attackers.world_model.model import RedWorldModel, RedModelConfig


def finite_step(loss, optimizer, parameters):
    if not torch.isfinite(loss):
        raise ValueError('non-finite optimizer loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, 10., error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


class RedLearner:
    def __init__(self, config: RedModelConfig, *, device: str = 'cpu'):
        self.device = torch.device(device)
        self.model = RedWorldModel(config)
        self.wm = WorldModelStepper(self.model, warmup_steps=1, device=str(self.device))
        # One-step imagination starts from real posterior states, so every
        # imagined action uses its exact observed native mask. No future legal
        # mask is guessed, no undiscovered candidate is introduced.
        large = config.deter_dim >= 512
        self.ac_config = ActorCriticConfig(hidden=512 if large else 48,
                                          depth=2 if large else 1,
                                          n_bins=255 if large else 51,
                                          horizon=config.imagination_horizon,
                                          return_norm='percentile_ema' if config.imagination_horizon > 1 else 'none')
        dim = self.model.rssm.cfg.feat_dim
        self.actor = Actor(dim, config.action_dim, self.ac_config).to(self.device)
        self.critic = Critic(dim, self.ac_config).to(self.device)
        self.retnorm = (ReturnNorm().to(self.device)
                        if config.imagination_horizon > 1 else None)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=3e-4)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=3e-4)
        self.ac_steps = 0
        self.real_steps = 0
        self.reward_mode = 'native'
        self.semantic_actions = False
        self.reset_policy()

    def policy_mask(self, batch):
        native = batch['mask'].bool()
        return (semantic_mask_torch(batch['values'], batch['known'], native)
                if self.semantic_actions else native)

    def eligible_escalation(self, action, semantic_mask):
        """Known CyberWheel preconditions for the first-escalation reward."""
        action_id = action.long().reshape(-1)
        escalation = ((action_id != self.model.cfg.action_dim - 1) &
                      (action_id % 6 == 4))
        allowed = semantic_mask.gather(1, action_id[:, None]).squeeze(1)
        return escalation & allowed

    def reset_policy(self):
        self.state = None
        self.previous_action = None

    def distribution(self, feature, mask):
        if mask.shape[-1] != self.model.cfg.action_dim or not mask.bool().any(-1).all():
            raise ValueError('invalid live Red mask')
        logits = self.actor(feature).logits
        return torch.distributions.Categorical(logits=logits.masked_fill(~mask.bool(), -torch.inf))

    @torch.no_grad()
    def act(self, frame, *, sample=True, policy_mode='actor'):
        values = torch.as_tensor(frame.values.copy(), device=self.device).unsqueeze(0)
        known = torch.as_tensor(frame.known.copy(), device=self.device).unsqueeze(0)
        if self.state is None:
            self.state = self.model.rssm.initial(1, self.device)
            self.previous_action = torch.zeros(1, self.model.cfg.action_dim,
                                               device=self.device)
        self.state, _ = self.model.rssm.obs_step(self.state, self.previous_action,
                                               self.model.encode(values, known), sample=False)
        mask = torch.as_tensor(frame.policy_legal.copy(), device=self.device).unsqueeze(0)
        if policy_mode == 'event_planner':
            if self.model.action_event_head is None:
                raise ValueError('event planner requires action event model')
            legal_ids = mask[0].nonzero(as_tuple=False).flatten()
            feature = self.state.feat.expand(len(legal_ids), -1)
            scores = self.model.action_event_head(feature, legal_ids)
            action = legal_ids[scores.argmax()].reshape(1)
        elif policy_mode == 'actor':
            dist = self.distribution(self.state.feat, mask)
            action = dist.sample() if sample else dist.probs.argmax(-1)
        else:
            raise ValueError('unsupported Red policy mode')
        self.previous_action = F.one_hot(action, self.model.cfg.action_dim).float()
        return int(action.item())

    def update_actor_critic(self, batch, *, integration_only=False, experimental_policy=False):
        if not (integration_only or experimental_policy):
            raise RuntimeError('select integration_only or experimental_policy explicitly')
        if self.ac_config.horizon > 1:
            return self._update_multistep(batch)
        self.wm.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            post, _ = self.model.observe(batch)
            valid = (batch['valid'].bool() & ~batch['terminated'].bool()
                     & ~batch['truncated'].bool()).reshape(-1)
            if not valid.any():
                raise ValueError('no live real posterior start states')
            start = post[valid]
            masks = self.policy_mask(batch).reshape(-1, self.model.cfg.action_dim)[valid]
            semantic = semantic_mask_torch(batch['values'], batch['known'],
                                            batch['mask']).reshape(-1, self.model.cfg.action_dim)[valid]
            feature = start.feat.detach()
        dist = self.distribution(feature, masks)
        action = dist.sample()
        with torch.no_grad():
            next_state = self.model.rssm.img_step(start, F.one_hot(action, self.model.cfg.action_dim).float())
            # Replay reward at t+1 belongs to action t; imagination follows the
            # same convention and predicts reward at the SUCCESSOR latent.
            reward = (self.model.action_event_head(feature, action)
                      if self.model.action_event_head is not None
                      else self.model.reward_head(next_state.feat))
            reward = reward * self.eligible_escalation(action, semantic).to(reward.dtype)
            continuation = self.model.cont_head(next_state.feat)
            target = reward + self.ac_config.gamma * continuation * self.critic(next_state.feat, target=True)
            advantage = target - self.critic(feature, target=True)
        actor_loss = -(dist.log_prob(action) * advantage).mean() - self.ac_config.entropy * dist.entropy().mean()
        critic_loss = self.critic.loss(feature, target)
        actor_norm = finite_step(actor_loss, self.actor_opt, self.actor.parameters())
        critic_norm = finite_step(critic_loss, self.critic_opt, self.critic.parameters())
        self.critic.update_target()
        self.ac_steps += 1
        return {'actor_loss': float(actor_loss.detach()), 'critic_loss': float(critic_loss.detach()),
                'actor_grad': actor_norm, 'critic_grad': critic_norm,
                'imagined_reward': float(reward.mean()), 'horizon': 1,
                'native_mask_legal': bool(masks.gather(1, action[:, None]).all())}

    def _update_multistep(self, batch):
        """REINFORCE on imagined trajectories with predicted future legal masks."""
        if self.model.legal_head is None:
            raise ValueError('multi-step imagination requires a future legal-mask model')
        with torch.no_grad():
            post, _ = self.model.observe(batch)
            valid = (batch['valid'].bool() & ~batch['terminated'].bool()
                     & ~batch['truncated'].bool()).reshape(-1)
            if not valid.any():
                raise ValueError('no live real posterior start states')
            state = post[valid]
            native_mask = batch['mask'].reshape(-1, self.model.cfg.action_dim)[valid].bool()
            semantic_mask = semantic_mask_torch(batch['values'], batch['known'],
                                                 batch['mask']).reshape(-1, self.model.cfg.action_dim)[valid]
            progress = self.model.transition_head.progress_from_values(
                batch['values'], self.model.cfg.action_dim).reshape(
                    -1, (self.model.cfg.action_dim - 1) // 6, 3)[valid]
            first_mask = semantic_mask if self.semantic_actions else native_mask
        features, log_probs, entropies, rewards, continuations = ([] for _ in range(5))
        mask = first_mask
        for step in range(self.ac_config.horizon):
            feature = state.feat.detach()
            distribution = self.distribution(feature, mask)
            action = distribution.sample()
            features.append(feature)
            log_probs.append(distribution.log_prob(action))
            entropies.append(distribution.entropy())
            with torch.no_grad():
                state = self.model.rssm.img_step(
                    state, F.one_hot(action, self.model.cfg.action_dim).float())
                predicted_reward = (self.model.action_event_head(feature, action)
                                    if self.model.action_event_head is not None
                                    else self.model.reward_head(state.feat))
                predicted_reward *= self.eligible_escalation(
                    action, semantic_mask).to(predicted_reward.dtype)
                rewards.append(predicted_reward)
                continuations.append(self.model.cont_head(state.feat))
                if step + 1 < self.ac_config.horizon:
                    onehot = F.one_hot(action, self.model.cfg.action_dim).float()
                    count_logits, move_logits = self.model.transition_head(state.feat, onehot)
                    if self.model.cfg.use_swept_discovery:
                        count, move_probability, progress = (
                            self.model.transition_head.advance_progress(
                            count_logits, action, native_mask, progress,
                            min_positive_probability=(
                                self.model.cfg.swept_discovery_min_probability)))
                    else:
                        count_prob, count = count_logits.softmax(-1).max(-1)
                        count = torch.where(count_prob >= self.model.cfg.discovery_threshold,
                                            count, torch.zeros_like(count))
                        move_probability = move_logits.sigmoid()
                    native_mask = self.model.legal_head.predict(
                        state.feat, native_mask, action, discovery_count=count,
                        movement_probability=move_probability,
                        movement_threshold=self.model.cfg.movement_threshold)
                    predicted_values = self.model.observation_head(state.feat)
                    predicted_known = self.model.known_head(state.feat).sigmoid() >= .5
                    semantic_mask = semantic_mask_torch(predicted_values,
                                                        predicted_known, native_mask)
                    mask = semantic_mask if self.semantic_actions else native_mask
        feature_batch = torch.stack(features, 1)
        reward_batch = torch.stack(rewards, 1)
        continuation_batch = torch.stack(continuations, 1)
        with torch.no_grad():
            next_feature = torch.cat((feature_batch[:, 1:], state.feat[:, None]), dim=1)
            next_value = self.critic(next_feature.reshape(-1, next_feature.shape[-1]),
                                     target=True).reshape(reward_batch.shape)
            returns = lambda_return(reward_batch, next_value, continuation_batch,
                                    self.ac_config.gamma, self.ac_config.lam)
            baseline = self.critic(feature_batch.reshape(-1, feature_batch.shape[-1]),
                                   target=True).reshape(reward_batch.shape)
            scale = self.retnorm(returns)[1]
            advantage = (returns - baseline) / scale
            weights = torch.cumprod(torch.cat((torch.ones_like(continuation_batch[:, :1]),
                self.ac_config.gamma * continuation_batch[:, :-1]), dim=1), dim=1)
        log_prob = torch.stack(log_probs, 1)
        entropy = torch.stack(entropies, 1)
        actor_loss = -(weights * log_prob * advantage).mean() - self.ac_config.entropy * entropy.mean()
        critic_elements = self.critic.loss_elems(
            feature_batch.reshape(-1, feature_batch.shape[-1]), returns.reshape(-1))
        critic_loss = (critic_elements.reshape(weights.shape) * weights).mean()
        actor_norm = finite_step(actor_loss, self.actor_opt, self.actor.parameters())
        critic_norm = finite_step(critic_loss, self.critic_opt, self.critic.parameters())
        self.critic.update_target()
        self.ac_steps += 1
        return {'actor_loss': float(actor_loss.detach()), 'critic_loss': float(critic_loss.detach()),
                'actor_grad': actor_norm, 'critic_grad': critic_norm,
                'imagined_reward': float(reward_batch.mean()),
                'horizon': self.ac_config.horizon,
                'first_mask_native': True,
                'future_masks_predicted': True}

    def update_success_trajectories(self, batch):
        """Fit actions preceding observed success, weighted by discounted return.

        This is an auxiliary off-policy update from real replay. It complements
        the one-step imagined update and is logged separately so its effect can
        be tested by ablation.
        """
        if self.reward_mode != 'first_escalation':
            raise ValueError('success-trajectory update needs escalation reward')
        with torch.no_grad():
            post, _ = self.model.observe(batch)
            batch_size, time = batch['valid'].shape
            feature = post.feat.reshape(batch_size, time, -1)[:, :-1].detach()
            actions = batch['action'][:, 1:].argmax(-1)
            legal = self.policy_mask(batch)[:, :-1]
            valid = batch['valid'][:, :-1].bool() & batch['valid'][:, 1:].bool()
            returns = torch.zeros_like(batch['reward'][:, 1:].float())
            running = torch.zeros(batch_size, dtype=returns.dtype, device=returns.device)
            for index in range(time - 2, -1, -1):
                running = batch['reward'][:, index + 1].float() + self.ac_config.gamma * running
                running = torch.where(valid[:, index], running, 0.)
                returns[:, index] = running
            useful = valid & (returns > 0)
            if useful.any() and not legal[useful].gather(1, actions[useful][:, None]).all():
                raise ValueError('recorded successful action is not legal')
        if not useful.any():
            return {'positive_examples': 0, 'loss': None, 'actor_grad': None}
        distribution = self.distribution(feature[useful], legal[useful])
        weights = returns[useful]
        loss = -(distribution.log_prob(actions[useful]) * weights).sum() / weights.sum()
        norm = finite_step(loss, self.actor_opt, self.actor.parameters())
        self.real_steps += 1
        return {'positive_examples': int(useful.sum()), 'loss': float(loss.detach()),
                'actor_grad': norm}

    def update_real_policy(self, batch, *, baseline_value: float = .1):
        """One on-policy actor/critic update from the just-collected real episode."""
        if self.reward_mode != 'first_escalation':
            raise ValueError('real-policy update requires escalation reward')
        if not 0 <= baseline_value <= 1:
            raise ValueError('baseline value must be a probability')
        with torch.no_grad():
            post, _ = self.model.observe(batch)
            size, length = batch['valid'].shape
            feature = post.feat.reshape(size, length, -1)[:, :-1].detach()
            mask = self.policy_mask(batch)[:, :-1]
            actions = batch['action'][:, 1:].argmax(-1)
            reward = batch['reward'][:, 1:].float()
            valid = (batch['valid'][:, :-1].bool() &
                     batch['valid'][:, 1:].bool() &
                     batch['reward_valid'][:, 1:].bool())
            if not valid.any():
                raise ValueError('real-policy update needs recorded transitions')
            returns = torch.zeros_like(reward)
            running = torch.zeros(size, device=reward.device)
            for t in range(length - 2, -1, -1):
                running = reward[:, t] + self.ac_config.gamma * running
                running = torch.where(valid[:, t], running, 0.)
                returns[:, t] = running
            # A fixed state-independent baseline keeps the REINFORCE gradient
            # unbiased even when the imagined critic overestimates failure states.
            baseline = torch.full_like(returns[valid], baseline_value)
            advantage = returns[valid] - baseline
            if not mask[valid].gather(1, actions[valid][:, None]).all():
                raise ValueError('real-policy update found an illegal action')
        distribution = self.distribution(feature[valid], mask[valid])
        actor_loss = -(distribution.log_prob(actions[valid]) * advantage).mean()
        actor_loss -= self.ac_config.entropy * distribution.entropy().mean()
        critic_loss = self.critic.loss(feature[valid], returns[valid])
        actor_norm = finite_step(actor_loss, self.actor_opt, self.actor.parameters())
        critic_norm = finite_step(critic_loss, self.critic_opt, self.critic.parameters())
        self.critic.update_target()
        self.real_steps += 1
        return {'actor_loss': float(actor_loss.detach()),
                'critic_loss': float(critic_loss.detach()),
                'advantage_mean': float(advantage.mean()),
                'baseline_value': baseline_value,
                'actor_grad': actor_norm, 'critic_grad': critic_norm,
                'positive_reward_steps': int((reward[valid] > 0).sum())}

    def save(self, path: Path):
        state = {'format': 1, 'config': self.model.config_dict(),
                 'ac_config': asdict(self.ac_config), 'wm': self.wm.state_dict(),
                 'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(),
                 'actor_opt': self.actor_opt.state_dict(), 'critic_opt': self.critic_opt.state_dict(),
                 'retnorm': ({'lo': self.retnorm.lo.clone(), 'hi': self.retnorm.hi.clone(),
                              'step': self.retnorm.step.clone()} if self.retnorm is not None else None),
                 'ac_steps': self.ac_steps, 'torch_rng': torch.get_rng_state(),
                 'real_steps': self.real_steps,
                 'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
                 'contract': {'blue': 'new-alert-decoy-v1', 'budget': 3,
                              'reward': self.reward_mode, 'targets': 'servers',
                              'semantic_actions': self.semantic_actions,
                              'scope': getattr(self, 'scope', 'integration-only'),
                              'imagination_horizon': self.ac_config.horizon}}
        with Path(path).open('xb') as file:
            torch.save(state, file)

    @classmethod
    def load(cls, path: Path):
        # Only load checkpoints created by this local prototype.
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['format'] != 1:
            raise ValueError('unsupported Red checkpoint')
        result = cls(RedModelConfig(**state['config']))
        result.wm.load_state_dict(state['wm'])
        result.actor.load_state_dict(state['actor'])
        result.critic.load_state_dict(state['critic'])
        result.actor_opt.load_state_dict(state['actor_opt'])
        result.critic_opt.load_state_dict(state['critic_opt'])
        if result.retnorm is not None and state.get('retnorm') is not None:
            for name, value in state['retnorm'].items():
                getattr(result.retnorm, name).copy_(value)
        result.ac_steps = int(state['ac_steps'])
        result.real_steps = int(state.get('real_steps', 0))
        saved_reward = state['contract']['reward']
        result.reward_mode = ('native' if saved_reward == 'reward_decoy_hits'
                              else saved_reward)
        result.semantic_actions = bool(state['contract'].get('semantic_actions', False))
        torch.set_rng_state(state['torch_rng'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        return result
