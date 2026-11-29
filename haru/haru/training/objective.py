"""Next-frame CE + conditional flow matching or endpoint distillation."""
import torch
import torch.nn.functional as F


def imf_compound_prediction(fn_paper, z, t, r):
    """iMF Algorithm 1: boundary-v JVP, with paper time data=0/noise=1.

    fn_paper takes (z, t, r); conditioning is held fixed by the caller.
    Source: https://arxiv.org/html/2512.02012v1#S4.SS1
    """
    predicted_v = fn_paper(z, t, t)
    u, du_dt = torch.func.jvp(
        fn_paper, (z, t, r),
        (predicted_v.detach(), torch.ones_like(t), torch.zeros_like(r)))
    return u + (t - r)[:, None].to(u.dtype) * du_dt.detach(), du_dt


def losses(model, batch, teacher=None, teacher_steps=16, improved_meanflow=False,
           imf_p_mean=-0.4, imf_p_std=1.0, imf_fm_proportion=0.5,
           imf_norm_power=1.0, imf_norm_eps=0.01,
           return_diagnostics=False):
    # Accept a validated example for API convenience, or a collated batch.
    if batch['tokens'].ndim == 1:
        batch = {key: value.unsqueeze(0) for key, value in batch.items()}
        batch['attention_mask'] = torch.ones_like(batch['tokens'], dtype=torch.bool)
    required = {'tokens', 'model_latents', 'user_latents', 'model_mask',
                'user_mask', 'loss_mask', 'attention_mask'}
    if not required.issubset(batch):
        raise ValueError(f'batch is missing {sorted(required - set(batch))}')
    inputs = {key: batch[key][:, :-1] for key in
              ('tokens', 'model_latents', 'user_latents', 'model_mask', 'user_mask')}
    attention = batch['attention_mask'][:, :-1]
    hidden = model.lm(
        inputs_embeds=model.embed(**inputs),
        attention_mask=attention,
        use_cache=False,
    ).last_hidden_state
    mask = batch['loss_mask'][:, 1:] & batch['attention_mask'][:, 1:]
    if not mask.any():
        raise ValueError('batch has no next-frame targets')
    text = F.cross_entropy(model.logits(hidden[mask]), batch['tokens'][:, 1:][mask])
    audio_mask = mask & batch['model_mask'][:, 1:]
    if not audio_mask.any():
        # Keep a valid zero-gradient path for head-only distillation batches
        # that happen to contain ASR or text-rehearsal examples only.
        zero = next(model.head.parameters()).sum() * 0
        if return_diagnostics:
            return text, zero, {}
        return text, zero
    condition = hidden[audio_mask]
    target = model.scale_latents(batch['model_latents'][:, 1:][audio_mask])
    noise = torch.randn_like(target)
    guidance = torch.ones(len(target), device=target.device)
    cond = model.head.cond_proj(condition.to(model.dtype))
    if improved_meanflow:
        # iMF (arXiv:2512.02012), Algorithm 1 / Eq. 12, boundary-v variant.
        # Fixed guidance=1; no auxiliary v-head or flexible-CFG training.
        # This is not Haru's unpublished distillation recipe.
        # The paper uses data at t=0 and noise at t=1. Haru uses the reverse
        # clock for sampling, so fn_paper maps (t, r) to Haru (1-t, t-r)
        # and negates Haru's noise->data velocity.
        count = len(target)
        first = torch.sigmoid(torch.randn(count, device=target.device) * imf_p_std +
                              imf_p_mean)
        second = torch.sigmoid(torch.randn(count, device=target.device) * imf_p_std +
                               imf_p_mean)
        t, r = torch.maximum(first, second), torch.minimum(first, second)
        fm_anchor = torch.rand(count, device=target.device) < imf_fm_proportion
        r = torch.where(fm_anchor, t, r)
        z = ((1 - t[:, None]) * target + t[:, None] * noise).to(model.dtype)
        guidance = torch.ones(count, device=target.device)

        def fn_paper(value, end, start):
            return -model.head.velocity(value, cond, 1 - end, end - start, guidance)

        # Boundary condition from iMF: v(z_t,t) = u(z_t,t,t). The predicted
        # marginal velocity, rather than the conditional noise-data target,
        # is the JVP tangent. JVP is detached in the compound prediction as
        # prescribed by Eq. (12) / Algorithm 1.
        compound_v, du_dt = imf_compound_prediction(fn_paper, z, t, r)
        squared_error = (compound_v.float() - (noise - target).float()).square()
        per_target_error = squared_error.sum(dim=-1)
        weight = (per_target_error.detach() + imf_norm_eps).pow(imf_norm_power)
        adaptive_loss = (per_target_error / weight).mean()
        raw_mse = squared_error.mean()
        # Report the interpretable raw MSE while preserving the official
        # adaptive-normalized gradient used for optimization.
        audio = adaptive_loss + (raw_mse - adaptive_loss).detach()
        if return_diagnostics:
            # Keep diagnostics detached: they are observability signals, not
            # additional objectives. Counts let callers combine microbatches
            # and distributed ranks without biasing rare FM/MeanFlow samples.
            def subset_mse(select):
                return (squared_error[select].mean().detach()
                        if select.any() else raw_mse.new_tensor(float('nan')))

            meanflow = ~fm_anchor
            diagnostics = {
                'adaptive_loss': adaptive_loss.detach(),
                'raw_mse': raw_mse.detach(),
                'fm_anchor_loss': subset_mse(fm_anchor),
                'meanflow_loss': subset_mse(meanflow),
                'fm_anchor_count': fm_anchor.sum().detach(),
                'meanflow_count': meanflow.sum().detach(),
                'target_count': torch.as_tensor(count, device=target.device),
                't_mean': t.mean().detach(),
                'r_mean': r.mean().detach(),
                'time_gap_mean': (t - r).mean().detach(),
                'du_dt_norm': du_dt.float().norm(dim=-1).mean().detach(),
                'compound_velocity_norm': compound_v.float().norm(dim=-1).mean().detach(),
                'target_velocity_norm': (noise - target).float().norm(dim=-1).mean().detach(),
                'normalization_weight_mean': weight.mean().detach(),
            }
            return text, audio, diagnostics
        return text, audio
    if teacher is None:
        # A shared uniform time per sequence is an unbiased FM estimate.
        t = torch.rand((), device=target.device).item()
        z = ((1 - t) * noise + t * target).to(model.dtype)
        prediction = model.head.velocity(z, cond, t, 0.0, guidance)
        audio = F.mse_loss(prediction.float(), target - noise)
    else:
        with torch.no_grad():
            c = teacher.cond_proj(condition.detach().to(model.dtype))
            endpoint = noise.to(model.dtype)
            for i in range(teacher_steps):
                endpoint = endpoint + teacher.velocity(endpoint, c, i / teacher_steps, 0.0, guidance) / teacher_steps
        prediction = noise + model.head.velocity(noise.to(model.dtype), cond, 0.0, 1.0, guidance).float()
        audio = F.mse_loss(prediction, endpoint.float())
    if return_diagnostics:
        return text, audio, {}
    return text, audio
