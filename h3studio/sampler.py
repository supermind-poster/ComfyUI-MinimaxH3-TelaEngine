"""Sampler settings shared by the H3 Studio driver nodes.

The H3 Studio Timeline node
exposes the same optional sampler inputs:

    seed          base seed (chunk i uses seed + i)
    steps         number of sampling steps (KSampler path)
    cfg           guidance scale (1.0 = no CFG for H3)
    sampler_name  euler / dpmpp_2m / ... (core KSampler sampler list)
    scheduler     simple / karras / beta / ... (core KSampler sigma schedules)
    sigmas        optional custom sigma schedule, comma-separated descending
                  values (e.g. "1.0,0.85,0.62,0.38,0.18,0.05,0"). When given
                  it overrides steps/scheduler/denoise: the schedule is fed to
                  SamplerCustomAdvanced (RandomNoise -> CFGGuider ->
                  KSamplerSelect -> SamplerCustomAdvanced).

A trailing 0.0 is appended automatically when the last sigma is > 0.
"""

SAMPLER_NAMES = [
    "euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp",
    "heun", "heunpp2", "exp_heun_2_x0", "exp_heun_2_x0_sde",
    "dpm_2", "dpm_2_ancestral", "lms", "ab3", "dpm_fast", "dpm_adaptive",
    "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp", "dpmpp_sde",
    "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_cfg_pp", "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun", "dpmpp_2m_sde_heun_gpu",
    "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "ddpm", "lcm", "ipndm", "ipndm_v",
    "deis", "cfgpp_ud10_ab", "res_multistep", "res_multistep_cfg_pp",
    "res_multistep_ancestral", "res_multistep_ancestral_cfg_pp",
    "gradient_estimation", "gradient_estimation_cfg_pp", "er_sde",
    "seeds_2", "seeds_3", "sa_solver", "sa_solver_pece", "ddim", "uni_pc",
    "uni_pc_bh2",
]

SCHEDULERS = [
    "simple", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta",
    "normal", "linear_quadratic", "kl_optimal", "beta57", "dmad",
    "sigmoid_offset", "power_shift", "radiance_shift", "sigma_curve_from_points",
    "sigma_curve_pchip",
]

DEFAULT_SEED = 0
DEFAULT_STEPS = 20
DEFAULT_CFG = 1.0
DEFAULT_SAMPLER = "euler"
DEFAULT_SCHEDULER = "simple"


def sampler_inputs():
    """Optional INPUT_TYPES fragment shared by the driver nodes."""
    return {
        "seed": ("INT", {"default": DEFAULT_SEED, "min": 0, "max": 0xffffffffffffffff,
                         "tooltip": "Base seed; chunk i uses seed + i."}),
        "steps": ("INT", {"default": DEFAULT_STEPS, "min": 1, "max": 200,
                          "tooltip": "Sampling steps (ignored when custom sigmas are set)."}),
        "cfg": ("FLOAT", {"default": DEFAULT_CFG, "min": 0.0, "max": 30.0, "step": 0.1,
                          "tooltip": "Classifier-free guidance. 1.0 = no CFG (H3 default)."}),
        "sampler_name": (list(SAMPLER_NAMES), {
            "default": DEFAULT_SAMPLER, "tooltip": "Sampler algorithm."}),
        "scheduler": (list(SCHEDULERS), {
            "default": DEFAULT_SCHEDULER,
            "tooltip": "Sigma schedule (ignored when custom sigmas are set)."}),
        "sigmas": ("STRING", {
            "default": "", "multiline": False,
            "tooltip": "Optional custom sigma schedule: comma-separated descending "
                       "values, e.g. '1.0,0.85,0.62,0.38,0.18,0.05'. Overrides "
                       "steps / scheduler / denoise."}),
    }


def parse_sigmas(sigmas):
    """Validate a custom sigma schedule -> list of floats, or None if empty.

    Accepts a comma/semicolon/newline separated string or a sequence. Values
    must be non-increasing; a trailing 0.0 is appended when missing.
    """
    if sigmas is None:
        return None
    if isinstance(sigmas, str):
        s = sigmas.strip()
        if not s:
            return None
        parts = s.replace(";", ",").replace("\n", ",").split(",")
        vals = [p.strip() for p in parts if p.strip() != ""]
    elif isinstance(sigmas, (list, tuple)):
        vals = list(sigmas)
    else:
        raise ValueError("sigmas must be a comma-separated string of numbers")
    try:
        out = [float(v) for v in vals]
    except Exception:
        raise ValueError("sigmas: every value must be a number, got %r" % (sigmas,))
    if len(out) < 2:
        raise ValueError("sigmas needs at least 2 values (got %d)" % len(out))
    if any(v < 0.0 for v in out):
        raise ValueError("sigmas: values must be >= 0")
    for a, b in zip(out, out[1:]):
        if b > a + 1e-9:
            raise ValueError("sigmas must be non-increasing: %r" % (out,))
    if out[-1] > 1e-6:
        out.append(0.0)
    return out


def normalize(seed=0, steps=20, cfg=1.0, sampler_name="euler",
              scheduler="simple", sigmas=""):
    """Validate driver sampler arguments -> normalised dict."""
    if sampler_name not in SAMPLER_NAMES:
        raise ValueError("unknown sampler_name %r" % (sampler_name,))
    if scheduler not in SCHEDULERS:
        raise ValueError("unknown scheduler %r" % (scheduler,))
    try:
        cfg_f = float(cfg)
        steps_i = int(steps)
        seed_i = int(seed)
    except Exception:
        raise ValueError("seed/steps/cfg must be numeric")
    if steps_i < 1:
        raise ValueError("steps must be >= 1")
    return {
        "seed": seed_i,
        "steps": steps_i,
        "cfg": cfg_f,
        "sampler_name": str(sampler_name),
        "scheduler": str(scheduler),
        "sigmas": parse_sigmas(sigmas),
    }


def sample(reg, model, positive, negative, latent, denoise=1.0,
           seed=0, steps=20, cfg=1.0, sampler_name="euler",
           scheduler="simple", sigmas=None):
    """Sample `latent` and return the resulting LATENT dict.

    sigmas: list of floats (parse_sigmas output) or None. Without sigmas the
    core KSampler runs (steps / scheduler / denoise). With sigmas the custom
    schedule is used directly through SamplerCustomAdvanced (RandomNoise ->
    CFGGuider -> KSamplerSelect -> SamplerCustomAdvanced); steps, scheduler
    and denoise are then not used.
    """
    if sigmas:
        import torch
        noise = reg["RandomNoise"].execute(int(seed))[0]
        guider = reg["CFGGuider"].execute(model, positive, negative, float(cfg))[0]
        sampler_obj = reg["KSamplerSelect"].execute(str(sampler_name))[0]
        sig = torch.tensor([float(x) for x in sigmas], dtype=torch.float32)
        out = reg["SamplerCustomAdvanced"].execute(noise, guider, sampler_obj, sig, latent)
        return out[0]
    return reg["KSampler"]().sample(
        model, int(seed), int(steps), float(cfg), str(sampler_name),
        str(scheduler), positive, negative, latent, float(denoise))[0]
