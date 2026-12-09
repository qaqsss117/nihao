"""MiniMax H3 corrector for ComfyUI.

The corrector is a separate 2B network trained against one H3 checkpoint (S3). At each denoising step it reads the
noisy video latent, H3's guided video velocity, the step's sigma interval and the raw Qwen3-VL caption states, and
predicts a residual. The residual is capped at a fraction of the velocity's RMS and added to the video velocity;
audio is left as predicted.

    Load H3 Corrector -> Apply H3 Corrector (model in, model out) -> any sampler

Correctors are single .safetensors files in models/h3_correctors/, with the architecture in the file's metadata.
"""
from __future__ import annotations

import logging
import os

import torch
from safetensors import safe_open
from safetensors.torch import load_file

import comfy.model_management
import comfy.model_patcher
import comfy.utils
import folder_paths

from .corrector import CorrectorConfig, H3Corrector, bound_residual

log = logging.getLogger("H3Corrector")
CORRECTOR_DIR = os.path.join(folder_paths.models_dir, "h3_correctors")
os.makedirs(CORRECTOR_DIR, exist_ok=True)
if "h3_correctors" in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path("h3_correctors", CORRECTOR_DIR)
else:
    folder_paths.folder_names_and_paths["h3_correctors"] = ([CORRECTOR_DIR], {".safetensors"})


class LoadH3Corrector:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"corrector": (folder_paths.get_filename_list("h3_correctors"),
                                           {"tooltip": "A corrector .safetensors in models/h3_correctors."})}}

    RETURN_TYPES = ("H3_CORRECTOR",)
    FUNCTION = "load"
    CATEGORY = "MiniMax H3/corrector"
    DESCRIPTION = "Loads an H3 corrector in fp32 (bf16 weights change its output several-fold)."

    def load(self, corrector):
        path = folder_paths.get_full_path_or_raise("h3_correctors", corrector)
        with safe_open(path, "pt") as handle:
            config = CorrectorConfig.from_metadata(handle.metadata())
        network = H3Corrector(config)
        network.load_state_dict(load_file(path, device="cpu"), strict=True)
        network.eval().requires_grad_(False)
        patcher = comfy.model_patcher.CoreModelPatcher(
            network, load_device=comfy.model_management.get_torch_device(),
            offload_device=comfy.model_management.unet_offload_device())
        return ({"patcher": patcher, "network": network, "name": os.path.splitext(corrector)[0]},)


def _step_interval(sigma, sample_sigmas):
    """(step index, sigma_next) for the schedule interval containing sigma; (None, None) if there is no schedule."""
    if sample_sigmas is None:
        return None, None
    sigmas = sample_sigmas.to(device="cpu", dtype=torch.float64).flatten()
    value = float(sigma.flatten()[0])
    # sigmas fall monotonically; an extra evaluation between two points (Heun etc.) belongs to the interval it sits in
    index = min(max(int((sigmas[:-1] >= value - 1e-6).sum()) - 1, 0), len(sigmas) - 2)
    return index, float(sigmas[index + 1])


class ApplyH3Corrector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "corrector": ("H3_CORRECTOR",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                       "tooltip": "Multiplier on the capped residual. 1 = as trained."}),
                "budget_fraction": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 1.0, "step": 0.05,
                                              "tooltip": "Cap on the residual as a fraction of the velocity RMS. The S3 corrector was trained at 0.5."}),
                "velocity_floor": ("FLOAT", {"default": 0.001, "min": 0.0001, "max": 1.0, "step": 0.0001,
                                             "tooltip": "Lower bound on the velocity RMS used for the cap."}),
                "start_step": ("INT", {"default": 0, "min": 0, "max": 1000,
                                       "tooltip": "First step (0-based) the corrector is active."}),
                "end_step": ("INT", {"default": -1, "min": -1, "max": 1000,
                                     "tooltip": "Last step (0-based, inclusive) the corrector is active. -1 = through the final step."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "MiniMax H3/corrector"
    DESCRIPTION = ("Adds the corrector's capped residual to H3's guided video velocity on steps start_step..end_step "
                   "(all steps by default). Use with the H3 checkpoint the corrector was trained on (S3).")

    def apply(self, model, corrector, strength, budget_fraction, velocity_floor, start_step, end_step):
        network = corrector["network"]
        name = corrector["name"]
        last = float("inf") if end_step < 0 else end_step

        def post_cfg(args):
            denoised, x, sigma = args["denoised"], args["input"], args["sigma"]
            options = args["model_options"].get("transformer_options", {})
            index, sigma_next = _step_interval(sigma, options.get("sample_sigmas"))
            if index is None:
                log.warning("H3 corrector: no sample_sigmas in transformer_options, skipping")
                return denoised
            if strength == 0 or not start_step <= index <= last:
                return denoised
            shapes = getattr(args["model"], "latent_shapes", None)
            if not shapes or len(shapes) < 2:
                raise RuntimeError("H3 corrector expects the packed MiniMax H3 audio+video latent")
            text = next((c.get("cross_attn") for c in (args.get("cond") or []) if c.get("cross_attn") is not None), None)
            if text is None or text.shape[-1] != network.config.text_dim:
                raise RuntimeError(f"H3 corrector needs the raw [1, L, {network.config.text_dim}] caption states (cross_attn)")
            video_x, *_ = comfy.utils.unpack_latents(x, shapes)
            video_d, *_ = comfy.utils.unpack_latents(denoised, shapes)
            device = next(network.parameters()).device
            s = float(sigma.flatten()[0])
            z = video_x.to(device, torch.float32)
            # ComfyUI's model output is v = noise - x0; the corrector works on H3's data-ward velocity (x0 - z) / sigma
            velocity = (video_d.to(device, torch.float32) - z) / s
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                raw = network(z, velocity, s, sigma_next, text.to(device, torch.float32))
            applied, ratio = bound_residual(raw, velocity, budget_fraction, velocity_floor)
            log.info("H3 corrector %s step %d: sigma %.4f -> %.4f, residual/velocity RMS %.3f",
                     name, index, s, sigma_next, float(ratio.mean()))
            corrected = video_d.to(device, torch.float32) + s * strength * applied
            flat = corrected.to(denoised.dtype).to(denoised.device).reshape(denoised.shape[0], 1, -1)
            return torch.cat((flat, denoised[:, :, flat.shape[-1]:]), dim=-1)

        patched = model.clone()
        # ComfyUI then loads the corrector with the model and counts its memory when deciding what H3 offloads
        patched.set_additional_models("h3_corrector", [corrector["patcher"]])
        patched.set_model_sampler_post_cfg_function(post_cfg)
        return (patched,)


NODE_CLASS_MAPPINGS = {"LoadH3Corrector": LoadH3Corrector, "ApplyH3Corrector": ApplyH3Corrector}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadH3Corrector": "Load H3 Corrector", "ApplyH3Corrector": "Apply H3 Corrector"}
