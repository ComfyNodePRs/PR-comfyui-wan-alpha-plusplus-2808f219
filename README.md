# ComfyUI Wan-Alpha++

ComfyUI nodes for [Wan-Alpha++](https://github.com/WeChatCV/Wan-Alpha_PlusPlus): load the RGBA VAE, encode a first frame into Wan concat conditioning, decode the latent back to RGBA, and save a ProRes MOV or a VP8 WebM loop.

The example graph is `workflows/example.json`.

## Nodes

* **Load Wan-Alpha++ VAE** loads a base Wan VAE and the Wan-Alpha RGBA checkpoint.
* **Wan-Alpha++ RGBA Conditioning** writes the first RGBA frame into positive and negative conditioning and returns an empty latent.
* **Wan-Alpha++ RGBA Decode** decodes that latent into RGBA frames.
* **Save Wan-Alpha++** writes ProRes MOV or VP8 WebM. **Ease in and out** builds a cosine loop of the given length. **CBR or VBR** and **Bitrate per second** apply to VP8. Those two widgets are disabled for ProRes, and the browser cannot preview a ProRes file.

Saving uses ffmpeg, from `PATH` or from `imageio-ffmpeg`.

## Models

Official weights and the paper are listed on [WeChatCV/Wan-Alpha_PlusPlus](https://github.com/WeChatCV/Wan-Alpha_PlusPlus).

| Role | File the example graph expects | Download |
| --- | --- | --- |
| High-noise diffusion | `models/diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors` | [Wan2.2-I2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B), ComfyUI build on [Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) |
| Low-noise diffusion | `models/diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors` | same |
| High-noise LoRA | `models/loras/Wan-Alpha-PlusPlus/high_noise_comfy.safetensors` | [Wan-Alpha-I2V](https://huggingface.co/htdong/Wan-Alpha-I2V) |
| Low-noise LoRA | `models/loras/Wan-Alpha-PlusPlus/low_noise_comfy.safetensors` | same |
| Base VAE | `models/vae/wan2.1_vae.safetensors` | [wan_2.1_vae.safetensors](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors) |
| RGBA VAE | `models/vae/Wan-Alpha-PlusPlus/Wan-Alpha-v2-VAE-RGBA.safetensors` | [Wan-Alpha-VAE](https://huggingface.co/htdong/Wan-Alpha-VAE) (`Wan-Alpha-v2-VAE.bin`) |
| Text encoder | `models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | [Wan_2.1_ComfyUI_repackaged](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged) |

Put the Wan-Alpha++ LoRAs and the RGBA VAE in the `Wan-Alpha-PlusPlus` subfolder so the example graph finds them.

## License

Node code is MIT. See `LICENSE`.

`wan_alpha/vae_it2v.py` is the Wan2.2 / Wan-Alpha++ VAE implementation and stays under Apache 2.0. See `wan_alpha/LICENSE`.
