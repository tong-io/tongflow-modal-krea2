# tongflow-modal-krea2

Official [TongFlow](https://github.com/tong-io/tongflow) plugin. Text-to-image generation with **Krea 2 Turbo** (`krea/Krea-2-Turbo`, open-weights 12B DiT, 8-step TDM-distilled), running on a GPU via [Modal](https://modal.com).

## Capabilities

- **Image generation** (`image-gen`) — generate an image from a text prompt.

## Credentials

Add in TongFlow **Settings** (gear icon, top-right):

| Key | Required | Notes |
| --- | --- | --- |
| `MODAL_TOKEN_ID` | ✅ | Create at [modal.com/settings/tokens](https://modal.com/settings/tokens). |
| `MODAL_TOKEN_SECRET` | ✅ | Paired with `MODAL_TOKEN_ID`. |
| `HF_TOKEN` | ✅ | The `krea/Krea-2-Turbo` repo is gated: accept the [Krea 2 Community License](https://huggingface.co/krea/Krea-2-Turbo) on Hugging Face first, then use that account's token. |

On first use the plugin deploys to your Modal account automatically and caches the build.
