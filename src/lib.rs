//! Native single-prompt inference for mispeech/Dasheng-AudioGen.

mod codec;
mod flow;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Tensor};
#[cfg(test)]
use candle_core::Device;
use mage_inference::candle09::device;
use candle_nn::VarBuilder;
use candle_transformers::models::t5::{Config, T5EncoderModel};
use serde_json::Value;
use tokenizers::{Tokenizer, TruncationParams};

fn config(dir: &Path) -> Result<Value> {
    let path = dir.join("config.json");
    let file = std::fs::File::open(&path).with_context(|| path.display().to_string())?;
    serde_json::from_reader(file).with_context(|| path.display().to_string())
}

fn dimension(cfg: &Value, key: &str) -> Result<usize> {
    let n = cfg[key].as_u64().filter(|&n| n > 0 && n <= 65536);
    Ok(n.with_context(|| format!("invalid or missing {key}"))? as usize)
}

fn model(dir: &Path) -> Result<VarBuilder<'static>> {
    let file = dir.join("model.safetensors");
    // SAFETY: inference requires immutable checkpoint files for the duration of the run.
    unsafe { VarBuilder::from_mmaped_safetensors(&[&file], DType::F32, &device()?) }
        .with_context(|| file.display().to_string())
}

fn component(root: &Path, name: &str) -> PathBuf {
    let local = root.join(name);
    if local.is_dir() {
        local
    } else {
        root.join(name.rsplit('/').next().unwrap_or(name))
    }
}

fn encode(dir: &Path, prompt: &str, limit: usize, width: usize) -> Result<Tensor> {
    let cfg: Config = serde_json::from_value(config(dir)?)?;
    ensure!(cfg.d_model == width, "FLAN-T5 width does not match Dasheng");
    let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(anyhow::Error::from_boxed)?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: limit,
            ..Default::default()
        }))
        .map_err(anyhow::Error::from_boxed)?;
    let caption = if prompt.starts_with("<|caption|>") {
        prompt.to_owned()
    } else {
        format!("<|caption|> {prompt}")
    };
    let ids = tokenizer.encode(caption, true).map_err(anyhow::Error::from_boxed)?;
    ensure!(!ids.is_empty(), "tokenizer returned no input");
    let ids = Tensor::new(ids.get_ids(), &device()?)?.unsqueeze(0)?;
    let mut encoder = T5EncoderModel::load(model(dir)?, &cfg)?;
    Ok(encoder.forward(&ids)?)
}

/// Generate mono, 16 kHz audio from a plain caption or a Dasheng tagged prompt.
/// All checkpoint files under `root` must remain unchanged until inference finishes.
pub fn generate(root: &Path, prompt: &str, seed: u64) -> Result<Vec<f32>> {
    let prompt = prompt.trim();
    ensure!(!prompt.is_empty(), "empty prompt");
    let dasheng = if root.join("config.json").is_file() {
        root.to_owned()
    } else {
        component(root, "mispeech/Dasheng-AudioGen")
    };
    let cfg = config(&dasheng)?;
    ensure!(cfg["model_type"] == "dasheng_audiogen", "not a Dasheng checkpoint");
    ensure!(cfg["sample_rate"] == 16000 && cfg["downsampling_ratio"] == 640);
    let depth = dimension(&cfg, "dit_depth")?;
    let flow = flow::Flow {
        latent: dimension(&cfg, "latent_dim")?,
        context: dimension(&cfg, "content_dim")?,
        dim: dimension(&cfg, "dit_embed_dim")?,
        heads: dimension(&cfg, "dit_num_heads")?,
        pairs: depth / 2,
        adapter_heads: dimension(&cfg, "adapter_num_heads")?,
        prefix: dimension(&cfg, "instruction_seq_len")?,
    };
    ensure!(depth % 2 == 0 && flow.dim % (2 * flow.heads) == 0);
    ensure!(flow.context % flow.adapter_heads == 0);
    let codec_dir = component(root, "mispeech/dashengtokenizer");
    let codec_cfg = config(&codec_dir)?;
    let decoder = codec::Decoder {
        dim: dimension(&codec_cfg, "decoder_embed_dim")?,
        hidden: dimension(&codec_cfg, "decoder_intermediate_size")?,
        depth: dimension(&codec_cfg, "decoder_depth")?,
        fft: dimension(&codec_cfg, "istft_n_fft")?,
        hop: dimension(&codec_cfg, "istft_hop")?,
    };
    ensure!(decoder.dim == flow.latent && decoder.hop == 320, "incompatible codec");
    let text = encode(
        &component(root, "google/flan-t5-large"),
        prompt,
        dimension(&cfg, "tokenizer_max_length")?,
        flow.context,
    )
    .context("encoding prompt with FLAN-T5")?;
    let seed = (seed ^ (seed >> 32)) as u32;
    let latent = flow.sample(&text, seed, 25, model(&dasheng)?).context("sampling Dasheng flow")?;
    decoder.decode(&latent, model(&codec_dir)?).context("decoding audio")
}
