use super::*;
use candle_nn::{Init, VarMap};
use serde_json::json;
use std::fs;

fn checkpoint(dir: &Path, cfg: Value, vars: &VarMap) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), cfg.to_string())?;
    vars.save(dir.join("model.safetensors"))?;
    Ok(())
}

// Serialize real, reduced-size networks, then reload via the same entry point as the CLI.
fn fixture(root: &Path) -> Result<()> {
    let dir = root.join("flan-t5-large");
    let vars = VarMap::new();
    let vb = VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu);
    let t5 = json!({
        "vocab_size": 5, "d_model": 8, "d_kv": 4, "d_ff": 16, "num_layers": 1,
        "num_heads": 2, "relative_attention_num_buckets": 32, "dropout_rate": 0.,
        "layer_norm_epsilon": 1e-6, "feed_forward_proj": "gated-gelu", "initializer_factor": 1.,
        "pad_token_id": 0, "eos_token_id": 1, "is_encoder_decoder": true
    });
    vb.get_with_hints((5, 8), "shared.weight", Init::Randn { mean: 0., stdev: 0.1 })?;
    // T5 loads these scales with plain get(), which defaults to zero on a fresh VarMap.
    for name in [
        "encoder.block.0.layer.0.layer_norm.weight",
        "encoder.block.0.layer.1.layer_norm.weight",
        "encoder.final_layer_norm.weight",
    ] {
        vb.get_with_hints(8, name, Init::Const(1.))?;
    }
    T5EncoderModel::load(vb, &serde_json::from_value(t5.clone())?)?;
    checkpoint(&dir, t5, &vars)?;
    let tokenizer = json!({
        "version": "1.0", "pre_tokenizer": {"type":"WhitespaceSplit"},
        "model": {"type": "WordLevel", "unk_token": "[UNK]",
                  "vocab": {"[PAD]":0,"[UNK]":1,"<|caption|>":2,"birds":3,"wind":4}}
    });
    fs::write(dir.join("tokenizer.json"), tokenizer.to_string())?;

    let flow = flow::Flow {
        latent: 4, context: 8, dim: 8, heads: 2, pairs: 1, adapter_heads: 2, prefix: 4,
    };
    let vars = VarMap::new();
    let vb = VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu);
    vb.get_with_hints(1, "instruction_lengths", Init::Const(2.))?;
    let duration = vb.pp("content_adapter.global_duration_mlp.3");
    duration.get_with_hints((1, 8), "weight", Init::Const(0.))?;
    duration.get_with_hints(1, "bias", Init::Const(1.2f64.ln()))?;
    let text = Tensor::randn(0f32, 1., (1, 2, 8), &Device::Cpu)?;
    let latent = flow.sample(&text, 42, 1, vb)?;
    let cfg = json!({
        "model_type": "dasheng_audiogen", "sample_rate": 16000, "downsampling_ratio": 640,
        "latent_dim": 4, "content_dim": 8, "dit_embed_dim": 8, "dit_num_heads": 2,
        "dit_depth": 2, "adapter_num_heads": 2, "instruction_seq_len": 4,
        "tokenizer_max_length": 512
    });
    checkpoint(root, cfg, &vars)?;

    let decoder = codec::Decoder { dim: 4, hidden: 8, depth: 1, fft: 1280, hop: 320 };
    let vars = VarMap::new();
    let vb = VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu);
    // Zero upsampling taps would discard the entire sampled latent.
    vb.get_with_hints((4, 4, 2), "upsampler.weight", Init::Randn { mean: 0., stdev: 0.1 })?;
    vb.get_with_hints(1280, "decoder.head.istft.window", Init::Const(1.))?;
    decoder.decode(&latent, vb)?;
    let cfg = json!({
        "decoder_embed_dim": 4, "decoder_intermediate_size": 8, "decoder_depth": 1,
        "istft_n_fft": 1280, "istft_hop": 320
    });
    checkpoint(&root.join("dashengtokenizer"), cfg, &vars)
}

#[test]
fn local_caption_to_pcm() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/tiny-dasheng");
    fixture(&root)?;
    let pcm = generate(&root, "birds", 257)?;
    assert_eq!(pcm.len(), 3200);
    assert!(pcm.iter().all(|x| x.is_finite()));
    assert!(pcm.iter().any(|&x| x != 0.));
    assert_eq!(pcm, generate(&root, "<|caption|> birds", 257)?);
    assert_ne!(pcm, generate(&root, "wind", 257)?);
    Ok(())
}
