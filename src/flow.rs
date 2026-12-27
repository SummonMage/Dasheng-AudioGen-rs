//! LayerFusionAudioDiT: tensors stay in [batch, frames, channels] layout.
use anyhow::{Result, ensure};
use candle_core::{D, Tensor};
use candle_nn::{
    Conv1dConfig, Linear, Module, VarBuilder, conv1d, layer_norm, linear, linear_no_bias,
    ops::softmax_last_dim, rotary_emb::rope,
};
use mage_inference::candle09::Linear as Projection;
use std::collections::HashMap;

// Pack each frozen attention/MLP weight once per sample. Dense execution
// keeps the original streaming behavior instead of retaining all blocks.
#[derive(Default)]
struct Projections(HashMap<String, Projection>);

impl Projections {
    fn apply(&mut self, x: &Tensor, output: usize, vb: VarBuilder, bias: bool) -> candle_core::Result<Tensor> {
        if let Some(layer) = self.0.get(&vb.prefix()) {
            return layer.forward(x);
        }
        let layer = mage_inference::candle09::linear_b(x.dim(D::Minus1)?, output, bias, vb.clone())?;
        let y = layer.forward(x)?;
        if layer.is_packed() {
            self.0.insert(vb.prefix(), layer);
        }
        Ok(y)
    }
}

#[test]
fn only_packed_projections_are_retained_across_steps() -> Result<()> {
    use candle_core::{DType, Device};

    let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
    let x = Tensor::ones((1, 2, 256), DType::F32, &Device::Cpu)?;
    let mut layers = Projections::default();
    for _ in 0..2 {
        let q = layers.apply(&x, 256, vb.pp("attn.to_q"), false)?;
        let h = layers.apply(&x, 512, vb.pp("mlp.net.0.proj"), true)?;
        let small = layers.apply(&x, 8, vb.pp("small"), true)?;
        assert_eq!(q.dims(), &[1, 2, 256]);
        assert_eq!(h.dims(), &[1, 2, 512]);
        assert_eq!(small.dims(), &[1, 2, 8]);
        assert_eq!(layers.0.len(), if mage_inference::candle09::enabled() { 2 } else { 0 });
    }
    Ok(())
}

pub(crate) struct Flow {
    pub latent: usize,
    pub context: usize,
    pub dim: usize,
    pub heads: usize,
    pub pairs: usize,
    pub adapter_heads: usize,
    pub prefix: usize,
}

fn norm(x: &Tensor, vb: VarBuilder) -> candle_core::Result<Tensor> {
    layer_norm(x.dim(D::Minus1)?, 1e-5, vb)?.forward(&x.contiguous()?)
}

fn modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> candle_core::Result<Tensor> {
    x.broadcast_mul(&(scale + 1.)?)?.broadcast_add(shift)
}

fn heads(x: &Tensor, count: usize) -> candle_core::Result<Tensor> {
    let (b, n, d) = x.dims3()?;
    x.reshape((b, n, count, d / count))?.transpose(1, 2)?.contiguous()
}

fn attend(q: Tensor, k: Tensor, v: Tensor) -> candle_core::Result<Tensor> {
    let dim = q.dim(3)?;
    let scores = (q.matmul(&k.t()?)? / (dim as f64).sqrt())?;
    softmax_last_dim(&scores)?.matmul(&v)?.transpose(1, 2)?.flatten_from(2)
}

fn attention(x: &Tensor, context: Option<&Tensor>, count: usize, vb: VarBuilder, layers: &mut Projections) -> Result<Tensor> {
    let (_, n, d) = x.dims3()?;
    let mut project = |input: &Tensor, name: &str| {
        heads(&layers.apply(input, d, vb.pp(name), false)?, count)
    };
    let kv = context.unwrap_or(x);
    let mut q = norm(&project(x, "to_q")?, vb.pp("norm_q"))?;
    let mut k = norm(&project(kv, "to_k")?, vb.pp("norm_k"))?;
    if context.is_none() {
        let inv = vb.get(d / count / 2, "rotary.inv_freq")?;
        let pos = Tensor::arange(0f32, n as f32, x.device())?.unsqueeze(1)?;
        let angle = pos.broadcast_mul(&inv)?;
        let (cos, sin) = (angle.cos()?, angle.sin()?);
        q = rope(&q, &cos, &sin)?;
        k = rope(&k, &cos, &sin)?;
    }
    let out = attend(q, k, project(kv, "to_v")?)?;
    Ok(layers.apply(&out, d, vb.pp("proj"), true)?)
}

fn timestep(sigma: f32, vb: VarBuilder, d: usize) -> Result<Tensor> {
    // The reference converts scheduler timesteps to torch.long before embedding.
    let t = (sigma * 1000.).trunc();
    let phase: Vec<_> = (0..128).map(|i| t * (-10000f32.ln() * i as f32 / 128.).exp()).collect();
    let phase = Tensor::from_vec(phase, (1, 128), vb.device())?;
    let features = Tensor::cat(&[phase.cos()?, phase.sin()?], 1)?;
    let h = linear(256, d, vb.pp("0"))?.forward(&features)?.silu()?;
    Ok(linear(d, d, vb.pp("2"))?.forward(&h)?.silu()?)
}

struct Condition {
    context: Tensor,
    aligned: Tensor,
    frames: usize,
}

impl Flow {
    // Official single-prompt inference is never time aligned. The checkpoint's
    // local duration predictor only affects aligned inputs, so its output and
    // alignment path are dead here: the model replaces them with dummy_ta_embed.
    fn condition(&self, text: &Tensor, vb: VarBuilder) -> Result<Condition> {
        let c = self.context;
        let content = linear(c, c, vb.pp("content_encoder.text_encoder.proj"))?.forward(text)?;
        let length = vb.get(1, "instruction_lengths")?.to_vec1::<f32>()?[0] as usize;
        ensure!((1..=self.prefix).contains(&length), "invalid instruction length");
        let prefix = vb.get((1, self.prefix, c), "instruction_embedding")?.narrow(1, 0, length)?;
        let adapter = vb.pp("content_adapter");
        let attn = adapter.pp("attn");
        let weight = attn.get((3 * c, c), "in_proj_weight")?;
        let bias = attn.get(3 * c, "in_proj_bias")?;
        let project = |x: &Tensor, idx: usize| -> Result<Tensor> {
            let layer = Linear::new(weight.narrow(0, idx * c, c)?, Some(bias.narrow(0, idx * c, c)?));
            Ok(heads(&layer.forward(x)?, self.adapter_heads)?)
        };
        let h = attend(project(&content, 0)?, project(&prefix, 1)?, project(&prefix, 2)?)?;
        let h = linear(c, c, attn.pp("out_proj"))?.forward(&h)?;
        let x = norm(&(h + content)?, adapter.pp("norm"))?;
        let mlp = adapter.pp("global_duration_mlp");
        let mean = linear(c, c, mlp.pp("0"))?.forward(&x.mean(1)?)?.relu()?;
        let duration = linear(c, 1, mlp.pp("3"))?.forward(&mean)?.flatten_all()?.to_vec1::<f32>()?[0];
        let frames = ((duration.exp() - 1.) * 25.).round_ties_even();
        ensure!((1.0..=1000.0).contains(&frames), "predicted length {frames} outside 1..=1000 latent frames");
        let proj = conv1d(c, c, 1, Default::default(), adapter.pp("content_proj"))?;
        let content = proj.forward(&x.transpose(1, 2)?.contiguous()?)?.transpose(1, 2)?;
        let aligned = vb.get(c, "dummy_ta_embed")?.reshape((1, 1, c))?;
        let embed = vb.pp("backbone.context_embed");
        let context = Tensor::cat(&[content.zeros_like()?, content], 0)?;
        let context = linear(c, self.dim, embed.pp("0"))?.forward(&context)?.silu()?;
        let context = linear(self.dim, self.dim, embed.pp("2"))?.forward(&context)?;
        Ok(Condition {
            context,
            aligned: Tensor::cat(&[aligned.zeros_like()?, aligned], 0)?,
            frames: frames as usize,
        })
    }

    fn block(&self, mut x: Tensor, cond: &Condition, time: &Tensor, skip: Option<Tensor>, vb: VarBuilder, layers: &mut Projections) -> Result<Tensor> {
        let d = self.dim;
        if let Some(skip) = skip {
            let both = norm(&Tensor::cat(&[x, skip], 2)?, vb.pp("skip_norm"))?;
            x = linear(d * 2, d, vb.pp("skip_linear"))?.forward(&both)?;
        }
        let ada = linear(d, 6 * d, vb.pp("adaln.time_ada"))?.forward(time)?.reshape((1, 6, d))?.chunk(6, 1)?;
        let h = modulate(&norm(&x, vb.pp("norm1"))?, &ada[0], &ada[1])?;
        let h = attention(&h, None, self.heads, vb.pp("attn"), layers)?;
        x = (&x + h.broadcast_mul(&(1. - &ada[2])?.tanh()?)?)?;
        let aligned = norm(&cond.aligned, vb.pp("ta_context_norm"))?;
        let aligned = linear_no_bias(self.context, d, vb.pp("ta_context_projection"))?.forward(&aligned)?;
        x = x.broadcast_add(&aligned)?;
        let h = norm(&x, vb.pp("norm2"))?;
        let context = norm(&cond.context, vb.pp("norm_context"))?;
        x = (&x + attention(&h, Some(&context), self.heads, vb.pp("cross_attn"), layers)?)?;
        let h = modulate(&norm(&x, vb.pp("norm3"))?, &ada[3], &ada[4])?;
        let split = layers.apply(&h, 8 * d, vb.pp("mlp.net.0.proj"), true)?.chunk(2, 2)?;
        let geglu = (&split[0] * split[1].gelu_erf()?)?;
        let h = layers.apply(&geglu, d, vb.pp("mlp.net.2"), true)?;
        Ok((x + h.broadcast_mul(&(1. - &ada[5])?)?)?)
    }

    fn velocity(&self, latent: &Tensor, cond: &Condition, sigma: f32, vb: VarBuilder, layers: &mut Projections) -> Result<Tensor> {
        let d = self.dim;
        let time = timestep(sigma, vb.pp("time_embed.mlp"), d)?;
        let patch = conv1d(self.latent, d, 1, Default::default(), vb.pp("patch_embed.proj"))?;
        let x = patch.forward(latent)?.transpose(1, 2)?;
        let mut x = Tensor::cat(&[&x, &x], 0)?;
        let mut skips = Vec::with_capacity(self.pairs);
        for i in 0..self.pairs {
            x = self.block(x, cond, &time, None, vb.pp("in_blocks").pp(i), layers)?;
            skips.push(x.clone());
        }
        x = self.block(x, cond, &time, None, vb.pp("mid_block"), layers)?;
        for (i, skip) in skips.into_iter().rev().enumerate() {
            x = self.block(x, cond, &time, Some(skip), vb.pp("out_blocks").pp(i), layers)?;
        }
        let ada = linear(d, 2 * d, vb.pp("time_ada_final"))?.forward(&time)?.reshape((1, 2, d))?.chunk(2, 1)?;
        let out = vb.pp("final_block");
        let h = modulate(&norm(&x, out.pp("norm"))?, &ada[0], &ada[1])?;
        let h = linear(d, self.latent, out.pp("linear"))?.forward(&h)?;
        let conv = conv1d(self.latent, self.latent, 3, Conv1dConfig { padding: 1, ..Default::default() }, out.pp("final_layer"))?;
        let pred = conv.forward(&h.transpose(1, 2)?.contiguous()?)?.chunk(2, 0)?;
        Ok((&pred[0] + ((&pred[1] - &pred[0])? * 5.)?)?)
    }

    pub fn sample(&self, text: &Tensor, seed: u32, steps: usize, vb: VarBuilder) -> Result<Tensor> {
        ensure!(steps > 0, "steps must be positive");
        let cond = self.condition(text, vb.clone())?;
        let noise = mage_inference::noise::Noise::new(seed).latent(self.latent * cond.frames);
        let mut x = Tensor::from_vec(noise, (1, self.latent, cond.frames), text.device())?;
        // Sway coefficient -1 simplifies to cos(pi*t/2). The terminal sigma
        // is exactly zero, so no final zero-length Euler evaluation is needed.
        let mut sigma = 1f32;
        let mut layers = Projections::default();
        for i in 1..=steps {
            let next = if i == steps { 0. } else {
                (std::f32::consts::FRAC_PI_2 * (i as f32 / steps as f32)).cos()
            };
            let velocity = self.velocity(&x, &cond, sigma, vb.pp("backbone"), &mut layers)?;
            x = (x + (velocity * (next - sigma) as f64)?)?;
            sigma = next;
        }
        Ok(x.transpose(1, 2)?.contiguous()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::{Init, VarMap};

    #[test]
    fn seeded_flow_runs_skip_blocks_and_guidance() -> Result<()> {
        let flow = Flow {
            latent: 4, context: 8, dim: 8, heads: 2, pairs: 1, adapter_heads: 2, prefix: 4,
        };
        let vars = VarMap::new();
        let vb = VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu);
        vb.get_with_hints(1, "instruction_lengths", Init::Const(2.))?;
        let duration = vb.pp("content_adapter.global_duration_mlp.3");
        duration.get_with_hints((1, 8), "weight", Init::Const(0.))?;
        duration.get_with_hints(1, "bias", Init::Const(1.2f64.ln()))?;
        let text = Tensor::randn(0f32, 1., (1, 3, 8), &Device::Cpu)?;
        let run = |seed| -> Result<Vec<f32>> {
            let x = flow.sample(&text, seed, 2, vb.clone())?;
            assert_eq!(x.dims(), [1, 5, 4]);
            Ok(x.flatten_all()?.to_vec1()?)
        };
        let x = run(42)?;
        assert!(x.iter().all(|v| v.is_finite()));
        assert_eq!(x, run(42)?);
        assert_ne!(x, run(43)?);
        Ok(())
    }
}
