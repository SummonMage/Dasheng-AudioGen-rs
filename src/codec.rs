use anyhow::{Result, ensure};
use candle_core::Tensor;
use candle_nn::{Conv1dConfig, Module, VarBuilder, conv1d, layer_norm};
use mage_inference::candle09::{dense as linear, matmul};
use rustfft::{FftPlanner, num_complex::Complex32};

/// Vocos "same" padding: normalized overlap-add with a periodic Hann window.
fn synthesize(frames: &[Vec<f32>], window: &[f32], hop: usize) -> Result<Vec<f32>> {
    let n = window.len();
    ensure!(n >= hop && hop > 0 && n % 2 == 0 && !frames.is_empty());
    let pad = (n - hop) / 2;
    let len = frames.len() * hop;
    let mut y = vec![0.; len + n - hop];
    let mut envelope = vec![0.; y.len()];
    let fft = FftPlanner::new().plan_fft_inverse(n);
    let mut bins = vec![Complex32::default(); n];
    for (t, frame) in frames.iter().enumerate() {
        ensure!(frame.len() == n + 2);
        let (mag, phase) = frame.split_at(n / 2 + 1);
        for k in 0..=n / 2 {
            bins[k] = Complex32::from_polar(mag[k].exp().min(100.), phase[k]);
            if k > 0 && k < n / 2 {
                bins[n - k] = bins[k].conj();
            }
        }
        fft.process(&mut bins);
        for (j, &w) in window.iter().enumerate() {
            y[t * hop + j] += bins[j].re * w / n as f32;
            envelope[t * hop + j] += w * w;
        }
    }
    for i in pad..pad + len {
        ensure!(envelope[i] > 1e-11, "invalid ISTFT window");
        y[i] /= envelope[i];
    }
    Ok(y[pad..pad + len].to_vec())
}

pub(crate) struct Decoder {
    pub dim: usize,
    pub hidden: usize,
    pub depth: usize,
    pub fft: usize,
    pub hop: usize,
}

impl Decoder {
    /// Input layout: [1, latent frames, channels]. No acoustic encoder required.
    pub fn decode(&self, latent: &Tensor, vb: VarBuilder) -> Result<Vec<f32>> {
        let d = self.dim;
        let (batch, frames, _) = latent.dims3()?;
        ensure!(batch == 1);
        // ConvTranspose1d with stride == kernel size has no overlapping taps.
        let taps = vb.get((d, d, 2), "upsampler.weight")?.reshape((d, 2 * d))?;
        let up = matmul(&latent.reshape((frames, d))?, &taps)?
            .reshape((1, frames, d, 2))?.transpose(2, 3)?
            .reshape((1, frames * 2, d))?.broadcast_add(&vb.get(d, "upsampler.bias")?)?;
        let backbone = vb.pp("decoder.backbone");
        let embed = conv1d(d, d, 7, Conv1dConfig { padding: 3, ..Default::default() }, backbone.pp("embed"))?;
        let mut x = embed.forward(&up.transpose(1, 2)?.contiguous()?)?.transpose(1, 2)?;
        x = layer_norm(d, 1e-6, backbone.pp("norm"))?.forward(&x.contiguous()?)?;
        for i in 0..self.depth {
            let block = backbone.pp("convnext").pp(i);
            let conv = conv1d(d, d, 7, Conv1dConfig { groups: d, padding: 3, ..Default::default() }, block.pp("dwconv"))?;
            let h = conv.forward(&x.transpose(1, 2)?.contiguous()?)?.transpose(1, 2)?;
            let h = layer_norm(d, 1e-6, block.pp("norm"))?.forward(&h.contiguous()?)?;
            let h = linear(d, self.hidden, block.pp("pwconv1"))?.forward(&h)?.gelu_erf()?;
            let h = linear(self.hidden, d, block.pp("pwconv2"))?.forward(&h)?;
            x = (&x + h.broadcast_mul(&block.get(d, "gamma")?)?)?;
        }
        let x = layer_norm(d, 1e-6, backbone.pp("final_layer_norm"))?.forward(&x)?;
        let head = vb.pp("decoder.head");
        let frames = linear(d, self.fft + 2, head.pp("out"))?.forward(&x)?.squeeze(0)?.to_vec2()?;
        let window = head.get(self.fft, "istft.window")?.to_vec1()?;
        synthesize(&frames, &window, self.hop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    #[test]
    fn convnext_decoder_has_two_hops_per_token() -> Result<()> {
        let decoder = Decoder { dim: 4, hidden: 8, depth: 2, fft: 8, hop: 2 };
        let vars = candle_nn::VarMap::new();
        let vb = VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu);
        vb.get_with_hints(8, "decoder.head.istft.window", candle_nn::Init::Const(1.))?;
        let x = Tensor::randn(0f32, 1., (1, 5, 4), &Device::Cpu)?;
        let pcm = decoder.decode(&x, vb)?;
        assert_eq!(pcm.len(), 20);
        assert!(pcm.iter().all(|v| v.is_finite()));
        Ok(())
    }
    #[test]
    fn overlap_add_and_normalization() -> Result<()> {
        // DC-only unit signal; two frames, FFT=4, hop=2.
        let dc = vec![4f32.ln(), f32::NEG_INFINITY, f32::NEG_INFINITY, 0., 0., 0.];
        let y = synthesize(&[dc.clone(), dc], &[0., 0.5, 1., 0.5], 2)?;
        assert_eq!(y, [2., 1., 2., 1.]);
        Ok(())
    }
}
