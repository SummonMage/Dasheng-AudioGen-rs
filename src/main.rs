use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use hound::{SampleFormat, WavSpec, WavWriter};

/// Generate a 16 kHz mono WAV with local Dasheng-AudioGen weights.
#[derive(Parser)]
struct Args {
    /// Directory containing the Dasheng, flan-t5-large and dashengtokenizer checkpoints.
    #[arg(long, value_name = "DIR")]
    weights: PathBuf,
    #[arg(long, value_name = "TEXT")]
    prompt: String,
    #[arg(long, value_name = "N")]
    seed: u64,
    #[arg(long, value_name = "FILE.wav")]
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    let pcm = dasheng_audiogen::generate(&args.weights, &args.prompt, args.seed)?;
    ensure!(!pcm.is_empty() && pcm.iter().all(|s| s.is_finite()), "invalid audio samples");
    let spec = WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(&args.output, spec)
        .with_context(|| args.output.display().to_string())?;
    for sample in pcm {
        writer.write_sample((sample.clamp(-1., 1.) * i16::MAX as f32).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}
