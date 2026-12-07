//! Side-by-side latency (1 participant) or batch throughput on identical RGB frames.
use std::{error::Error, fs, hint::black_box, sync::Arc, time::Instant};
use visers_nano::{
    NanoEncoder, NanoSpinPool, StellateEncoder, StellateOutputs, StellateSpinPool, RGB_BYTES,
};

fn latency(name: &str, images: &[&[u8]], mut encode: impl FnMut(&[u8])) {
    for _ in 0..2 {
        images.iter().for_each(|rgb| encode(rgb));
    }
    let mut samples = Vec::with_capacity(images.len() * 5);
    for _ in 0..5 {
        for &rgb in images {
            let start = Instant::now();
            encode(rgb);
            samples.push(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    samples.sort_by(f64::total_cmp);
    let pct = |p| samples[(samples.len() - 1) * p / 100];
    let ips = 1000.0 * samples.len() as f64 / samples.iter().sum::<f64>();
    println!(
        "{name} samples={} p50_ms={:.6} p95_ms={:.6} p99_ms={:.6} images/s={ips:.2}",
        samples.len(),
        pct(50usize),
        pct(95usize),
        pct(99usize)
    );
}

fn throughput(name: &str, n: usize, threads: usize, mut batch: impl FnMut()) {
    for _ in 0..4 {
        batch();
    }
    let start = Instant::now();
    for _ in 0..20 {
        batch();
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{name} threads={threads} batches=20 batch_size={n} images/s={:.2}",
        (n * 20) as f64 / elapsed
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let corpus = fs::read(
        args.next()
            .ok_or("usage: compare_rgb <corpus.rgb> [participants]")?,
    )?;
    let threads: std::num::NonZeroUsize = args.next().as_deref().unwrap_or("1").parse()?;
    let threads = threads.get();
    if args.next().is_some() || corpus.is_empty() || !corpus.len().is_multiple_of(RGB_BYTES) {
        return Err(
            "expected complete 128x128 RGB frames and an optional participant count".into(),
        );
    }
    let images: Vec<_> = corpus.chunks_exact(RGB_BYTES).collect();
    let nano = Arc::new(NanoEncoder::baked()?);
    let star = Arc::new(StellateEncoder::baked()?);
    let (mut nws, mut sws) = (nano.workspace(), star.workspace());
    println!(
        "nano-v1 {}D {} / stellate-v1 all heads {}",
        nano.embedding_dim(),
        nano.backend(),
        star.backend()
    );
    if threads == 1 {
        let mut row = vec![0.0; nano.embedding_dim()];
        latency("nano-v1", &images, |rgb| {
            nano.encode_rgb(rgb, &mut nws, &mut row).unwrap();
            black_box(&row);
        });
        let mut row = StellateOutputs::default();
        latency("stellate-v1", &images, |rgb| {
            star.encode_rgb(rgb, &mut sws, &mut row).unwrap();
            black_box(&row);
        });
    } else {
        {
            let pool = NanoSpinPool::new(Arc::clone(&nano), threads);
            let mut rows = vec![0.0; images.len() * nano.embedding_dim()];
            throughput("nano-v1", images.len(), threads, || {
                pool.encode_batch(&images, &mut nws, &mut rows).unwrap();
                black_box(&rows);
            });
        }
        let pool = StellateSpinPool::new(star, threads);
        let mut rows = vec![StellateOutputs::default(); images.len()];
        throughput("stellate-v1", images.len(), threads, || {
            pool.encode_batch(&images, &mut sws, &mut rows).unwrap();
            black_box(&rows);
        });
    }
    Ok(())
}
