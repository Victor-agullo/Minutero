//! Conversión de la señal del dispositivo a 16 kHz mono.

use std::f64::consts::PI;

/// Cruces por cero del filtro a cada lado del centro.
const ZERO_CROSSINGS: f64 = 16.0;

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

pub fn to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks_exact(channels)
        .map(|f| f.iter().sum::<f32>() / channels as f32)
        .collect()
}

/// Remuestreador continuo (sinc con ventana de Hann, polifásico). Conserva el
/// estado entre bloques, así que no hay saltos en las uniones, y filtra lo que
/// está por encima de Nyquist para que no se convierta en ruido audible.
pub struct Resampler {
    up: usize,
    down: usize,
    half: usize,
    phases: Vec<Vec<f32>>,
    buf: Vec<f32>,
    /// Posición de la siguiente salida, en unidades de 1/`up` muestras de `buf`.
    pos: usize,
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Self {
        let g = gcd(from, to);
        let (up, down) = ((to / g) as usize, (from / g) as usize);
        let cutoff = (to as f64 / from as f64).min(1.0) * 0.95;
        let half = (ZERO_CROSSINGS / cutoff).ceil() as usize;

        let phases = (0..up)
            .map(|p| {
                let taps: Vec<f64> = (0..2 * half)
                    .map(|k| {
                        let x = k as f64 - (half - 1) as f64 - p as f64 / up as f64;
                        let sinc = if x.abs() < 1e-9 { 1.0 } else { (PI * cutoff * x).sin() / (PI * cutoff * x) };
                        sinc * (0.5 + 0.5 * (PI * x / half as f64).cos())
                    })
                    .collect();
                let gain: f64 = taps.iter().sum();
                taps.iter().map(|t| (t / gain) as f32).collect()
            })
            .collect();

        Self { up, down, half, phases, buf: vec![0.0; half - 1], pos: 0 }
    }

    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if self.up == self.down {
            return input.to_vec();
        }
        self.buf.extend_from_slice(input);
        let mut out = Vec::with_capacity(input.len() * self.up / self.down + 1);
        while self.pos / self.up + 2 * self.half <= self.buf.len() {
            let from = self.pos / self.up;
            let taps = &self.phases[self.pos % self.up];
            out.push(self.buf[from..].iter().zip(taps).map(|(s, t)| s * t).sum());
            self.pos += self.down;
        }
        let used = (self.pos / self.up).min(self.buf.len());
        self.buf.drain(..used);
        self.pos -= used * self.up;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, hz: f64, secs: f64) -> Vec<f32> {
        (0..(rate as f64 * secs) as usize)
            .map(|i| (2.0 * PI * hz * i as f64 / rate as f64).sin() as f32)
            .collect()
    }

    #[test]
    fn mono_mixes_channels() {
        assert_eq!(to_mono(&[1.0, 0.0, 0.5, 0.5], 2), vec![0.5, 0.5]);
        assert_eq!(to_mono(&[1.0, 0.2], 1), vec![1.0, 0.2]);
    }

    #[test]
    fn same_rate_is_passthrough() {
        assert_eq!(Resampler::new(16000, 16000).process(&[0.1, 0.2]), vec![0.1, 0.2]);
    }

    #[test]
    fn preserves_voice_band_at_any_block_size() {
        for rate in [8000, 44100, 48000] {
            let input = tone(rate, 440.0, 1.0);
            let whole = Resampler::new(rate, 16000).process(&input);
            let mut r = Resampler::new(rate, 16000);
            let blocks: Vec<f32> = input.chunks(441).flat_map(|b| r.process(b)).collect();
            assert_eq!(whole, blocks, "las uniones entre bloques no deben notarse");
            assert!(whole.len().abs_diff(16000) < 100, "{rate}: {}", whole.len());
            for (a, b) in whole.iter().zip(tone(16000, 440.0, 1.0)).skip(100) {
                assert!((a - b).abs() < 0.01, "{rate}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn removes_aliasing() {
        // 12 kHz no cabe en 16 kHz: sin filtro aparecería como un pitido de 4 kHz.
        let out = Resampler::new(48000, 16000).process(&tone(48000, 12000.0, 1.0));
        assert!(out[100..].iter().all(|s| s.abs() < 0.01));
    }
}
