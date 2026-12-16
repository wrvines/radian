use radian_backend_cpu::ops::softmax_inplace;

#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            seed: 42,
        }
    }
}

/// Lightweight deterministic token sampler (greedy argmax or temperature + top-k + top-p).
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplingConfig,
    rng_state: u64,
}

impl Sampler {
    pub fn new(config: SamplingConfig) -> Self {
        let seed = if config.seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            config.seed
        };
        Self {
            config,
            rng_state: seed,
        }
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if self.config.temperature <= 0.0 {
            return argmax(logits);
        }

        let inv_temp = 1.0_f32 / self.config.temperature;
        let mut indexed: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(idx, &val)| (idx, val * inv_temp))
            .collect();

        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        let k = if self.config.top_k == 0 {
            indexed.len()
        } else {
            self.config.top_k.min(indexed.len())
        };
        indexed.truncate(k);

        let mut probs: Vec<f32> = indexed.iter().map(|(_, v)| *v).collect();
        softmax_inplace(&mut probs);

        let mut cutoff = probs.len();
        if self.config.top_p > 0.0 && self.config.top_p < 1.0 {
            let mut cumulative = 0.0_f32;
            for (i, &p) in probs.iter().enumerate() {
                cumulative += p;
                if cumulative >= self.config.top_p {
                    cutoff = i + 1;
                    break;
                }
            }
        }
        let active_probs = &probs[..cutoff];
        let total: f32 = active_probs.iter().sum();
        let draw = self.next_f32() * total;

        let mut acc = 0.0_f32;
        for (i, &p) in active_probs.iter().enumerate() {
            acc += p;
            if draw <= acc {
                return indexed[i].0 as u32;
            }
        }
        indexed[cutoff - 1].0 as u32
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let val = x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
        (val as f32) / ((1_u32 << 24) as f32)
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_stochastic_sampling_work() {
        let logits = [-1.0_f32, 3.5, 0.2, 1.1];
        let mut greedy = Sampler::new(SamplingConfig::default());
        assert_eq!(greedy.sample(&logits), 1);

        let mut stoch = Sampler::new(SamplingConfig {
            temperature: 0.7,
            top_k: 2,
            top_p: 0.9,
            seed: 123,
        });
        let tok = stoch.sample(&logits);
        assert!(tok == 1 || tok == 3);
    }
}
