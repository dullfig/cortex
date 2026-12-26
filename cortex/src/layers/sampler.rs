//! Token sampler — selects the next token from logit distributions.
//!
//! Supports three sampling strategies:
//! - **Greedy** (argmax): deterministic, always picks the highest logit
//! - **Top-k**: sample from the k highest-probability tokens
//! - **Top-p** (nucleus): sample from the smallest set whose cumulative
//!   probability exceeds p
//!
//! Temperature scaling is applied before any filtering. Temperature < 1.0
//! sharpens the distribution (more deterministic), > 1.0 flattens it
//! (more random).

/// Configuration for token sampling.
#[derive(Debug, Clone)]
pub struct SamplerConfig {
    /// Temperature for logit scaling. 1.0 = no change.
    pub temperature: f32,
    /// Top-k: keep only the k highest-probability tokens. 0 = disabled.
    pub top_k: usize,
    /// Top-p (nucleus): keep tokens until cumulative prob exceeds p. 1.0 = disabled.
    pub top_p: f32,
    /// Repetition penalty: logits for recently generated tokens are divided by
    /// this value (if > 1.0). 1.0 = disabled. Typical: 1.1–1.3.
    pub repetition_penalty: f32,
    /// Number of recent tokens to consider for repetition penalty.
    /// 0 = disabled (no penalty window). Defaults to
    /// [`DEFAULT_REPETITION_WINDOW`]: it used to default to 0, which made
    /// every caller's `repetition_penalty` a silent no-op (audit
    /// 2026-12-25).
    pub repetition_window: usize,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            repetition_window: DEFAULT_REPETITION_WINDOW,
        }
    }
}

/// Recent generated tokens the repetition penalty looks at by default
/// (llama.cpp's `repeat_last_n` default).
pub const DEFAULT_REPETITION_WINDOW: usize = 64;

impl SamplerConfig {
    /// Greedy (argmax) sampling.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            ..Default::default()
        }
    }

    /// Top-k sampling with temperature.
    pub fn top_k(k: usize, temperature: f32) -> Self {
        Self {
            temperature,
            top_k: k,
            ..Default::default()
        }
    }

    /// Top-p (nucleus) sampling with temperature.
    pub fn top_p(p: f32, temperature: f32) -> Self {
        Self {
            temperature,
            top_p: p,
            ..Default::default()
        }
    }
}

/// A token sampler that converts logits into token IDs.
pub struct Sampler {
    config: SamplerConfig,
    /// Simple xorshift64 RNG state.
    rng_state: u64,
    /// Ring buffer of recently generated token IDs for repetition penalty.
    recent_tokens: Vec<u32>,
}

impl Sampler {
    /// Create a sampler with the given config and RNG seed.
    pub fn new(config: SamplerConfig, seed: u64) -> Self {
        Self {
            config,
            rng_state: if seed == 0 { 1 } else { seed },
            recent_tokens: Vec::new(),
        }
    }

    /// Create a greedy (deterministic) sampler.
    pub fn greedy() -> Self {
        Self::new(SamplerConfig::greedy(), 1)
    }

    /// Apply repetition penalty once per unique token in `recent_tokens`.
    fn apply_repetition_penalty(&self, logits: &[f32]) -> Vec<f32> {
        let mut penalized = logits.to_vec();
        if self.config.repetition_penalty > 1.0 && !self.recent_tokens.is_empty() {
            let mut seen: Vec<u32> = Vec::with_capacity(self.recent_tokens.len());
            for &tok in &self.recent_tokens {
                if seen.contains(&tok) {
                    continue;
                }
                seen.push(tok);
                let idx = tok as usize;
                if idx < penalized.len() && penalized[idx].is_finite() {
                    if penalized[idx] > 0.0 {
                        penalized[idx] /= self.config.repetition_penalty;
                    } else {
                        penalized[idx] *= self.config.repetition_penalty;
                    }
                }
            }
        }
        penalized
    }

    /// Sample a token ID from the logit vector.
    ///
    /// `logits`: raw logit scores, one per vocabulary entry.
    /// Returns the selected token ID.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        self.sample_with_prob(logits).0
    }

    /// Sample a token ID directly from pre-sorted descending top-K `(token_id, logit)`
    /// candidates extracted on GPU (`topk_vocab_stage1`/`stage2`).
    ///
    /// Caller must ensure `repetition_penalty == 1.0` (or no penalty active) and
    /// `1 <= config.top_k <= candidates.len()`. Avoids transferring and sorting
    /// the full `[vocab_size]` logit vector on CPU every decode token.
    pub fn sample_top_k_candidates(&mut self, candidates: &[(u32, f32)]) -> u32 {
        assert!(!candidates.is_empty(), "top-k candidates must not be empty");
        let k = if self.config.top_k > 0 {
            self.config.top_k.min(candidates.len())
        } else {
            candidates.len()
        };
        let top = &candidates[..k];

        // Greedy or non-finite safety fallback (pick highest finite candidate,
        // falling back to NaN-safe ordering if no candidate is finite; audit
        // 2026-12-25, claude #10).
        if greedy_temperature(self.config.temperature)
            || k == 1
            || top.iter().any(|(_, v)| v.is_nan() || *v == f32::INFINITY)
            || !top.iter().any(|(_, v)| v.is_finite())
        {
            let best = top
                .iter()
                .copied()
                .filter(|(_, v)| v.is_finite())
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .or_else(|| {
                    let key = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v };
                    top.iter().copied().max_by(|a, b| key(a.1).total_cmp(&key(b.1)))
                })
                .map(|(id, _)| id)
                .unwrap_or(top[0].0);
            self.record_token(best);
            return best;
        }

        // Temperature scaling + numerically stable softmax over top-K.
        let mut probs: Vec<f32> = top.iter().map(|(_, l)| l / self.config.temperature).collect();
        softmax_inplace(&mut probs);

        // Drop zero-probability tail entries.
        let positive = probs.iter().take_while(|&&p| p > 0.0).count().max(1);
        let mut n = positive;

        // Top-p (nucleus) cutoff within the top-K candidates.
        if self.config.top_p < 1.0 {
            let mut cumulative = 0.0f32;
            for (i, &p) in probs[..n].iter().enumerate() {
                cumulative += p;
                if cumulative >= self.config.top_p {
                    n = i + 1;
                    break;
                }
            }
        }

        let total: f32 = probs[..n].iter().sum();
        let inv_total = if total > 0.0 { 1.0 / total } else { 1.0 };
        let r = self.next_f32();
        let mut cumulative = 0.0f32;
        let mut chosen = top[n - 1].0;
        for i in 0..n {
            cumulative += probs[i] * inv_total;
            if r < cumulative {
                chosen = top[i].0;
                break;
            }
        }
        self.record_token(chosen);
        chosen
    }

    /// Record a token in the recent tokens ring buffer.
    fn record_token(&mut self, token: u32) {
        if self.config.repetition_window > 0 {
            self.recent_tokens.push(token);
            if self.recent_tokens.len() > self.config.repetition_window {
                self.recent_tokens.remove(0);
            }
        }
    }

    /// Sample and also return the probability of the chosen token.
    pub fn sample_with_prob(&mut self, logits: &[f32]) -> (u32, f32) {
        assert!(!logits.is_empty(), "logits must not be empty");

        // 0. Apply repetition penalty (deduplicated per unique recent token)
        let penalized = self.apply_repetition_penalty(logits);

        // Temperature 0 (or non-finite / vanishingly small) or top_k=1:
        // pure greedy. Review #3: a tiny temperature makes `logit/temp`
        // overflow f32 -> inf -> NaN softmax; below 1e-3 sampling is
        // indistinguishable from argmax anyway, so short-circuit.
        if greedy_temperature(self.config.temperature) || self.config.top_k == 1 {
            let idx = argmax(&penalized);
            let mut probs = penalized;
            softmax_inplace(&mut probs);
            let token = idx as u32;
            self.record_token(token);
            return (token, probs[idx]);
        }

        // 1. Apply temperature
        let mut scaled: Vec<f32> = penalized.iter().map(|&l| l / self.config.temperature).collect();

        // Review #3: NaN / +inf logits (bad weights or an upstream
        // overflow) must never reach softmax/sort. Degrade to argmax, which
        // is NaN-safe. -inf is NOT corruption: it is how a mask (structured
        // output) excludes a token, and softmax gives it probability 0. Only
        // degrade if nothing finite is left to sample from.
        if scaled.iter().any(|v| v.is_nan() || *v == f32::INFINITY)
            || !scaled.iter().any(|v| v.is_finite())
        {
            let idx = argmax(&penalized);
            let mut probs = penalized;
            softmax_inplace(&mut probs);
            let token = idx as u32;
            self.record_token(token);
            return (token, probs[idx]);
        }

        // 2. Convert to probabilities via softmax
        softmax_inplace(&mut scaled);

        // 3. Filter and sample
        let token = self.sample_from_probs(&scaled);
        self.record_token(token);
        (token, scaled[token as usize])
    }

    /// Internal: sample from a probability distribution (already softmaxed).
    fn sample_from_probs(&mut self, probs: &[f32]) -> u32 {
        let mut indices: Vec<usize> = (0..probs.len()).collect();

        // 4. Apply top-k via O(V) selection + O(k log k) sort instead of O(V log V).
        let mut candidates = indices.len();
        if self.config.top_k > 0 && self.config.top_k < candidates {
            candidates = self.config.top_k;
            indices.select_nth_unstable_by(candidates - 1, |&a, &b| {
                probs[b].total_cmp(&probs[a])
            });
            indices[..candidates].sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        } else {
            indices.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        }

        // Drop zero-probability (e.g. -inf masked) tail entries so the
        // floating-point fallback below can never pick a disallowed token.
        let positive = indices[..candidates]
            .iter()
            .take_while(|&&i| probs[i] > 0.0)
            .count();
        if positive > 0 {
            candidates = positive;
        }

        // 5. Apply top-p (nucleus) filter over the top-k candidates'
        // renormalized mass (HF / llama.cpp order, and what the GPU top-k
        // path does). It used to use the full-vocab mass, so the same
        // request kept more candidates here than on the GPU (audit
        // 2026-12-25, #2).
        if self.config.top_p < 1.0 {
            let kept: f32 = indices[..candidates].iter().map(|&i| probs[i]).sum();
            let threshold = self.config.top_p * kept;
            let mut cumulative = 0.0f32;
            for i in 0..candidates {
                cumulative += probs[indices[i]];
                if cumulative >= threshold {
                    candidates = i + 1;
                    break;
                }
            }
        }

        let total: f32 = indices[..candidates].iter().map(|&i| probs[i]).sum();
        let inv_total = if total > 0.0 { 1.0 / total } else { 1.0 };

        let r = self.next_f32();
        let mut cumulative = 0.0f32;
        for &idx in &indices[..candidates] {
            cumulative += probs[idx] * inv_total;
            if r < cumulative {
                return idx as u32;
            }
        }

        indices[candidates - 1] as u32
    }

    /// Xorshift64 PRNG — returns next u64.
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    /// Returns a random f32 in [0, 1).
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

impl std::fmt::Debug for Sampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sampler({:?})", self.config)
    }
}

/// Review #3: a temperature that is zero, non-finite, or so small that
/// `logit / temperature` could overflow f32 is treated as greedy. Below
/// 1e-3 sampling is indistinguishable from argmax in practice.
fn greedy_temperature(t: f32) -> bool {
    !(t.is_finite() && t >= 1e-3)
}

/// Argmax: index of the largest value. NaN-safe (Review #3): NaN is
/// ordered as `-inf` so it can never win; `+inf` legitimately wins.
fn argmax(values: &[f32]) -> usize {
    let key = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v };
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| key(**a).total_cmp(&key(**b)))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// In-place softmax with numerical stability. Review #3: a degenerate
/// input (non-finite max, or a zero / non-finite exp-sum) yields a uniform
/// distribution instead of NaN.
fn softmax_inplace(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    if values.len() == 1 {
        values[0] = 1.0;
        return;
    }

    let max_val = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_val.is_finite() {
        let u = 1.0 / values.len() as f32;
        values.iter_mut().for_each(|v| *v = u);
        return;
    }
    let mut sum = 0.0f32;
    for v in values.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    if !(sum.is_finite() && sum > 0.0) {
        let u = 1.0 / values.len() as f32;
        values.iter_mut().for_each(|v| *v = u);
        return;
    }
    let inv_sum = 1.0 / sum;
    for v in values.iter_mut() {
        *v *= inv_sum;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Adversarial-review #3 (2026-09-02): the sampler must never panic on a
/// tiny/non-finite temperature or on non-finite logits.
#[cfg(test)]
mod review3_tests {
    use super::*;

    fn cfg(temperature: f32) -> SamplerConfig {
        SamplerConfig { temperature, top_k: 40, top_p: 0.95, ..Default::default() }
    }

    /// Structured output masks forbidden tokens with -inf. That is an
    /// exclusion (probability 0), not corruption: sampling must stay random
    /// among the allowed tokens. (A blanket "any non-finite -> argmax" made
    /// every constrained generation greedy.)
    #[test]
    fn neg_infinity_masks_exclude_but_keep_sampling() {
        let mut logits = vec![f32::NEG_INFINITY; 1000];
        for t in [3usize, 500, 777] {
            logits[t] = 1.0;
        }
        let mut seen = std::collections::HashSet::new();
        let mut s = Sampler::new(cfg(1.0), 7);
        for _ in 0..200 {
            let t = s.sample(&logits) as usize;
            assert!([3, 500, 777].contains(&t), "sampled a masked token {t}");
            seen.insert(t);
        }
        assert_eq!(seen.len(), 3, "sampling among allowed tokens must stay random");
        // NaN / +inf are still corruption: argmax fallback.
        let mut bad = vec![0.0f32; 4];
        bad[1] = f32::NAN;
        bad[2] = 5.0;
        assert_eq!(Sampler::new(cfg(1.0), 1).sample(&bad), 2);
    }

    #[test]
    fn tiny_temperature_is_greedy_not_nan() {
        // 1e-40 made logit/temp overflow to inf -> NaN softmax -> unwrap panic.
        let logits = [1.0f32, 30.0, -5.0];
        let mut s = Sampler::new(cfg(1e-40), 1);
        assert_eq!(s.sample(&logits), 1);
        let mut s = Sampler::new(cfg(f32::NAN), 1);
        assert_eq!(s.sample(&logits), 1);
    }

    #[test]
    fn non_finite_logits_do_not_panic() {
        let mut s = Sampler::new(cfg(0.7), 1);
        assert_eq!(s.sample(&[f32::NAN, 2.0, 1.0]), 1); // NaN can never win
        assert_eq!(s.sample(&[0.0, f32::INFINITY, 1.0]), 1); // +inf legitimately wins
        let t = s.sample(&[f32::NEG_INFINITY; 4]); // all -inf -> some valid index
        assert!((t as usize) < 4);
        let (t2, p) = s.sample_with_prob(&[f32::NAN, 1.0]);
        assert!((t2 as usize) < 2 && p.is_finite());
    }

    #[test]
    fn softmax_degenerate_rows_are_uniform() {
        let mut v = [f32::NEG_INFINITY; 4];
        softmax_inplace(&mut v);
        assert!(v.iter().all(|&x| (x - 0.25).abs() < 1e-6));
        let mut v = [f32::NAN, 1.0, 2.0];
        softmax_inplace(&mut v);
        assert!(v.iter().all(|x| x.is_finite()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- Argmax --

    #[test]
    fn argmax_basic() {
        assert_eq!(argmax(&[1.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[5.0, 1.0, 2.0]), 0);
        assert_eq!(argmax(&[1.0, 2.0, 5.0]), 2);
    }

    #[test]
    fn argmax_negative() {
        assert_eq!(argmax(&[-3.0, -1.0, -2.0]), 1);
    }

    #[test]
    fn argmax_single() {
        assert_eq!(argmax(&[42.0]), 0);
    }

    // -- SamplerConfig --

    #[test]
    fn config_default() {
        let c = SamplerConfig::default();
        assert_eq!(c.temperature, 1.0);
        assert_eq!(c.top_k, 0);
        assert_eq!(c.top_p, 1.0);
    }

    #[test]
    fn config_greedy() {
        let c = SamplerConfig::greedy();
        assert_eq!(c.top_k, 1);
    }

    // -- Greedy sampling --

    #[test]
    fn greedy_always_picks_max() {
        let mut sampler = Sampler::greedy();
        let logits = vec![1.0, 5.0, 3.0, 2.0];
        for _ in 0..10 {
            assert_eq!(sampler.sample(&logits), 1);
        }
    }

    #[test]
    fn greedy_zero_temperature() {
        let mut sampler = Sampler::new(
            SamplerConfig {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                ..Default::default()
            },
            42,
        );
        let logits = vec![1.0, 2.0, 10.0, 3.0];
        assert_eq!(sampler.sample(&logits), 2);
    }

    // -- Top-k sampling --

    #[test]
    fn top_k_restricts_candidates() {
        let config = SamplerConfig::top_k(2, 1.0);
        let mut sampler = Sampler::new(config, 42);
        let logits = vec![1.0, 10.0, 9.0, 0.1];

        // With top_k=2, only tokens 1 and 2 should ever be sampled
        let mut seen = std::collections::HashSet::new();
        for _ in 0..100 {
            seen.insert(sampler.sample(&logits));
        }
        assert!(
            seen.iter().all(|&t| t == 1 || t == 2),
            "top_k=2 should only sample from top 2 tokens, got: {:?}",
            seen
        );
    }

    #[test]
    fn top_k_1_is_greedy() {
        let config = SamplerConfig::top_k(1, 1.0);
        let mut sampler = Sampler::new(config, 42);
        let logits = vec![1.0, 5.0, 3.0];
        for _ in 0..10 {
            assert_eq!(sampler.sample(&logits), 1);
        }
    }

    // -- Top-p (nucleus) sampling --

    #[test]
    fn top_p_restricts_distribution() {
        // With very peaked logits and low top_p, should mostly pick the top token
        let config = SamplerConfig::top_p(0.5, 1.0);
        let mut sampler = Sampler::new(config, 42);
        // Token 2 has logit 100, so after softmax it has >99% probability
        let logits = vec![1.0, 2.0, 100.0, 1.0];
        for _ in 0..100 {
            assert_eq!(sampler.sample(&logits), 2);
        }
    }

    #[test]
    fn top_p_1_allows_all() {
        let config = SamplerConfig::top_p(1.0, 1.0);
        let mut sampler = Sampler::new(config, 42);
        // Equal logits — all tokens should eventually appear
        let logits = vec![0.0; 4];
        let mut seen = std::collections::HashSet::new();
        for _ in 0..200 {
            seen.insert(sampler.sample(&logits));
        }
        assert_eq!(seen.len(), 4, "top_p=1.0 with equal logits should sample all tokens");
    }

    // -- Temperature --

    #[test]
    fn low_temperature_sharpens() {
        // With very low temperature, should act like greedy
        let config = SamplerConfig {
            temperature: 0.01,
            top_k: 0,
            ..Default::default()
        };
        let mut sampler = Sampler::new(config, 42);
        let logits = vec![1.0, 5.0, 3.0, 2.0];
        for _ in 0..20 {
            assert_eq!(sampler.sample(&logits), 1);
        }
    }

    #[test]
    fn high_temperature_flattens() {
        // High temperature with equal-ish logits should produce variety
        let config = SamplerConfig {
            temperature: 10.0,
            top_k: 0,
            ..Default::default()
        };
        let mut sampler = Sampler::new(config, 42);
        let logits = vec![1.0, 1.1, 1.2, 1.3];
        let mut seen = std::collections::HashSet::new();
        for _ in 0..200 {
            seen.insert(sampler.sample(&logits));
        }
        assert!(seen.len() >= 3, "high temperature should produce variety");
    }

    // -- Combined top-k + top-p --

    #[test]
    fn top_k_and_top_p_combined() {
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 3,
            top_p: 0.9,
            ..Default::default()
        };
        let mut sampler = Sampler::new(config, 42);
        let logits = vec![10.0, 9.0, 8.0, 1.0, 0.5];

        let mut seen = std::collections::HashSet::new();
        for _ in 0..100 {
            seen.insert(sampler.sample(&logits));
        }
        // Should only see tokens 0, 1, 2 (top-k=3 and they dominate probability)
        assert!(
            seen.iter().all(|&t| t <= 2),
            "combined filter should restrict to top tokens, got: {:?}",
            seen
        );
    }

    // -- sample_with_prob --

    #[test]
    fn sample_with_prob_greedy() {
        let mut sampler = Sampler::greedy();
        let logits = vec![1.0, 10.0, 3.0];
        let (token, prob) = sampler.sample_with_prob(&logits);
        assert_eq!(token, 1);
        assert!(prob > 0.9, "top token should have high probability");
    }

    #[test]
    fn sample_with_prob_returns_valid_prob() {
        let config = SamplerConfig::top_k(4, 1.0);
        let mut sampler = Sampler::new(config, 42);
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let (_token, prob) = sampler.sample_with_prob(&logits);
        assert!(prob > 0.0 && prob <= 1.0, "probability should be in (0, 1]");
    }

    // -- RNG reproducibility --

    #[test]
    fn same_seed_same_sequence() {
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            ..Default::default()
        };

        let mut s1 = Sampler::new(config.clone(), 12345);
        let mut s2 = Sampler::new(config, 12345);

        let seq1: Vec<u32> = (0..20).map(|_| s1.sample(&logits)).collect();
        let seq2: Vec<u32> = (0..20).map(|_| s2.sample(&logits)).collect();
        assert_eq!(seq1, seq2);
    }

    #[test]
    fn different_seed_different_sequence() {
        let logits = vec![1.0, 1.0, 1.0, 1.0]; // uniform
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            ..Default::default()
        };

        let mut s1 = Sampler::new(config.clone(), 111);
        let mut s2 = Sampler::new(config, 222);

        let seq1: Vec<u32> = (0..20).map(|_| s1.sample(&logits)).collect();
        let seq2: Vec<u32> = (0..20).map(|_| s2.sample(&logits)).collect();
        // Extremely unlikely to be identical with different seeds on uniform dist
        assert_ne!(seq1, seq2);
    }

    // -- Edge cases --

    #[test]
    fn single_token_vocab() {
        let mut sampler = Sampler::new(SamplerConfig::default(), 42);
        assert_eq!(sampler.sample(&[5.0]), 0);
    }

    #[test]
    fn large_logit_range() {
        // Test numerical stability with huge logit differences
        let mut sampler = Sampler::greedy();
        let logits = vec![-1000.0, 1000.0, -1000.0];
        assert_eq!(sampler.sample(&logits), 1);
    }

    // -- Debug format --

    #[test]
    fn debug_format() {
        let sampler = Sampler::greedy();
        let debug = format!("{:?}", sampler);
        assert!(debug.contains("Sampler"));
    }

    #[test]
    fn repetition_penalty_applies_once_per_unique_token() {
        // Token 0 appears twice in recent_tokens: penalty 2.0 must divide
        // logit 10.0 once (→ 5.0, beating token 1 at 4.0), NOT twice (→ 2.5).
        let config = SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            repetition_penalty: 2.0,
            repetition_window: 16,
            ..Default::default()
        };
        let mut sampler = Sampler::new(config, 1);
        assert_eq!(sampler.sample(&[10.0, 1.0]), 0);
        assert_eq!(sampler.sample(&[10.0, 1.0]), 0);
        // Now token 0 is in recent_tokens twice; penalized once: 10/2 = 5 > 4.
        assert_eq!(sampler.sample(&[10.0, 4.0]), 0);
    }

    #[test]
    fn sample_with_prob_respects_neg_inf_mask_and_temperature() {
        // -inf masks must NOT trigger greedy argmax in sample_with_prob,
        // and masked tokens must never be sampled.
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 4,
            top_p: 1.0,
            ..Default::default()
        };
        let mut sampler = Sampler::new(config, 42);
        let logits = vec![f32::NEG_INFINITY, 1.0, 1.0, f32::NEG_INFINITY];
        let mut saw_1 = false;
        let mut saw_2 = false;
        for _ in 0..50 {
            let (tok, prob) = sampler.sample_with_prob(&logits);
            assert!(tok == 1 || tok == 2, "sampled masked token {tok}");
            assert!(prob > 0.0);
            if tok == 1 { saw_1 = true; }
            if tok == 2 { saw_2 = true; }
        }
        assert!(saw_1 && saw_2, "sample_with_prob should remain stochastic under -inf mask");
    }

    // Audit 2026-12-25 (#2): top_p over the top-k candidates' renormalized
    // mass, on the CPU path as on the GPU top-k path. Probabilities
    // 0.4 / 0.3 / 0.3 with top_k=2, top_p=0.5: renormalized, token 0 alone
    // holds 0.57 >= 0.5, so only token 0 may be picked. (Over the full-vocab
    // mass it held 0.4 < 0.5 and token 1 was kept too.)
    #[test]
    fn top_p_uses_top_k_renormalized_mass_on_cpu_and_gpu_paths() {
        let logits = [0.4f32.ln(), 0.3f32.ln(), 0.3f32.ln()];
        let config = SamplerConfig { temperature: 1.0, top_k: 2, top_p: 0.5, ..Default::default() };
        let mut cpu = Sampler::new(config.clone(), 7);
        let mut gpu = Sampler::new(config, 7);
        let candidates = [(0u32, logits[0]), (1, logits[1])];
        for _ in 0..200 {
            assert_eq!(cpu.sample(&logits), 0);
            assert_eq!(gpu.sample_top_k_candidates(&candidates), 0);
        }
    }

    // Audit 2026-12-25: repetition_window defaulted to 0, so a penalty set
    // through any preset or `..Default::default()` never applied.
    #[test]
    fn repetition_penalty_applies_with_default_config() {
        let config = SamplerConfig { repetition_penalty: 2.0, ..SamplerConfig::greedy() };
        let mut s = Sampler::new(config, 1);
        let logits = [3.0f32, 2.0, 0.0];
        assert_eq!(s.sample(&logits), 0);
        // Token 0 is penalized to 1.5, below token 1's 2.0.
        assert_eq!(s.sample(&logits), 1);

        // No penalty: greedy keeps picking token 0.
        let mut s = Sampler::new(SamplerConfig::greedy(), 1);
        assert_eq!(s.sample(&logits), 0);
        assert_eq!(s.sample(&logits), 0);
    }

    // Audit 2026-12-25 (claude #10): NaN / +inf in top-k candidates must not
    // beat finite candidates via `f32::total_cmp`.
    #[test]
    fn top_k_candidates_fallback_picks_highest_finite() {
        let mut s = Sampler::new(SamplerConfig::top_k(5, 0.8), 1);
        let cands = [
            (10u32, f32::NAN),
            (11, f32::INFINITY),
            (12, 2.5),
            (13, 4.0),
            (14, f32::NEG_INFINITY),
        ];
        assert_eq!(s.sample_top_k_candidates(&cands), 13);

        // If nothing is finite, NaN still cannot beat -inf.
        let all_non_finite = [(20u32, f32::NAN), (21, f32::NEG_INFINITY)];
        assert_eq!(s.sample_top_k_candidates(&all_non_finite), 21);
    }
}
