//! Optional greedy suffix verification. No client can opt a server into this.
//! Atomic blocks simplify cancellation and recurrent rejection. On any mismatch
//! discard the entire block and let the ordinary forward pass pick the next token.
use crate::{LlmModel, RunStats, policy::Trial};
use std::{collections::VecDeque, time::Instant};

pub(super) struct Verifier {
    pub trial: Trial,
    pub pending: VecDeque<u32>,
    pub rejected: usize,
    pub memory_skips: usize,
}

fn continuation(history: &[u32], current: u32, limit: usize) -> Vec<u32> {
    // Require a complete four-token match. Match only tokens already in
    // the input and never re-tokenize the original text. Limit the search in long sessions.
    if limit == 0 || history.len() < 7 {
        return Vec::new();
    }
    let start = history.len().saturating_sub(8192);
    let h = &history[start..];
    let prefix = &h[h.len() - 3..];
    for pos in (0..=h.len() - 5).rev() {
        if h[pos + 3] == current && &h[pos..pos + 3] == prefix {
            return h[pos + 4..(pos + 4 + limit).min(h.len())].to_vec();
        }
    }
    Vec::new()
}
fn all_match(proposal: &[u32], outputs: &[u32]) -> bool {
    outputs.len() == proposal.len() + 1 && outputs.starts_with(proposal)
}
impl Verifier {
    pub fn new() -> Self {
        Self {
            trial: Trial::default(),
            pending: VecDeque::new(),
            rejected: 0,
            memory_skips: 0,
        }
    }
    pub fn step(
        &mut self,
        model: &mut LlmModel,
        cache: &mut Vec<u32>,
        current: u32,
        batch: usize,
        remain: usize,
        free_vram: usize,
        stats: &mut RunStats,
    ) -> Result<u32, String> {
        let start = Instant::now();
        let room = free_vram >= 320 && stats.tier2_nvme_misses == 0 && model.verification_ready();
        let cap = self.trial.limit(
            batch,
            model.kv.max_seq.saturating_sub(model.kv.pos),
            remain,
            room,
        );
        let mut proposal = continuation(cache, current, cap);
        if let Some(i) = proposal.iter().position(|&id| model.tokenizer.is_stop(id)) {
            proposal.truncate(i);
        }
        if !proposal.is_empty() {
            let (free, total) = super::ram();
            if free < super::reserve(total) + 384 || !model.verification_ready() {
                self.memory_skips += 1;
                proposal.clear();
            }
        }
        if !proposal.is_empty() {
            let before = model.kv.pos;
            let mut input = vec![current];
            input.extend_from_slice(&proposal);
            let snap = model.snapshot_conv_states()?;
            let outputs = model.greedy_block(&input, stats)?;
            if all_match(&proposal, &outputs) {
                cache.extend_from_slice(&input);
                self.pending.extend(outputs.into_iter().skip(1));
                self.trial
                    .measured(start.elapsed().as_nanos(), proposal.len(), proposal.len());
                return Ok(proposal[0]);
            }
            model.rollback_kv(before);
            model.restore_conv_states(&snap)?;
            self.rejected += 1;
        }
        let next = model
            .forward_tokens(&[current], true, true, stats)?
            .0
            .ok_or("Expected greedy target output")?;
        cache.push(current);
        let elapsed = start.elapsed().as_nanos();
        if proposal.is_empty() {
            self.trial.plain(elapsed)
        } else {
            self.trial.measured(elapsed, 0, proposal.len())
        }
        Ok(next)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_verified_rows_are_emitted() {
        assert!(!all_match(&[7, 8], &[7, 8]));
        assert!(!all_match(&[7, 8], &[7, 9, 10]));
        assert!(!all_match(&[7, 8], &[3, 8, 10]));
        assert!(all_match(&[7, 8], &[7, 8, 10]));
    }
    #[test]
    fn exact_suffix_only() {
        let h = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3];
        assert_eq!(continuation(&h, 4, 2), [5, 6]);
        assert!(continuation(&h, 0, 2).is_empty());
        assert!(continuation(&h, 4, 0).is_empty());
        assert!(continuation(&[], 4, 2).is_empty());
        assert!(continuation(&[1, 0, 3, 4, 5, 6, 7, 1, 2, 3], 4, 3).is_empty());
    }
}
