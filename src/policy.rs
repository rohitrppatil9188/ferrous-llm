//! Online decisions only. No model weights, token selection or route mutation.
/// Keep the RAM eviction score separate from VRAM promotion counts. A broad
/// prompt can touch nearly every expert once, even those unlikely to be
/// needed again during generation. Age evidence in units of model forwards.
pub(crate) struct RamRanks {
    recent: Vec<u32>,
    steps: usize,
    interval: usize,
    increment: u32,
}

impl RamRanks {
    pub(crate) fn new(total: usize) -> Option<Self> {
        if !(1..=262144).contains(&total) {
            return None;
        }
        Some(Self {
            recent: vec![0; total],
            steps: 0,
            interval: 0,
            increment: 0,
        })
    }

    pub(crate) fn begin(&mut self, slots: usize, decode: bool) {
        let pct = slots.saturating_mul(100) / self.recent.len();
        let interval = match pct {
            0..=31 => 8,
            32..=54 => 12,
            _ => 0,
        };
        if interval == 0 {
            if self.interval != 0 {
                self.recent.fill(0);
                self.steps = 0;
            }
        } else {
            if self.steps >= interval {
                for score in &mut self.recent {
                    *score >>= 1;
                }
                self.steps = 0;
            }
            self.steps += 1;
        }
        self.interval = interval;
        self.increment = if decode { 64 } else { 8 };
    }

    #[inline]
    pub(crate) fn record(&mut self, index: usize) {
        if self.interval != 0 {
            self.recent[index] += self.increment;
        }
    }

    pub(crate) fn active(&self) -> Option<&[u32]> {
        (self.interval != 0).then_some(&self.recent)
    }
}

#[test]
fn shift_ram_priority_when_the_topic_changes() {
    assert!(RamRanks::new(0).is_none());
    assert!(RamRanks::new(262145).is_none());
    let mut r = RamRanks::new(100).unwrap();
    r.begin(55, true);
    r.record(0);
    assert!(r.active().is_none());
    for step in 0..8 {
        r.begin(31, step != 0);
        r.record(0);
    }
    assert_eq!(r.active().unwrap()[0], 8 + 7 * 64);
    for _ in 0..4 {
        r.begin(31, true);
        r.record(1);
    }
    assert_eq!(&r.active().unwrap()[..2], &[228, 256]);
    r.begin(80, false);
    assert!(r.active().is_none());
    for _ in 0..12 {
        r.begin(54, false);
        r.record(99);
    }
    assert_eq!(r.active().unwrap()[99], 96);
    r.begin(32, true);
    assert_eq!(r.active().unwrap()[99], 48);
    assert_eq!(r.active().unwrap()[1], 0);
}

#[derive(Default)]
pub(crate) struct Trial {
    normal_ns: f64,
    samples: usize,
    span: usize,
    pub(crate) stopped: bool,
    pub(crate) attempts: usize,
    pub(crate) accepted: usize,
    pub(crate) drafted: usize,
    pub(crate) verify_ns: u128,
}
impl Trial {
    pub(crate) fn plain(&mut self, elapsed: u128) {
        self.samples += 1;
        self.normal_ns = if self.samples == 1 {
            elapsed as f64
        } else {
            0.8 * self.normal_ns + 0.2 * elapsed as f64
        };
    }
    pub(crate) fn limit(&self, batch: usize, capacity: usize, remain: usize, room: bool) -> usize {
        if !room || self.stopped || self.samples < 4 {
            return 0;
        }
        self.span
            .max(2)
            .min(4)
            .min(batch.min(capacity).min(remain).saturating_sub(1))
    }
    pub(crate) fn measured(&mut self, elapsed: u128, accepted: usize, drafted: usize) {
        self.attempts += 1;
        self.drafted += drafted;
        self.accepted += accepted;
        self.verify_ns += elapsed;
        // Elapsed includes lookup, recurrent snapshot, verification and any replay.
        let cost = elapsed as f64 / (1 + accepted) as f64;
        if cost >= self.normal_ns || accepted == 0 {
            self.stopped = true;
        } else if accepted == drafted && cost < 0.9 * self.normal_ns {
            self.span = (drafted + 1).min(4);
        } else {
            self.span = 2;
        }
    }
}

// Frequency of the target given an expert one or two layers earlier. Each row
// ages independently. At 48x128 this uses ~1.5 MiB; larger layouts can opt out.
pub(crate) struct Hints {
    width: usize,
    edges: Vec<u8>,
    totals: Vec<u8>,
    history: [Vec<usize>; 2],
    scratch: Vec<usize>,
    next: usize,
    trials: u32,
    hits: u32,
    wait_ns: u128,
    total_ns: u128,
    cooldown: u32,
}
impl Hints {
    pub(crate) fn new(layers: usize, width: usize) -> Option<Self> {
        if !(1..=256).contains(&width) || layers < 2 {
            return None;
        }
        let rows = layers.checked_mul(width)?.checked_mul(2)?;
        let n = rows.checked_mul(width)?;
        if n > 4 * 1024 * 1024 {
            return None;
        }
        Some(Self {
            width,
            edges: vec![0; n],
            totals: vec![0; rows],
            history: Default::default(),
            scratch: Vec::new(),
            next: 0,
            trials: 0,
            hits: 0,
            wait_ns: 0,
            total_ns: 0,
            cooldown: 0,
        })
    }
    pub(crate) fn observe(&mut self, l: usize, selected: impl Iterator<Item = usize>) {
        if self.next != l {
            for h in &mut self.history {
                h.clear()
            }
        }
        self.next = l + 1;
        self.history.swap(0, 1);
        let mut current = std::mem::take(&mut self.history[0]);
        // Older sources are still needed until the two-hop table is updated.
        self.scratch.clear();
        self.scratch.extend(selected);
        for (lag, seen) in [&self.history[1], &current].into_iter().enumerate() {
            for &e in seen {
                let r = (2 * l + lag) * self.width + e;
                let row = &mut self.edges[r * self.width..(r + 1) * self.width];
                if self.totals[r] >= 128 {
                    self.totals[r] /= 2;
                    row.iter_mut().for_each(|v| *v /= 2);
                }
                self.totals[r] += 1;
                for &id in &self.scratch {
                    row[id] += 1
                }
            }
        }
        std::mem::swap(&mut current, &mut self.scratch);
        self.history[0] = current;
        self.cooldown = self.cooldown.saturating_sub(1);
    }
    pub(crate) fn ready(&self) -> bool {
        self.cooldown == 0
    }
    pub(crate) fn confidence(&self, id: usize) -> u32 {
        if id >= self.width || 2 * self.next * self.width >= self.totals.len() {
            return 0;
        }
        let mut yes = 0;
        let mut all = 0;
        for (lag, seen) in self.history.iter().enumerate() {
            for &e in seen {
                let r = (2 * self.next + lag) * self.width + e;
                if self.totals[r] >= 4 {
                    yes += self.edges[r * self.width + id] as u32;
                    all += self.totals[r] as u32;
                }
            }
        }
        if all < 8 { 0 } else { 100 * yes / all }
    }
    pub(crate) fn feedback(&mut self, hits: u32, tries: u32, wait: u128, elapsed: u128) {
        self.trials += tries;
        self.hits += hits;
        self.wait_ns += wait;
        self.total_ns += elapsed;
        if self.trials >= 12 {
            // A correct lookahead still has to overlap useful work.
            if self.hits * 4 < self.trials * 3 || self.wait_ns * 10 > self.total_ns * 9 {
                self.cooldown = 256;
            }
            self.trials = 0;
            self.hits = 0;
            self.wait_ns = 0;
            self.total_ns = 0;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learn_two_hop_without_changing_routes() {
        let mut p = Hints::new(4, 8).unwrap();
        for i in 0..300 {
            let a = i % 2;
            p.observe(0, [a].into_iter());
            p.observe(1, [2].into_iter());
            if i > 20 {
                assert!(p.confidence(3 + a) > p.confidence(4 - a))
            }
            p.observe(2, [3 + a].into_iter());
        }
        p.observe(0, [6].into_iter());
        assert_eq!(p.confidence(3), 0);
        p.observe(3, [5].into_iter());
        assert_eq!(p.confidence(1), 0);
    }
    #[test]
    fn poor_precision_or_overlap_pauses_io() {
        assert!(Hints::new(0, 32).is_none());
        assert!(Hints::new(128, 256).is_none());
        assert!(Hints::new(32, 257).is_none());
        for (hits, wait, ready) in [(7, 1, false), (12, 99, false), (10, 60, true)] {
            let mut p = Hints::new(4, 8).unwrap();
            p.feedback(hits, 12, wait, 100);
            assert_eq!(p.ready(), ready);
            for _ in 0..256 {
                p.observe(0, [1].into_iter());
            }
            assert!(p.ready());
        }
    }
    #[test]
    fn bounded_verification_backoff() {
        let mut t = Trial::default();
        assert_eq!(t.limit(8, 512, 15, true), 0);
        for _ in 0..4 {
            t.plain(100);
        }
        assert_eq!(t.limit(8, 512, 15, false), 0);
        assert_eq!(t.limit(8, 1, 15, true), 0);
        assert_eq!(t.limit(8, 512, 1, true), 0);
        assert_eq!(t.limit(1, 512, 15, true), 0);
        assert_eq!(t.limit(8, 512, 15, true), 2);
        t.measured(190, 2, 2);
        assert_eq!(t.limit(8, 512, 15, true), 3);
        t.measured(450, 3, 3);
        assert_eq!(t.limit(8, 512, 15, true), 0);
    }
}

#[derive(Default)]
pub(crate) struct ExpertStats {
    pub copies: usize,
    pub avoided: usize,
    pub submitted: usize,
    pub useful: usize,
    pub bytes: u64,
    pub wait_ns: u128,
    cpu_s: f64,
    jobs: usize,
    promotion_s: f64,
    promotions: usize,
}
impl ExpertStats {
    pub(crate) fn measure(&mut self, cpu_s: f64, jobs: usize, promotion_s: f64, promotions: usize) {
        self.cpu_s += cpu_s;
        self.jobs += jobs;
        self.promotion_s += promotion_s;
        self.promotions += promotions;
    }
    // Estimate the number of future CPU jobs needed to amortize a swap.
    // Async submission time is only a lower bound, so retain hysteresis too.
    pub(crate) fn margin(&self) -> u64 {
        if self.promotions < 8 || self.jobs == 0 || self.cpu_s <= 0.0 {
            return 2;
        }
        let transfer = self.promotion_s / self.promotions as f64;
        let saved = self.cpu_s / self.jobs as f64;
        ((transfer / saved).ceil() as u64).clamp(2, 16)
    }
}
#[test]
fn expensive_transfers_raise_threshold() {
    let mut s = ExpertStats::default();
    assert_eq!(s.margin(), 2);
    s.measure(0.1, 100, 0.05, 10);
    assert_eq!(s.margin(), 5);
    s.measure(0.0, 0, 3.0, 10);
    assert_eq!(s.margin(), 16);
}
