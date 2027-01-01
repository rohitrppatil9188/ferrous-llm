//! Optional server policy. Slot addresses never change during a forward pass.
//! Resize only on the owner thread after draining DMA and CPU jobs.
use super::*;

const MIB: usize = 1024 * 1024;

impl RamExpertCache {
    #[inline]
    pub(super) unsafe fn slot_base(&self, i: usize) -> *mut u8 {
        if self.slab_mem.is_null() {
            self.pages[i]
        } else {
            unsafe { self.slab_mem.add(i * self.slab_bytes) }
        }
    }

    /// Only occupied pages can be counted towards recoverable physical memory.
    pub(crate) fn release_for_context(&mut self, need: usize, floor: usize) -> Result<(), String> {
        let shrink = need.div_ceil(self.slab_bytes.max(1));
        let keep = self.map.len().saturating_sub(shrink).max(floor);
        if keep < self.num_slots {
            self.rebalance(keep)?;
        }
        Ok(())
    }

    pub(crate) fn populated(&self) -> usize {
        self.map.len()
    }

    /// Treat unfilled slots as future liabilities, never as additional free RAM.
    /// Use different thresholds for growth and contraction to absorb OS jitter.
    pub(crate) fn target(
        &self,
        free_mb: usize,
        reserve_mb: usize,
        cap_mb: usize,
        floor: usize,
    ) -> usize {
        let live = self.map.len() * self.slab_bytes;
        let available = free_mb.saturating_mul(MIB).saturating_add(live);
        let allowance = available.saturating_sub((reserve_mb + 384) * MIB);
        let cap = if cap_mb == 0 {
            usize::MAX
        } else {
            cap_mb.saturating_mul(MIB)
        };
        let desired = (allowance.min(cap) / self.slab_bytes.max(1))
            .min(self.max_slots)
            .max(floor.min(self.num_slots));
        let slack = allowance.abs_diff(self.total_bytes);
        if (desired < self.num_slots && (slack > 128 * MIB || free_mb < reserve_mb + 256))
            || (desired > self.num_slots && slack > 192 * MIB)
        {
            desired
        } else {
            self.num_slots
        }
    }

    /// Each elastic page owns a whole expert. Swap metadata, never copy a
    /// multi-GiB arena. A failed growth leaves all existing slots intact.
    pub(super) fn resize(&mut self, requested: usize) -> Result<(), String> {
        if !self.slab_mem.is_null()
            || self.reserved_slot.is_some()
            || !self.prefetch_reserved.is_empty()
        {
            return Err("RAM cache is fixed or still has pending transfers".into());
        }
        let n = requested.min(self.max_slots).max(16);
        self.shadow_scratch.clear();
        if n < self.slots.len() {
            let mut entries: Vec<_> = self.slots.drain(..).zip(self.pages.drain(..)).collect();
            entries
                .sort_unstable_by_key(|(s, _)| std::cmp::Reverse((s.key.is_some(), s.last_used)));
            self.map.clear();
            for (i, (s, p)) in entries.into_iter().enumerate() {
                if i < n {
                    if let Some(key) = s.key {
                        self.map.insert(key, i);
                    }
                    self.slots.push(s);
                    self.pages.push(p);
                } else {
                    unsafe { page_free(p, self.slab_bytes) }
                }
            }
        }
        while self.slots.len() < n {
            let p = page_alloc(self.slab_bytes);
            if p.is_null() {
                break;
            }
            self.pages.push(p);
            self.slots.push(RamSlot {
                key: None,
                last_used: 0,
                head_skips: [0; 3],
            });
        }
        self.num_slots = self.pages.len();
        self.total_bytes = self.num_slots * self.slab_bytes;
        Ok(())
    }

    pub(crate) fn rebalance(&mut self, target: usize) -> Result<(), String> {
        let old = self.num_slots;
        if target != old {
            self.resize(target)?;
            if old != self.num_slots {
                eprintln!(
                    "[cache] RAM slots {old} -> {} ({} populated)",
                    self.num_slots,
                    self.map.len()
                );
            }
        }
        Ok(())
    }
}

impl VramExpertCache {
    #[inline]
    pub(super) fn slot_addr(&self, slot: usize) -> CuDevicePtr {
        if self.pool_base == 0 {
            self.addresses[slot]
        } else {
            self.pool_base + (slot * self.slot_bytes) as u64
        }
    }

    pub(crate) fn available_slots(&self) -> usize {
        self.filled_slots
    }

    // Group device allocations to limit driver overhead, but keep the tail
    // reclaimable. No direct pointers into the pool survive a step boundary.
    pub(super) fn grow(&mut self, ctx: &CudaContext, count: usize) {
        debug_assert_eq!(self.pool_base, 0);
        let target = count.min(self.max_slots);
        while self.num_slots < target {
            let mut n = (target - self.num_slots).min((48 * MIB / self.slot_bytes.max(1)).max(1));
            let base = loop {
                match ctx.alloc(n * self.slot_bytes) {
                    Ok(p) => break p,
                    Err(_) if n > 1 => n /= 2,
                    Err(_) => return,
                }
            };
            self.chunks.push((base, n));
            for i in 0..n {
                self.addresses.push(base + (i * self.slot_bytes) as u64);
                self.slots.push(VramSlot {
                    key: None,
                    last_used: 0,
                    last_step_used: 0,
                });
            }
            self.num_slots += n;
            self.pool_bytes += n * self.slot_bytes;
        }
    }

    pub(crate) fn restore(&mut self, ctx: &CudaContext, bytes: usize) {
        let n = self.num_slots + bytes / self.slot_bytes.max(1);
        self.grow(ctx, n);
    }

    /// The GGUF is the backing store. Releasing a tail chunk does not write
    /// anything to disk. Indirect launch tables are rebuilt on each forward.
    pub(crate) fn release(&mut self, ctx: &CudaContext, bytes: usize) -> Result<usize, String> {
        self.sync_copy_stream(ctx)?;
        let before = self.pool_bytes;
        while before - self.pool_bytes < bytes {
            let Some((base, n)) = self.chunks.pop() else {
                break;
            };
            self.num_slots -= n;
            self.pool_bytes -= n * self.slot_bytes;
            for s in self.slots.drain(self.num_slots..) {
                if let Some(key) = s.key {
                    self.map.remove(&key);
                    self.filled_slots -= 1;
                }
            }
            self.addresses.truncate(self.num_slots);
            ctx.free(base, n * self.slot_bytes);
        }
        Ok(before - self.pool_bytes)
    }
}

impl RamExpertCache {
    // A separate aligned I/O page. It has no key, frequency or LRU position.
    // A speculative miss never consumes a live cache slot.
    pub(crate) fn prepare_prediction(&mut self) -> bool {
        if !self.slab_mem.is_null() || self.slab_bytes > 32 * MIB || self.slab_bytes == 0 {
            return false;
        }
        if self.prediction.is_null() {
            self.prediction = page_alloc(self.slab_bytes);
        }
        !self.prediction.is_null()
    }

    pub(crate) fn prediction_ptrs(&self) -> (*mut u8, usize, *mut u8, usize, *mut u8, usize) {
        assert!(!self.prediction.is_null());
        let p = self.prediction;
        unsafe {
            (
                p,
                self.gate_stride,
                p.add(self.gate_stride),
                self.up_stride,
                p.add(self.gate_stride + self.up_stride),
                self.down_stride,
            )
        }
    }

    /// The owner has joined the read and allocated the same demand slot it
    /// would have chosen without prediction. The next wave reuses its old page.
    pub(crate) fn use_prediction(&mut self, slot: usize) {
        assert!(!self.prediction.is_null());
        std::mem::swap(&mut self.prediction, &mut self.pages[slot]);
    }

    /// A redundant backing must never displace a unique expert. Keep a
    /// separate margin for a demotion, a possible prefetch, and OS jitter.
    pub(crate) fn backing_limit(&self, gpu: usize) -> usize {
        self.num_slots
            .saturating_sub(self.max_slots.saturating_sub(gpu) + 8)
            .min(48)
    }

    // Called after installing the promotion, before reserving the victim.
    // Count only distinct experts. Unfilled slots can belong to cold experts
    // after a failed growth, an early prewarm exit or a context resize.
    pub(crate) fn can_keep(&self, gpu: &VramExpertCache, pending: bool) -> bool {
        let minimum = self.max_slots.saturating_sub(gpu.filled_slots);
        let limit = self.backing_limit(gpu.filled_slots);
        let final_count = self.map.len() + usize::from(pending);
        limit > 0
            && final_count <= minimum + limit
            && final_count > minimum
            && self.unique_count(gpu) + usize::from(pending) == self.max_slots
    }

    pub(crate) fn reserve_empty(&mut self) -> Option<usize> {
        if self.reserved_slot.is_some() {
            return None;
        }
        let slot = self.slots.iter().enumerate().position(|(i, s)| {
            s.key.is_none()
                && !self.prefetch_reserved.contains(&i)
                && !self.shadow_scratch.contains(&i)
        })?;
        self.reserved_slot = Some(slot);
        Some(slot)
    }

    fn unique_count(&self, gpu: &VramExpertCache) -> usize {
        self.map.len()
            + gpu
                .map
                .keys()
                .filter(|key| !self.map.contains_key(key))
                .count()
    }

    pub(crate) fn drop_backups(&mut self, gpu: &VramExpertCache) {
        for &key in gpu.map.keys() {
            self.remove(key);
        }
    }
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    const SLOT: usize = 3 * 2 * 4096;
    #[test]
    fn prediction_is_isolated_until_demand() {
        let mut r = RamExpertCache::with_policy(16 * SLOT, 256, 256, 256, 32, true).unwrap();
        let k = |expert| ExpertKey { layer: 0, expert };
        for i in 0..16 {
            let j = r.alloc_slot(k(i), &[]);
            r.slot_mut_slices(j).0[0] = i as u8;
        }
        assert!(r.prepare_prediction());
        let (g, _, u, _, d, _) = r.prediction_ptrs();
        unsafe {
            *g.add(5) = 71;
            *u.add(4) = 72;
            *d.add(3) = 73;
        }
        assert_eq!(r.populated(), 16);
        for i in 0..16 {
            assert!(r.contains(k(i)));
            assert_eq!(r.slot_slices(i as usize).0[0], i as u8);
        }
        let j = r.alloc_slot(k(21), &[]);
        assert_eq!(j, 0);
        let old = r.slot_direct_raw_ptrs(j).0;
        r.use_prediction(j);
        r.set_head_skips(j, [5, 4, 3]);
        let (a, b, c) = r.slot_slices(j);
        assert_eq!([a[0], b[0], c[0]], [71, 72, 73]);
        assert_eq!(r.prediction_ptrs().0, old);
        assert!(r.contains(k(21)));
        assert!(!r.contains(k(0)));
    }
    #[test]
    fn reservations_exclude_scratch_and_promoted_slots() {
        let mut r = RamExpertCache::with_policy(48 * SLOT, 256, 256, 256, 60, true).unwrap();
        let key = ExpertKey {
            layer: 0,
            expert: 1,
        };
        let live = r.alloc_slot(key, &[]);
        let pf = r.alloc_prefetch_slot_lfu(&[live], &[], 0);
        let slot = r.reserve_empty().unwrap();
        assert_ne!(slot, live);
        assert_ne!(slot, pf);
        assert!(r.reserve_empty().is_none());
        r.discard_prefetched_slot(pf);
        r.commit_demoted_slot(
            slot,
            ExpertKey {
                layer: 0,
                expert: 2,
            },
            &[3; 256],
            &[5; 256],
            &[6; 256],
        );
        assert_eq!(r.slot_slices(slot).1, [5; 256]);
        assert_eq!(r.populated(), 2);
        assert_eq!(r.backing_limit(19), 0);
        assert_eq!(r.backing_limit(25), 5);
        assert_ne!(r.reserve_empty(), Some(pf));
    }
    #[test]
    fn cuda_copy_elision_requires_real_backup() {
        let Ok(ctx) = CudaContext::new(0) else {
            eprintln!("CUDA unavailable");
            return;
        };
        let mut gpu = VramExpertCache::with_policy(&ctx, 768, 256, 256, 256, 1, 32, 32, true).unwrap();
        let mut ram = RamExpertCache::with_policy(32 * SLOT, 256, 256, 256, 32, true).unwrap();
        let k = |expert| ExpertKey { layer: 0, expert };
        gpu.preload_slot(&ctx, k(0), &[7; 256], &[8; 256], &[9; 256], 1)
            .unwrap();
        gpu.begin_step(&ctx).unwrap();
        let a = ram.alloc_slot(k(0), &[]);
        let (x, y, z) = ram.slot_mut_slices(a);
        x.copy_from_slice(&[7; 256]);
        y.copy_from_slice(&[8; 256]);
        z.copy_from_slice(&[9; 256]);
        gpu.hit_counts[1] = 10;
        let moved = gpu
            .promote(&ctx, k(1), &[1; 256], &[2; 256], &[3; 256], Some(&ram), 2)
            .unwrap();
        assert_eq!(moved, (true, None, true));
        gpu.begin_step(&ctx).unwrap();
        assert!(!gpu.contains(k(0)));
        assert_eq!(ram.slot_slices(a).2, [9; 256]);
        assert!(gpu.contains(k(1)));
        gpu.hit_counts[2] = 30;
        let moved = gpu
            .promote(&ctx, k(2), &[3; 256], &[4; 256], &[5; 256], Some(&ram), 2)
            .unwrap();
        assert_eq!(moved, (true, Some(k(1)), false));
        gpu.sync_copy_stream(&ctx).unwrap();
        assert_eq!(gpu.demote_slices(256, 256, 256).2, [3; 256]);
        assert_eq!(ram.unique_count(&gpu), 2);
        assert!(!ram.can_keep(&gpu, false));
        gpu.free_with(&ctx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cuda_mixed_layers_cap_slots_without_renumbering_experts() {
        let Ok(ctx) = CudaContext::new(0) else {
            eprintln!("CUDA unavailable");
            return;
        };
        // Layers 0 and 1 are dense. The last routed layer still has ID 23.
        let last = ExpertKey { layer: 23, expert: 31 };
        for elastic in [false, true] {
            let mut c = VramExpertCache::with_policy(
                &ctx, 24 * 32 * 768, 256, 256, 256, 24, 32, 22 * 32, elastic,
            ).unwrap();
            assert_eq!(c.num_slots, 22 * 32);
            assert_eq!(c.pool_bytes, 22 * 32 * 768);
            assert!(c.preload_slot(&ctx, last, &[1; 256], &[2; 256], &[3; 256], 1).unwrap());
            c.begin_step(&ctx).unwrap();
            assert_eq!(c.record_hit(last), 2);
            if elastic {
                c.release(&ctx, 1).unwrap();
                c.restore(&ctx, 24 * 32 * 768);
                assert_eq!(c.num_slots, 22 * 32);
            }
            c.free_with(&ctx);
        }
    }

    #[test]
    fn cuda_elastic_gpu_eviction_and_regrowth() {
        let Ok(ctx) = CudaContext::new(0) else {
            eprintln!("CUDA unavailable");
            return;
        };
        let mut c = VramExpertCache::with_policy(&ctx, 4 * 768, 256, 256, 256, 1, 5, 5, true).unwrap();
        let k = ExpertKey {
            layer: 0,
            expert: 0,
        };
        assert_eq!(c.num_slots, 4);
        assert!(
            c.preload_slot(&ctx, k, &[9; 256], &[3; 256], &[7; 256], 1)
                .unwrap()
        );
        c.begin_step(&ctx).unwrap();
        let mut v = [0u8; 256];
        ctx.d2h(&mut v, c.get(k).unwrap().down).unwrap();
        assert_eq!(v, [7; 256]);
        assert_eq!(c.release(&ctx, 1).unwrap(), 4 * 768);
        assert!(c.get(k).is_none());
        assert_eq!(c.filled_slots, 0);
        c.restore(&ctx, 2 * 768);
        assert_eq!(c.num_slots, 2);
        assert!(
            c.preload_slot(&ctx, k, &[6; 256], &[4; 256], &[2; 256], 1)
                .unwrap()
        );
        c.begin_step(&ctx).unwrap();
        ctx.d2h(&mut v, c.get(k).unwrap().up).unwrap();
        assert_eq!(v, [4; 256]);
        c.release(&ctx, 2 * 768).unwrap();
    }
    // Each of the three 256-byte reads may span two 4 KiB sectors.
    const SLOT: usize = 3 * 2 * 4096;

    #[test]
    fn elastic_ram_preserves_recent_weights_and_releases_cold_slots() {
        let mut c = RamExpertCache::with_policy(40 * SLOT, 256, 256, 256, 96, true).unwrap();
        let key = |expert| ExpertKey { layer: 0, expert };
        for i in 0..40 {
            let slot = c.alloc_slot(key(i), &[]);
            c.slot_mut_slices(slot).0[0] = i as u8;
        }
        assert_eq!(c.capacity_slots(), 40);
        c.touch(key(0)).unwrap();
        c.release_for_context(24 * c.slab_bytes, 16).unwrap();
        assert_eq!(c.capacity_slots(), 16);
        assert_eq!(c.populated(), 16);
        assert!(!c.contains(key(1)));
        c.resize(200).unwrap();
        assert_eq!(c.capacity_slots(), 96);
        for i in [0, 25, 39] {
            let slot = c.touch(key(i)).unwrap();
            assert_eq!(c.slot_slices(slot).0[0], i as u8);
            assert_eq!(c.slot_direct_raw_ptrs(slot).0 as usize % 4096, 0);
        }
        let slot = c.touch(key(39)).unwrap();
        c.reserve_for_demote(slot, key(39));
        assert!(c.resize(20).is_err());
        assert_eq!(c.capacity_slots(), 96);
    }
    #[test]
    fn elastic_budget_accounts_for_cold_slots_caps_and_pressure() {
        let mut c = RamExpertCache::with_policy(32 * SLOT, 256, 256, 256, 128, true).unwrap();
        assert!(RamExpertCache::with_policy(5 * SLOT, 256, 256, 256, 128, true).is_err());
        // Simulate large blocks without allocating additional pages.
        let size = c.slab_bytes;
        c.slab_bytes = 16 * MIB;
        c.total_bytes = 32 * c.slab_bytes;
        assert_eq!(c.target(2432, 1536, 0, 16), 32);
        assert_eq!(c.target(2000, 1536, 0, 16), 16);
        assert_eq!(c.target(2000, 1536, 0, 32), 32);
        assert_eq!(c.target(5200, 1536, 1024, 16), 64);
        assert_eq!(c.target(5200, 1536, 0, 16), 128);
        c.slab_bytes = size;
    }
}
