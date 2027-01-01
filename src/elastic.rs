//! Physical KV capacity is independent of the advertised context limit.
//! A window is borrowed only between forwards on the CUDA owner thread.
use crate::cuda::{CudaContext, GpuBuf, MappedPinnedBuf};
use crate::tiered::VramExpertCache;

const MIB: usize = 1 << 20;
pub(crate) const INITIAL: usize = 1024;

pub(crate) struct Window<'a> {
    pub device: Vec<&'a mut GpuBuf>,
    pub host: Vec<&'a mut Vec<u16>>,
    pub pool: Option<&'a mut VramExpertCache>,
    pub capacity: &'a mut usize,
    pub pos: usize,
}

pub(crate) struct Layout {
    rows: Vec<usize>,
    cpu_rows: Vec<usize>,
    budget: usize,
    device_room: usize,
    // Only Qwen3 may exceed physical VRAM. Entries own the corresponding
    // pinned allocations; their device aliases must never go to cuMemFree.
    mapped: Vec<Option<MappedPinnedBuf>>,
    pub limit: usize,
}
pub(crate) fn target(old: usize, required: usize, limit: usize, reset: bool) -> usize {
    let next = required
        .max(INITIAL)
        .next_power_of_two()
        .min(limit.max(INITIAL.min(old)));
    if next > old || (reset && next <= old / 2) {
        next
    } else {
        old
    }
}
impl Layout {
    pub fn new(
        w: Window<'_>,
        cuda: &CudaContext,
        budget: usize,
        limit: usize,
        allow_mapped: bool,
    ) -> Result<Self, String> {
        let cap = *w.capacity;
        if cap == 0
            || w.device.iter().any(|b| b.bytes % cap != 0)
            || w.host.iter().any(|v| v.len() % cap != 0)
        {
            return Err("Unexpected cache geometry".into());
        }
        let rows = w.device.iter().map(|b| b.bytes / cap).collect::<Vec<_>>();
        let cpu_rows = w.host.iter().map(|v| v.len() / cap).collect::<Vec<_>>();
        let per_token = rows.iter().sum::<usize>();
        let fixed = cuda
            .allocated_bytes()
            .saturating_sub(w.pool.as_ref().map_or(0, |v| v.pool_bytes))
            .saturating_sub(cap * per_token);
        let max_row = rows.iter().copied().max().unwrap_or(0);
        let needed = fixed
            .saturating_add(per_token.saturating_mul(limit))
            .saturating_add(if limit > cap { max_row * limit / 2 } else { 0 });
        if needed > budget && !allow_mapped {
            let affordable =
                budget.saturating_sub(fixed) / (per_token + max_row.div_ceil(2)).max(1);
            return Err(format!(
                "Requested {limit} tokens require more GPU memory than available even with no GPU experts. Try --ctx-size {affordable} or less."
            ));
        }
        eprintln!(
            "[cache] KV {cap}/{limit} tokens, {} bytes/token on GPU, {} on CPU",
            per_token,
            cpu_rows.iter().sum::<usize>() * 2
        );
        Ok(Self {
            device_room: budget.saturating_sub(fixed),
            mapped: (0..rows.len()).map(|_| None).collect(),
            rows,
            cpu_rows,
            budget,
            limit,
        })
    }

    // Assign entire buffers, so the kernels still read contiguous FP16.
    // Leave room for one replacement at a time. This path is slower than VRAM
    // and is used only for positions that otherwise would not fit at all.
    fn device_count(&self, new: usize) -> usize {
        let mut used = 0;
        let mut extra = 0;
        for (i, row) in self.rows.iter().enumerate() {
            used += new * row;
            extra = extra.max(new * row / 2);
            if used + extra > self.device_room {
                return i;
            }
        }
        self.rows.len()
    }

    pub fn host_growth(&self, new: usize) -> usize {
        let split = self.device_count(new);
        let mut extra = 0;
        let mut total = 0;
        for (i, &row) in self.rows.iter().enumerate().skip(split) {
            let old = self.mapped[i].as_ref().map_or(0, |p| p.len);
            let bytes = new * row;
            if bytes != old {
                total += bytes.saturating_sub(old);
                extra = extra.max(old.min(bytes));
            }
        }
        total + extra
    }

    pub(crate) fn release_mapped(&mut self, cuda: &CudaContext) {
        for p in self.mapped.iter_mut().filter_map(Option::take) {
            let mut owned = p;
            owned.free_with(cuda);
        }
    }

    /// All retained rows use [position, ...] layout. On partial allocation
    /// failure the visible capacity is the smaller one, so every buffer is safe.
    /// Row strides are immutable, even when a retry sees mixed physical sizes.
    pub fn resize(
        &mut self,
        mut w: Window<'_>,
        cuda: &CudaContext,
        new: usize,
        host_spare: usize,
    ) -> Result<bool, String> {
        let old = *w.capacity;
        if new < w.pos
            || new > self.limit
            || new == 0
            || self.rows.len() != w.device.len()
            || self.cpu_rows.len() != w.host.len()
        {
            return Err("Invalid cache resize".into());
        }
        let delta_cpu = self
            .cpu_rows
            .iter()
            .zip(&w.host)
            .map(|(&n, b)| (n * new).saturating_sub(b.len()) * 2)
            .sum::<usize>();
        if delta_cpu + self.host_growth(new) > host_spare {
            return Ok(false);
        }
        let split = self.device_count(new);
        let delta = self
            .rows
            .iter()
            .zip(&w.device)
            .take(split)
            .enumerate()
            .map(|(i, (&n, b))| {
                (n * new).saturating_sub(if self.mapped[i].is_some() { 0 } else { b.bytes })
            })
            .sum::<usize>();
        // One replacement at a time limits transient memory. Never touch the
        // host control buffers referenced by CUDA graphs.
        let extra = self
            .rows
            .iter()
            .zip(&w.device)
            .take(split)
            .filter(|(n, b)| **n * new != b.bytes)
            .map(|(&n, b)| b.bytes.min(n * new))
            .max()
            .unwrap_or(0);
        let available = self
            .budget
            .saturating_sub(cuda.allocated_bytes())
            .min(cuda.mem_info()?.0.saturating_sub(256 * MIB));
        let recovered = w
            .device
            .iter()
            .enumerate()
            .skip(split)
            .filter(|(i, _)| self.mapped[*i].is_none())
            .map(|(_, b)| b.bytes)
            .sum::<usize>();
        let reclaim = (delta + extra).saturating_sub(available + recovered);
        if reclaim > 0 {
            let Some(pool) = w.pool.as_mut() else {
                return Ok(false);
            };
            if pool.pool_bytes < reclaim {
                return Ok(false);
            }
            pool.release(cuda, reclaim)?;
        }
        *w.capacity = old.min(new);
        // Free device space before allocating larger device buffers. Shrink
        // existing GPU buffers before bringing a pinned buffer back to VRAM.
        for i in (split..self.rows.len()).chain(0..split) {
            let buf = &mut *w.device[i];
            let row = self.rows[i];
            let bytes = new * row;
            let mapped = i >= split;
            if bytes == buf.bytes && mapped == self.mapped[i].is_some() {
                continue;
            }
            let (mut fresh, mut backing) = if mapped {
                let (free, total) = crate::profiler::get_system_ram_bytes();
                let floor = if total >> 20 >= 24576 { 2048 } else { 1536 };
                if free < (bytes + (floor + 256) * MIB) as u64 {
                    return Ok(false);
                }
                let Ok(p) = MappedPinnedBuf::alloc(cuda, bytes) else {
                    return Ok(false);
                };
                (
                    GpuBuf {
                        ptr: p.dev_ptr,
                        bytes,
                    },
                    Some(p),
                )
            } else {
                let Ok(p) = GpuBuf::alloc(cuda, bytes) else {
                    return Ok(false);
                };
                (p, None)
            };
            if w.pos != 0 {
                let n = w.pos * row;
                let result = match (&self.mapped[i], &mut backing) {
                    (None, None) => cuda.d2d(fresh.ptr, buf.ptr, n),
                    (None, Some(dst)) => cuda.d2h(
                        unsafe { std::slice::from_raw_parts_mut(dst.ptr, n) },
                        buf.ptr,
                    ),
                    (Some(src), None) => {
                        cuda.h2d(fresh.ptr, unsafe { std::slice::from_raw_parts(src.ptr, n) })
                    }
                    (Some(src), Some(dst)) => {
                        unsafe { std::ptr::copy_nonoverlapping(src.ptr, dst.ptr, n) };
                        Ok(())
                    }
                };
                if let Err(e) = result {
                    if let Some(mut page) = backing {
                        page.free_with(cuda)
                    } else {
                        fresh.free_with(cuda)
                    }
                    return Err(e);
                }
            }
            std::mem::swap(buf, &mut fresh);
            if let Some(mut page) = std::mem::replace(&mut self.mapped[i], backing) {
                page.free_with(cuda);
            } else {
                fresh.free_with(cuda)
            }
        }
        if split != self.rows.len() {
            eprintln!(
                "[cache] {} MiB of KV in mapped RAM",
                self.rows[split..].iter().sum::<usize>() * new / MIB
            );
        }
        for (&row, b) in self.cpu_rows.iter().zip(&mut w.host) {
            let len = row * new;
            if b.try_reserve_exact(len.saturating_sub(b.len())).is_err() {
                return Ok(false);
            }
            b.resize(len, 0);
            if new < old {
                b.shrink_to_fit();
            }
        }
        *w.capacity = new;
        if let Some(pool) = w.pool {
            let extra = self
                .budget
                .saturating_sub(cuda.allocated_bytes())
                .min(cuda.mem_info()?.0.saturating_sub(288 * MIB));
            pool.restore(cuda, extra);
            eprintln!(
                "[cache] KV {old} -> {new}, retained {} positions, GPU slots {}",
                w.pos, pool.num_slots
            );
        } else {
            eprintln!("[cache] KV {old} -> {new}, retained {} positions", w.pos);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_cuda_resize_survives_partial_failure_and_keeps_rows() {
        let Ok(cuda) = CudaContext::new(0) else {
            eprintln!("CUDA unavailable");
            return;
        };
        let mut a = GpuBuf::from_bytes(&cuda, &[13u8; 2048]).unwrap();
        let mut b = GpuBuf::from_bytes(&cuda, &[19u8; 4096]).unwrap();
        let mut host = vec![31u16; 1024];
        let mut capacity = 1024;
        macro_rules! window {
            ($pos:expr) => {
                Window {
                    device: vec![&mut a, &mut b],
                    host: vec![&mut host],
                    pool: None,
                    capacity: &mut capacity,
                    pos: $pos,
                }
            };
        }
        assert!(Layout::new(window!(0), &cuda, 4096, 64000, false).is_err());
        let mut layout = Layout::new(window!(0), &cuda, MIB, 64000, false).unwrap();
        assert!(layout.resize(window!(513), &cuda, 512, MIB).is_err());
        assert!(layout.resize(window!(0), &cuda, 64001, MIB).is_err());
        assert!(!layout.resize(window!(512), &cuda, 64000, 0).unwrap());
        cuda.limit_allocations(10240);
        assert!(!layout.resize(window!(512), &cuda, 2048, MIB).unwrap());
        assert_eq!((a.bytes, b.bytes, capacity), (4096, 4096, 1024));
        cuda.limit_allocations(MIB);
        assert!(layout.resize(window!(512), &cuda, 64000, MIB).unwrap());
        assert_eq!(
            (a.bytes, b.bytes, host.len(), capacity),
            (128000, 256000, 64000, 64000)
        );
        cuda.h2d(a.ptr + 127998, &[71, 72]).unwrap();
        let mut last = [0u8; 2];
        cuda.d2h(&mut last, a.ptr + 127998).unwrap();
        assert_eq!(last, [71, 72]);
        assert!(layout.resize(window!(512), &cuda, 1024, MIB).unwrap());
        assert_eq!(&host[..512], &[31u16; 512]);
        let mut rows = [0u8; 2048];
        cuda.d2h(&mut rows[..1024], a.ptr).unwrap();
        assert_eq!(&rows[..1024], &[13u8; 1024]);
        cuda.d2h(&mut rows, b.ptr).unwrap();
        assert_eq!(rows, [19u8; 2048]);
        let mut hybrid = Layout::new(window!(0), &cuda, 16384, 64000, true).unwrap();
        cuda.limit_allocations(16384);
        assert!(!hybrid.resize(window!(512), &cuda, 4096, 512).unwrap());
        assert!(hybrid.resize(window!(512), &cuda, 4096, MIB).unwrap());
        assert!(hybrid.mapped[0].is_none() && hybrid.mapped[1].is_some());
        assert!(hybrid.resize(window!(512), &cuda, 8192, MIB).unwrap());
        assert!(hybrid.mapped.iter().all(Option::is_some));
        assert_eq!(cuda.allocated_bytes(), 0);
        assert!(hybrid.resize(window!(512), &cuda, 1024, MIB).unwrap());
        assert!(hybrid.mapped.iter().all(Option::is_none));
        cuda.d2h(&mut rows, b.ptr).unwrap();
        assert_eq!(rows, [19u8; 2048]);
        cuda.d2h(&mut rows[..1024], a.ptr).unwrap();
        assert_eq!(&rows[..1024], &[13u8; 1024]);
        a.free_with(&cuda);
        b.free_with(&cuda);
        assert_eq!(cuda.allocated_bytes(), 0);
    }
    #[test]
    fn grows_only_when_needed_and_shrinks_only_on_reset() {
        assert_eq!(target(1024, 15, 64000, true), 1024);
        assert_eq!(target(1024, 1024, 64000, false), 1024);
        assert_eq!(target(1024, 1025, 64000, false), 2048);
        assert_eq!(target(1024, 11133, 64000, true), 16384);
        assert_eq!(target(32768, 32769, 64000, false), 64000);
        assert_eq!(target(64000, 500, 64000, false), 64000);
        assert_eq!(target(64000, 500, 64000, true), 1024);
        assert_eq!(target(256, 32, 128, true), 256);
    }
}
