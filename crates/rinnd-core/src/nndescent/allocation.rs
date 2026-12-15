//! Replay a uniform build's cumulative non-self comparison budget. This
//! is an experiment, not a production scheduler. The cap never needs
//! distances, labels, or a lookup per pair in the join kernels.
use super::CandidateSets;
use rayon::prelude::*;

#[derive(Default)]
pub(super) struct Budget {
    measure: bool,
    limits: Vec<u64>,
    carry: u64,
    policy: Policy,
}

impl Budget {
    pub(super) fn from_env() -> Self {
        let Ok(value) = std::env::var("RINND_PAIR_CAPS") else { return Self::default() };
        let mut budget = Self { measure: true, ..Self::default() };
        if value != "measure" {
            budget.policy = match std::env::var("RINND_KEEP").as_deref() {
                Ok("rare") => Policy::Rare,
                Ok("common") => Policy::Common,
                Ok("busy") => Policy::Busy,
                Ok("sparse") => Policy::Sparse,
                Err(_) => Policy::Even,
                _ => panic!("invalid budget allocation"),
            };
            budget.limits = value.split(',').map(|s| s.parse().expect("invalid comparison budget")).collect();
        }
        budget
    }

    pub(super) fn rounds(&self) -> Option<usize> {
        (!self.limits.is_empty()).then_some(self.limits.len())
    }

    pub(super) fn apply(&mut self, lists: &mut CandidateSets, round: usize, degrees: &[u8]) {
        if !self.measure {
            return;
        }
        let started = std::time::Instant::now();
        let cap = self.limits.get(round - 1).map(|x| x + self.carry);
        let (before, used, overlap) = allocate(lists, cap, self.policy, degrees);
        if let Some(limit) = cap {
            self.carry = limit - used;
        }
        eprintln!("BUDGET {before} {used} {overlap} {}", started.elapsed().as_nanos());
    }
}

#[derive(Default, Clone, Copy, PartialEq)]
enum Policy {
    #[default]
    Even,
    Rare,
    Common,
    Busy,
    Sparse,
}

// Smaller bins surrender more old partners. Use the mean clipped
// popularity of *new* endpoints, or simply the new list occupancy.
impl Policy {
    fn bin(self, new: &[i32], n: u32, degrees: &[u8]) -> usize {
        match self {
            Self::Even => 0,
            Self::Rare | Self::Common => {
                let sum: u32 = new.iter().filter(|&&id| id >= 0)
                    .map(|&id| degrees[id as usize].min(8) as u32).sum();
                let popularity = ((sum + n / 2) / n) as usize;
                if self == Self::Rare { 8 - popularity } else { popularity }
            }
            Self::Busy | Self::Sparse => {
                let occupancy = n as usize * 8 / new.len();
                if self == Self::Busy { occupancy } else { 8 - occupancy }
            }
        }
    }
}

// A slot shared between the two lists has one self comparison and
// n-1 repeats of new-new pairs. No duplicates within either heap.
#[derive(Default, Clone, Copy)]
struct Row {
    new: u32,
    shared: u32,
    cost: u32,
    bin: usize,
}

fn measure(new: &[i32], old: &[i32], policy: Policy, degrees: &[u8]) -> Row {
    let mut seen = 0u64;
    let mut n = 0;
    for &id in new {
        if id >= 0 {
            seen |= 1u64 << (id & 63);
            n += 1;
        }
    }
    if n == 0 {
        return Row::default();
    }
    let mut shared = 0u32;
    let mut count = 0;
    for (slot, &id) in old.iter().enumerate() {
        if id >= 0 {
            count += 1;
            if seen & (1u64 << (id & 63)) != 0 && new.contains(&id) {
                shared |= 1 << slot;
            }
        }
    }
    let bin = if count > 0 { policy.bin(new, n, degrees) } else { 0 };
    Row { new: n, shared, cost: n * count - shared.count_ones(), bin }
}

// For cuts of up to 50%, charge the lower half of the work twice
// the average rate and protect the upper half. Beyond 50%, spread
// the remaining cuts over the upper half. Split ties proportionally.
fn quotas(volume: &[u64; 9], total: u64, cut: u64) -> [u64; 9] {
    let mut prefix = 0;
    let mut assigned = 0;
    volume.map(|v| {
        prefix += v;
        let extra = prefix.min(total - prefix) * cut.min(total - cut);
        let next = (prefix * cut + extra) / total;
        let quota = next - assigned;
        assigned = next;
        quota
    })
}

// Deterministic stratified rounding. Distribute the requested savings in
// proportion to each block's old work, then apportion it among its rows.
// Each bin can overshoot by less than one old slot. Carry the credit to
// the next round. Keep all new slots, whose flags have already retired.
fn allocate(
    lists: &mut CandidateSets, cap: Option<u64>, policy: Policy, degrees: &[u8],
) -> (u64, u64, u64) {
    const BLOCK: usize = 4096;
    let width = lists.max_candidates;
    assert!((1..=32).contains(&width));
    let rows: Vec<_> = (0..lists.n_vertices).into_par_iter().with_min_len(1024)
        .map(|i| measure(lists.get_new(i), lists.get_old(i), policy, degrees)).collect();
    let mut fixed = 0u64;
    let mut work = 0u64;
    let mut overlap = 0u64;
    let mut blocks = Vec::new();
    for chunk in rows.chunks(BLOCK) {
        let start = work;
        for row in chunk {
            let n = row.new as u64;
            fixed += n * n.saturating_sub(1) / 2;
            work += row.cost as u64;
            overlap += row.shared.count_ones() as u64;
        }
        blocks.push((start, work));
    }
    let total = fixed + work;
    let cut = total.saturating_sub(cap.unwrap_or(total));
    if cut == 0 {
        return (total, total, overlap);
    }
    assert!(cut <= work, "budget cannot preserve the new-new frontier");
    let target = |x: u64| (x as u128 * cut as u128 / work as u128) as u64;
    let removed: u64 = lists.old_indices.par_chunks_mut(BLOCK * width)
        .zip(rows.par_chunks(BLOCK)).zip(blocks)
        .map(|((slots, chunk), (start, end))| {
            let cut = target(end) - target(start);
            if cut == 0 {
                return 0;
            }
            let mut volume = [0; 9];
            for row in chunk {
                volume[row.bin] += row.cost as u64;
            }
            let quota = quotas(&volume, end - start, cut);
            let mut removed = [0; 9];
            let mut prefix = [0; 9];
            for (row, old) in chunk.iter().zip(slots.chunks_exact_mut(width)) {
                let b = row.bin;
                prefix[b] += row.cost as u64;
                if removed[b] * volume[b] >= prefix[b] * quota[b] {
                    continue;
                }
                // The root is the worst retained draw in a full max heap.
                for (slot, id) in old.iter_mut().enumerate() {
                    if *id >= 0 {
                        let cost = row.new - ((row.shared >> slot) & 1);
                        *id = -1;
                        removed[b] += cost as u64;
                        if removed[b] * volume[b] >= prefix[b] * quota[b] {
                            break;
                        }
                    }
                }
            }
            removed.iter().sum::<u64>()
        }).sum();
    assert!(removed >= cut);
    (total, total - removed, overlap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(n: usize) -> CandidateSets {
        CandidateSets {
            n_vertices: n, max_candidates: 4,
            new_indices: vec![0, -1, 1, 2].repeat(n),
            // ID 64 collides with 0 in the membership mask.
            old_indices: vec![-1, 1, 64, 2].repeat(n),
        }
    }

    fn enumerate(lists: &CandidateSets) -> u64 {
        let mut cost = 0;
        for i in 0..lists.n_vertices {
            let new = lists.get_new(i);
            for (j, &a) in new.iter().enumerate() {
                for &b in new[j+1..].iter().chain(lists.get_old(i)) {
                    cost += u64::from(a >= 0 && b >= 0 && a != b);
                }
            }
        }
        cost
    }

    #[test]
    fn budget_excludes_self_preserves_frontier_and_obeys_bound() {
        let n = 9000;
        let original = fixture(n);
        for cap in [27000, 27001, 53127, 89999, 90000, 90001] {
            let mut lists = original.clone();
            let (before, used, overlap) = allocate(&mut lists, Some(cap), Policy::Even, &[]);
            assert_eq!((before, overlap), (90000, 18000));
            assert_eq!(lists.new_indices, original.new_indices);
            assert_eq!(used, enumerate(&lists));
            assert!(used <= cap && cap - used < 3 * 3);
            if cap >= before {
                assert_eq!(lists.old_indices, original.old_indices);
            }
        }
    }

    #[test]
    fn priorities_transfer_work_without_changing_the_cap() {
        let mut original = fixture(2);
        original.new_indices[4..].copy_from_slice(&[3, 4, 5, -1]);
        original.old_indices.copy_from_slice(&[6, 7, 8, 9, 6, 7, 8, 9]);
        let counts = [0, 0, 0, 8, 8, 8];
        for (policy, kept) in [(Policy::Rare, 0), (Policy::Common, 1)] {
            let mut lists = original.clone();
            let (_, used, _) = allocate(&mut lists, Some(18), policy, &counts);
            assert_eq!(used, 18);
            assert_eq!(lists.get_old(kept), original.get_old(kept));
            assert_eq!(lists.get_old(1 - kept), &[-1; 4]);
        }
        for cut in 0..=24 {
            let volumes = [1, 8, 0, 0, 1, 0, 5, 9, 0];
            let result = quotas(&volumes, 24, cut);
            assert_eq!(result.iter().sum::<u64>(), cut);
            assert!(result.iter().zip(volumes).all(|(&x, v)| x <= v));
        }
    }

    #[test]
    fn credit_survives_all_new_and_inactive_rows() {
        let mut budget = Budget { measure: true, limits: vec![10, 12], ..Default::default() };
        let mut first = fixture(2);
        first.old_indices.clear();
        first.new_indices[4..].fill(-1);
        budget.apply(&mut first, 1, &[]);
        assert_eq!(budget.carry, 7);
        let mut second = fixture(2);
        budget.apply(&mut second, 2, &[]);
        assert_eq!(enumerate(&second) + budget.carry, 19);
    }
}
