//! Experimental MIPS stopping rules for matched-graph measurements.
//! All state is per workspace. No geometry or final reranking changes.
use super::{distance_bound, BoundedHeap, SearchWorkspace};
use crate::distance::affine::AffineKind;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Rule {
    #[default]
    Graph,
    Norm,
    Spread,
    Visits(usize, usize),
}

#[derive(Clone, Debug, Default)]
pub(super) struct Monitor {
    rule: Rule,
    min_rate: f32,
    total: f64,
    window: usize,
    next_check: usize,
    changes: usize,
    expanded: usize,
    scored: usize,
    stopped: bool,
}

impl Monitor {
    pub(super) fn configure_visits(&mut self, limit: usize, batch: usize) -> bool {
        if limit == 0 || !(1..=32).contains(&batch) {
            return false;
        }
        *self = Self { rule: Rule::Visits(limit, batch), ..Self::default() };
        true
    }

    pub(super) fn visits(&self) -> Option<(usize, usize)> {
        match self.rule {
            Rule::Visits(n, b) => Some((n, b)),
            _ => None,
        }
    }

    pub(super) fn finish_visits(&mut self, expanded: usize, scored: usize, stopped: bool) {
        self.expanded = expanded;
        self.scored = scored;
        self.stopped = stopped;
    }

    pub(super) fn configure(&mut self, name: &str, min_rate: f32) -> bool {
        if !min_rate.is_finite() || min_rate < 0.0 {
            return false;
        }
        let rule = match name {
            "graph" => Rule::Graph,
            "norm" => Rule::Norm,
            "spread" => Rule::Spread,
            _ => return false,
        };
        *self = Self { rule, min_rate, ..Self::default() };
        true
    }

    pub(super) fn counts(&self) -> (usize, usize, bool) {
        (self.expanded, self.scored, self.stopped)
    }

    pub(super) fn start(
        &mut self,
        width: usize,
        heap: &BoundedHeap,
        kind: AffineKind,
        query: &[f32],
        minimum: f32,
    ) -> f32 {
        if !matches!(kind, AffineKind::Mips { .. }) {
            *self = Self::default();
        }
        let window = width.div_ceil(2).max(1);
        *self =
            Self { rule: self.rule, min_rate: self.min_rate, window, next_check: window, ..Self::default() };
        if self.rule == Rule::Spread {
            self.total = heap.distance_sum();
        }
        if let (Rule::Norm, AffineKind::Mips { norm2 }) = (self.rule, kind) {
            // ||q||² + M² - 2<q,x> >= (||q|| - M)² for exact scores.
            // Approximate distances can undershoot this anchor.
            let length = query.iter().map(|v| v * v).sum::<f32>().sqrt();
            if length == 0.0 {
                return norm2;
            }
            return (length - norm2.sqrt()).powi(2);
        }
        minimum
    }

    #[inline]
    pub(super) fn radius(&self, heap: &BoundedHeap, epsilon: f32, minimum: f32, previous: f32) -> f32 {
        if self.rule == Rule::Graph {
            return distance_bound(heap, epsilon, minimum);
        }
        if !heap.is_full() || heap.is_empty() {
            return f32::INFINITY;
        }
        let worst = heap.max_distance();
        let anchor =
            if self.rule == Rule::Spread { (self.total / heap.len() as f64) as f32 } else { minimum };
        // The running mean can drop even when the worst score is tied.
        // Never reopen a region whose candidates we already discarded.
        previous.min(worst + epsilon * (worst - anchor).max(0.0))
    }

    #[inline]
    pub(super) fn inserted(&mut self, value: f32, replaced: f32) {
        self.changes += 1;
        if self.rule == Rule::Spread {
            self.total += value as f64 - replaced as f64;
        }
    }

    #[inline]
    pub(super) fn expand(&mut self, next: f32, heap: &BoundedHeap) -> bool {
        if self.min_rate > 0.0 && self.expanded == self.next_check {
            let slow = (self.changes as f32) < self.min_rate * self.window as f32;
            self.next_check += self.window;
            self.changes = 0;
            // Always give the beam a full width of expansions and keep
            // exploring as long as the next point beats its worst member.
            if self.expanded >= self.window * 2 && slow && heap.is_full() && next >= heap.max_distance() {
                self.stopped = true;
                return false;
            }
        }
        self.expanded += 1;
        true
    }

    #[inline]
    pub(super) fn record_scores(&mut self, count: usize) {
        self.scored += count;
    }
}

#[inline]
pub(super) fn consider(
    neighbor: i32,
    value: f32,
    epsilon: f32,
    minimum: f32,
    bound: &mut f32,
    workspace: &mut SearchWorkspace,
) {
    if value < *bound {
        let heap = &mut workspace.result_heap;
        let evicted = if heap.is_full() { heap.max_distance() } else { 0.0 };
        let inserted = heap.push(value, neighbor);
        workspace.seed_set.push(value, neighbor);
        if inserted {
            workspace.mips_bound.inserted(value, evicted);
            *bound = workspace.mips_bound.radius(heap, epsilon, minimum, *bound);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_is_equivariant_under_positive_affine_scores() {
        for (scale, offset) in [(1.0, 0.0), (4.0, 4096.0), (0.5, -32.0)] {
            let s = |x: f32| scale * x + offset;
            let mut monitor = Monitor::default();
            assert!(monitor.configure("spread", 0.0));
            let mut heap = BoundedHeap::new(2);
            heap.push(s(5.0), 0);
            monitor.start(2, &heap, AffineKind::Mips { norm2: 1.0 }, &[], 0.0);
            let radius = |m: &Monitor, h: &BoundedHeap, last| m.radius(h, 2.0, -100.0, last);
            assert_eq!(radius(&monitor, &heap, f32::INFINITY), f32::INFINITY);
            heap.push(s(3.0), 1);
            monitor.inserted(s(3.0), 0.0);
            let prev = radius(&monitor, &heap, f32::INFINITY);
            assert_eq!(prev, s(7.0));
            heap.push(s(1.0), 2);
            monitor.inserted(s(1.0), s(5.0));
            assert_eq!(radius(&monitor, &heap, prev), s(5.0));
            assert_eq!(monitor.total, heap.distance_sum());
            // A new outlier could otherwise increase the bound.
            heap.push(s(-8.0), 3);
            monitor.inserted(s(-8.0), s(3.0));
            assert_eq!(radius(&monitor, &heap, s(5.0)), s(5.0));
        }
    }

    #[test]
    fn progress_requires_full_beam_and_resets_between_queries() {
        let mut monitor = Monitor::default();
        assert!(!monitor.configure("graph", f32::NAN));
        assert!(!monitor.configure("invalid", 0.0));
        assert!(monitor.configure("graph", 0.1));
        let mut heap = BoundedHeap::new(2);
        let kind = AffineKind::Mips { norm2: 4.0 };
        monitor.start(2, &heap, kind, &[], 0.0);
        assert!((0..4).all(|_| monitor.expand(9.0, &heap)));
        heap.push(2.0, 0);
        heap.push(3.0, 1);
        assert!(monitor.expand(2.5, &heap));
        monitor.inserted(1.0, 3.0);
        assert!(monitor.expand(4.0, &heap));
        assert!(!monitor.expand(4.0, &heap));
        assert_eq!(monitor.counts(), (6, 0, true));
        assert!(monitor.configure("norm", 0.0));
        let anchor = monitor.start(2, &heap, kind, &[3.0, 4.0], 0.0);
        assert_eq!(anchor, 9.0);
        assert_eq!(monitor.counts(), (0, 0, false));
        assert_eq!(monitor.radius(&heap, 1.0, anchor, f32::INFINITY), 3.0);
    }
}
