//! The side of a search-tree split that a point takes, shared by the build
//! and by queries.
//!
//! A search starts from the leaf its query routes to, so every indexed point,
//! queried as itself, must route to the leaf that holds it. The build
//! therefore assigns each point the side that query routing would give it:
//! the same margin arithmetic ([`dense_margin`], or the sparse tree's), and
//! the same rule for margins that tie at zero. A tie goes to the side given
//! by a hash of the point's own values and of the node's plane: a query
//! equal to an indexed point replays that point's side, identical points
//! stay together, and distinct tied points split about evenly. (pynndescent
//! breaks build ties by the point's rank in its node and query ties at
//! random, which a query cannot replay.)

use super::builder::dot_product;

/// Margins within this of zero tie.
pub(crate) const TIE_EPS: f32 = 1e-8;

/// splitmix64's finalizer.
#[inline(always)]
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The bits of `x`, with `-0.0` as `0.0` (they compare equal).
#[inline(always)]
fn bits(x: f32) -> u64 {
    if x == 0.0 {
        0
    } else {
        x.to_bits() as u64
    }
}

/// A hash of a dense row's values.
pub(crate) fn hash_dense(values: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in values {
        h = (h ^ bits(x)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    mix(h)
}

/// A hash of a sparse row's nonzero entries; it does not depend on explicit
/// zeros.
pub(crate) fn hash_sparse(indices: &[u32], values: &[f32]) -> u64 {
    let mut h = 0x84222325cbf29ce4u64;
    for (&c, &x) in indices.iter().zip(values) {
        if x != 0.0 {
            h = (h ^ ((c as u64) << 32 | bits(x))).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    mix(h)
}

/// A node's salt, from the hash of its stored hyperplane and its offset, so
/// that a point tied at several nodes does not always take the same side.
#[inline]
pub(crate) fn node_salt(hyperplane_hash: u64, offset: f32) -> u64 {
    mix(hyperplane_hash ^ bits(offset).rotate_left(17))
}

/// The side (1 = right, positive margins) of a point with `margin`: ties go
/// by `point_hash` and `salt`, computed only when needed.
#[inline(always)]
pub(crate) fn side(margin: f32, point_hash: impl FnOnce() -> u64, salt: impl FnOnce() -> u64) -> usize {
    if margin > TIE_EPS {
        1
    } else if margin < -TIE_EPS {
        0
    } else {
        (mix(point_hash() ^ salt()) >> 63) as usize
    }
}

/// A dense point's margin, as queries compute it.
#[inline(always)]
pub(crate) fn dense_margin(point: &[f32], hyperplane: &[f32], offset: f32) -> f32 {
    dot_product(point, hyperplane) + offset
}

/// A dense point's side of a node, as queries route it.
#[inline]
pub(crate) fn dense_side(point: &[f32], hyperplane: &[f32], offset: f32) -> usize {
    side(dense_margin(point, hyperplane, offset), || hash_dense(point), || node_salt(hash_dense(hyperplane), offset))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_replay_and_split_distinct_points_evenly() {
        let (plane, offset) = ([0.0f32; 4], 0.0);
        // A point always takes the same side; -0.0 and 0.0 are one point.
        let point = [1.0f32, 0.0, 2.0, 3.0];
        let negative_zero = [1.0f32, -0.0, 2.0, 3.0];
        assert_eq!(dense_side(&point, &plane, offset), dense_side(&point, &plane, offset));
        assert_eq!(dense_side(&point, &plane, offset), dense_side(&negative_zero, &plane, offset));
        // Distinct tied points split about evenly.
        let right: usize = (0..1000).map(|i| dense_side(&[i as f32, 1.0, 2.0, 3.0], &plane, offset)).sum();
        assert!((400..600).contains(&right), "{right} of 1000 right");
        // Margins beyond the tie band go by their sign.
        assert_eq!(dense_side(&[1.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 0.0), 1);
        assert_eq!(dense_side(&[1.0, 0.0, 0.0, 0.0], &[-1.0, 0.0, 0.0, 0.0], 0.0), 0);
        // Sparse rows ignore explicit zeros.
        assert_eq!(hash_sparse(&[1, 3], &[2.0, 5.0]), hash_sparse(&[1, 2, 3], &[2.0, 0.0, 5.0]));
        assert_ne!(hash_sparse(&[1, 3], &[2.0, 5.0]), hash_sparse(&[1, 4], &[2.0, 5.0]));
    }
}
