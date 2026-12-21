//! CCNews-only treatment preparation. The full graph is small enough to
//! materialize on this machine. Never use this as the production B4 builder.
use super::{read, DIM, N};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rinnd_core::tree::build_hub_tree;
use serde_json::json;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::Path;
use std::time::Instant;
use std::{fs, io};

const K: usize = 30;

// Grow chains of nearest unplaced neighbours. Start the next chain at
// the lowest remaining logical ID, independently of the routing sample.
fn chains<const W: usize>(graph: &[[i32; W]]) -> Vec<usize> {
    let mut used = vec![false; graph.len()];
    let mut order = Vec::with_capacity(used.len());
    for start in 0..graph.len() {
        let mut u = start;
        while !used[u] {
            used[u] = true;
            order.push(u);
            let Some(&v) = graph[u].iter().find(|&&v| !used[v as usize]) else {
                break;
            };
            u = v as usize;
        }
    }
    order
}

// Greedy maximum coverage. A seed covers itself and every row whose
// unpruned B3 top-k list contains it. Each row reduces its neighbours'
// scores just once. Stale heap keys are upper bounds, refreshed on pop.
fn cover<const W: usize>(graph: &[[i32; W]], degrees: &[usize], size: usize) -> Vec<usize> {
    let n = graph.len();
    let mut offsets = vec![0; n + 1];
    for i in 0..n {
        offsets[i + 1] = offsets[i] + degrees[i];
    }
    let mut cursor = offsets.clone();
    let mut rev = vec![0u32; n * W];
    for (u, row) in graph.iter().enumerate() {
        for &v in row {
            let slot = &mut cursor[v as usize];
            rev[*slot] = u as u32;
            *slot += 1;
        }
    }
    let mut score: Vec<_> = degrees.iter().map(|&d| d + 1).collect();
    let mut queue: BinaryHeap<_> = (0..n).map(|i| (score[i], degrees[i], Reverse(i))).collect();
    let mut covered = vec![false; n];
    let mut seeds = Vec::with_capacity(size);
    while seeds.len() < size {
        let (bound, d, Reverse(v)) = queue.pop().unwrap();
        if bound != score[v] {
            queue.push((score[v], d, Reverse(v)));
            continue;
        }
        seeds.push(v);
        let incoming = &rev[offsets[v]..offsets[v + 1]];
        for u in std::iter::once(v).chain(incoming.iter().map(|&i| i as usize)) {
            if !covered[u] {
                covered[u] = true;
                score[u] -= 1;
                for &id in &graph[u] {
                    score[id as usize] -= 1;
                }
            }
        }
    }
    seeds.sort_unstable();
    seeds
}

pub(super) fn plan(b4: &Path, out: &Path) -> io::Result<()> {
    let source = b4.join("native-sq4/index");
    let m: serde_json::Value = serde_json::from_slice(&fs::read(source.join("manifest.json"))?)?;
    let count = m["routing_rows"].as_u64().unwrap() as usize;
    assert!((1..N).contains(&count));
    let graph = read::<i64>(b4.join("work/global/indices.i64"), N * K)?;
    let mut degrees = vec![0usize; N];
    let graph: Vec<i32> = graph
        .into_iter()
        .map(|v| {
            assert!((0..N as i64).contains(&v));
            degrees[v as usize] += 1;
            v as i32
        })
        .collect();
    let graph = graph.as_chunks::<K>().0;
    let data = read::<f32>(
        source.join("rows.f32"),
        m["files"]["rows.f32"]["bytes"].as_u64().unwrap() as usize / 4,
    )?;
    let start = Instant::now();
    let order = chains(graph);
    fs::write(out.join("chain.u64"), bytemuck::cast_slice(&order))?;
    println!(
        "{}",
        json!({"stage":"chains","seconds":start.elapsed().as_secs_f64()})
    );
    for name in ["band", "uniform", "cover", "full"] {
        let start = Instant::now();
        let ids: Vec<usize> = match name {
            "band" => (0..count)
                .map(|j| {
                    (j * N / count..(j + 1) * N / count)
                        .max_by_key(|&i| (degrees[i], Reverse(i)))
                        .unwrap()
                })
                .collect(),
            "uniform" => {
                let mut ids: Vec<_> = (0..N).collect();
                ids.shuffle(&mut ChaCha8Rng::seed_from_u64(42));
                ids.truncate(count);
                ids.sort_unstable();
                ids
            }
            "cover" => cover(graph, &degrees, count),
            _ => (0..N).collect(),
        };
        let selection = start.elapsed().as_secs_f64();
        let mut chosen = vec![false; N];
        let mut sample = Vec::with_capacity(ids.len() * DIM);
        let mut votes = Vec::new();
        for (j, &id) in ids.iter().enumerate() {
            chosen[id] = true;
            sample.extend_from_slice(&data[id * DIM..(id + 1) * DIM]);
            // Use the same cap and tie order as B4 for every selector.
            votes.extend(std::iter::repeat_n(j as i32, degrees[id].min(256)));
        }
        let covered = graph
            .iter()
            .enumerate()
            .filter(|(i, row)| chosen[*i] || row.iter().any(|&v| chosen[v as usize]))
            .count();
        let start = Instant::now();
        let tree = build_hub_tree(&sample, ids.len(), DIM, &votes, 48, 200, true);
        let seconds = start.elapsed().as_secs_f64();
        let seeds: Vec<_> = tree
            .indices
            .iter()
            .map(|&j| ids[j as usize] as u64)
            .collect();
        let dir = out.join(name);
        fs::create_dir(&dir)?;
        fs::write(
            dir.join("planes.f32"),
            bytemuck::cast_slice(&tree.hyperplanes),
        )?;
        fs::write(dir.join("bias.f32"), bytemuck::cast_slice(&tree.offsets))?;
        fs::write(
            dir.join("children.i32"),
            bytemuck::cast_slice(&tree.children),
        )?;
        fs::write(dir.join("seeds.u64"), bytemuck::cast_slice(&seeds))?;
        println!(
            "{}",
            json!({"stage":"routing","route":name,"seeds":ids.len(),"nodes":tree.n_nodes,"covered":covered,"selection_s":selection,"tree_s":seconds,"peak_rss":super::high_water()})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn covering_and_chaining_respect_edge_direction() {
        let g = [[2, 1], [2, 0], [1, 0], [2, 4], [3, 2], [4, 3]];
        let degrees = [2, 2, 4, 2, 2, 0];
        assert_eq!(cover(&g, &degrees, 2), [2, 3]);
        assert_eq!(chains(&g), [0, 2, 1, 3, 4, 5]);
    }
}
