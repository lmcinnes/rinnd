//! Interleave the baseline and binary policies over one immutable index.
use super::*;
use rinnd_core::search::{BinaryCodes, BinaryStage};

pub(super) fn compare<D: Distance<f32>>(
    args: &Args, dump: &Dump, index: &NNDescentIndex<D>, queries: &[f32],
    codes: &AffineCodes, build: f64,
) {
    let k = args.num("k", "100");
    let nq = args.num::<usize>("nq", "1000").min(dump.n_test);
    let runs = args.num::<usize>("runs", "3");
    assert!(k > 0 && k <= dump.k_true && nq > 0 && runs > 0);
    let started = Instant::now();
    let binary = BinaryCodes::encode(&index.data, index.dim);
    let encode = started.elapsed().as_secs_f64();
    let mut policies = vec![[0usize; 3]];
    for s in args.get("binary", "").split(',') {
        let values: Vec<usize> = s.split('/').map(|x| x.parse().expect("expected integer")).collect();
        let policy: [usize; 3] = values.try_into().expect("expected width/binary_steps/sq4_steps");
        assert!(policy[0] > 0 && policy[1] > 0);
        policies.push(policy);
    }
    let mut workspace = SearchWorkspace::new(dump.n, k);
    let mut prepared = AffineQuery::default();
    for eps in args.list("eps", "0.01") {
        for cw in args.list("cw", "150,200") {
            let cw = (cw as usize).max(k);
            let mut times = vec![vec![]; policies.len()];
            let mut recall = vec![0.0; policies.len()];
            let mut found = Vec::with_capacity(nq * k);
            for run in 0..runs {
                for j in 0..policies.len() {
                    let i = (j + run) % policies.len();
                    let [bw, steps, refine] = policies[i];
                    let mut stage = (bw > 0).then(|| BinaryStage::new(&binary, bw, steps, refine));
                    found.clear();
                    let query = |q: &[f32], stage: &mut Option<BinaryStage<'_>>,
                                 prep: &mut AffineQuery, ws: &mut SearchWorkspace| {
                        codes.prepare_query(q, prep);
                        match stage {
                            Some(s) => index.query_one_binary(q, prep, codes, s, k, cw, eps, ws),
                            None => index.query_one_codes(q, prep, codes, None, k, cw, cw, eps, ws),
                        }
                    };
                    // Warm both scratch buffers outside the query timing.
                    query(&queries[..index.dim], &mut stage, &mut prepared, &mut workspace);
                    let started = Instant::now();
                    for q in queries.chunks_exact(index.dim).take(nq) {
                        found.extend(query(q, &mut stage, &mut prepared, &mut workspace).0);
                    }
                    times[i].push(started.elapsed().as_secs_f64());
                    if run == 0 {
                        recall[i] = count_hits(dump, k, &found) as f64 / (nq * k) as f64;
                    }
                }
            }
            for (i, &[bw, steps, refine]) in policies.iter().enumerate() {
                let mut elapsed = times[i].clone();
                elapsed.sort_unstable_by(f64::total_cmp);
                let median = 0.5 * (elapsed[runs / 2] + elapsed[(runs - 1) / 2]);
                println!(
                    "{{\"label\":\"{}\",\"nq\":{},\"k\":{},\"cw\":{},\"eps\":{},\"binary_width\":{},\
                     \"binary_steps\":{},\"refine\":{},\"recall\":{:.6},\"qps\":{:.1},\"seconds\":{:?},\
                     \"base_build\":{:.4},\"binary_encode\":{:.4},\"binary_bytes\":{}}}",
                    args.get("label", ""), nq, k, cw, eps, bw, steps, refine, recall[i],
                    nq as f64 / median, times[i], build, if bw > 0 { encode } else { 0.0 },
                    if bw > 0 { binary.bytes() } else { 0 },
                );
            }
        }
    }
}
