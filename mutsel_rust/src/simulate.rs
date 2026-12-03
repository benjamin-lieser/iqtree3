//! Simulation of alignments under a fitted site-specific model (parametric bootstrap / posterior predictive).
//!
//! Model sources:
//!   --sitemodel <run>.sitemodel --tree <newick>
//!       The binary site model file IQ-TREE writes (and reads with --site-model-file) for any site-specific model:
//!       per site pi and the 190 exchangeabilities R (upper triangle, row-major), Q_ab = R_ab pi_b, used as they are
//!       (they carry the run's rate normalization, the tree its branch lengths). "DRAWS k [WEIGHTED]": k models per
//!       site, one drawn per site and replicate (with the file's mixture weights, else uniformly).
//!   --npz <run>.hmc.npz [--tree <newick>]
//!       Posterior predictive simulation of a MUTSEL_BAYES run: every site of every replicate draws one of its
//!       posterior samples (pi_samples, log_site_rates) under the fitted Mu and rate_scaling, on the npz tree (leaf i
//!       is sequence i of --alignment, the file the run was given) or on --tree (leaves matched to --alignment by name).
//!
//! --rate-categories r1:w1,r2:w2,... adds discrete rate variation (e.g. the +G4 table of the .iqtree): every site of
//! every replicate draws a category and its branch lengths are multiplied by its rate. Columns are simulated
//! independently: the root state from pi, every other node from the row P(t) = exp(Q t) of its parent's state.
//! With --alignment (FASTA) the output has its names, order and, unless --no-gaps, its non-amino-acid cells.
//!
//! Writes <out>_1.fasta ... <out>_<replicates>.fasta.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::io::{BufWriter, Write};

use mutsel_rust::{Result, model, npz::Npz, optimization::Mu};
use nuts_rs::rand::{Rng, SeedableRng, rngs::ChaCha8Rng};
use phylo_grad::nalgebra::{SMatrix, SVector, SymmetricEigen};
use rayon::prelude::*;

/// Amino acid order of IQ-TREE, which the state indices refer to
const AMINO_ACIDS: &[u8; 20] = b"ARNDCQEGHILKMFPSTWYV";

const USAGE: &str = "usage: mutsel_simulate (--sitemodel <file> --tree <newick> | --npz <run.hmc.npz> [--tree <newick>]) \
[--alignment <fasta>] --out <prefix> [--replicates 100] [--seed 1] [--rate-categories r1:w1,...] [--no-gaps] [--threads N]";

#[derive(Default)]
struct Args {
    sitemodel: Option<String>,
    npz: Option<String>,
    tree: Option<String>,
    alignment: Option<String>,
    out: Option<String>,
    replicates: Option<usize>,
    seed: u64,
    rate_categories: Option<(Vec<f64>, Vec<f64>)>,
    no_gaps: bool,
}

fn parse_args() -> Result<Args> {
    let mut a = Args { seed: 1, ..Default::default() };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{} needs a value\n{}", arg, USAGE));
        match arg.as_str() {
            "--sitemodel" => a.sitemodel = Some(value()?),
            "--npz" => a.npz = Some(value()?),
            "--tree" => a.tree = Some(value()?),
            "--alignment" => a.alignment = Some(value()?),
            "--out" => a.out = Some(value()?),
            "--replicates" => a.replicates = Some(value()?.parse()?),
            "--seed" => a.seed = value()?.parse()?,
            "--rate-categories" => a.rate_categories = Some(parse_rate_categories(&value()?)?),
            "--no-gaps" => a.no_gaps = true,
            "--threads" => rayon::ThreadPoolBuilder::new().num_threads(value()?.parse()?).build_global()?,
            // Kept for old command lines: --npz always simulates from the posterior samples
            "--mode" => {
                if value()? != "posterior" {
                    return Err("--mode: only posterior, --npz always draws from the posterior samples".into());
                }
            }
            "-h" | "--help" => return Err(USAGE.into()),
            other => return Err(format!("unknown argument {}\n{}", other, USAGE).into()),
        }
    }
    let valid = match (&a.sitemodel, &a.npz) {
        (Some(_), None) => a.tree.is_some(),
        (None, Some(_)) => a.alignment.is_some(),
        _ => false,
    };
    if !valid || a.out.is_none() || a.replicates == Some(0) {
        return Err(USAGE.into());
    }
    Ok(a)
}

/// "r1:w1,r2:w2,...": rates and (unnormalized) weights
fn parse_rate_categories(text: &str) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut categories = (vec![], vec![]);
    for entry in text.split(',').filter(|e| !e.trim().is_empty()) {
        let (r, w) = entry.split_once(':').ok_or_else(|| format!("rate category {:?} is not rate:weight", entry))?;
        let (r, w): (f64, f64) = (r.trim().parse()?, w.trim().parse()?);
        if !(r >= 0.0 && w >= 0.0) {
            return Err(format!("rate category {:?} has a negative entry", entry).into());
        }
        categories.0.push(r);
        categories.1.push(w);
    }
    if !(categories.1.iter().sum::<f64>() > 0.0) {
        return Err(format!("--rate-categories {:?} has no positive weight", text).into());
    }
    Ok(categories)
}

/// Sequences of a FASTA file, in file order
fn read_fasta(path: &str) -> Result<Vec<(String, Vec<u8>)>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Could not read {}: {}", path, e))?;
    let mut sequences: Vec<(String, Vec<u8>)> = vec![];
    for line in text.lines().map(str::trim) {
        if let Some(name) = line.strip_prefix('>') {
            sequences.push((name.split_whitespace().next().unwrap_or("").to_string(), vec![]));
        } else if let Some((_, sequence)) = sequences.last_mut() {
            sequence.extend(line.bytes().filter(|b| !b.is_ascii_whitespace()).map(|b| b.to_ascii_uppercase()));
        }
    }
    match sequences.first() {
        None => Err(format!("{} holds no FASTA sequences", path).into()),
        Some((_, first)) if sequences.iter().any(|(_, s)| s.len() != first.len()) => {
            Err(format!("{}: the sequences differ in length", path).into())
        }
        _ => Ok(sequences),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Substitution process of a site
// ---------------------------------------------------------------------------------------------------------------------

/// P(t)_ab = sqrt_pi_b / sqrt_pi_a sum_k V_ak V_bk exp(lambda_k t), from the eigendecomposition of the symmetric
/// A = D^1/2 Q D^-1/2 = S + diag(Q_aa), D = diag(pi), Q_ab = S_ab sqrt_pi_b / sqrt_pi_a (phylo_grad's parametrization)
struct SiteProcess {
    sqrt_pi: SVector<f64, 20>,
    V: SMatrix<f64, 20, 20>,
    lambda: SVector<f64, 20>,
}

impl SiteProcess {
    fn new(mut A: SMatrix<f64, 20, 20>, sqrt_pi: SVector<f64, 20>) -> SiteProcess {
        for a in 0..20 {
            A[(a, a)] = 0.0;
            A[(a, a)] = -A.row(a).transpose().dot(&sqrt_pi) / sqrt_pi[a];
        }
        let eigen = SymmetricEigen::new(A);
        SiteProcess { sqrt_pi, V: eigen.eigenvectors, lambda: eigen.eigenvalues }
    }

    /// From IQ-TREE's parametrization Q_ab = R_ab pi_b (the inverse of model::phylograd2iqtree_parametrization)
    fn from_exchangeabilities(pi: &[f64], R: &[f64]) -> SiteProcess {
        let sqrt_pi = SVector::<f64, 20>::from_column_slice(pi).map(f64::sqrt);
        let mut S = SMatrix::<f64, 20, 20>::zeros();
        let upper = (0..20).flat_map(|a| ((a + 1)..20).map(move |b| (a, b)));
        for ((a, b), &r) in upper.zip(R) {
            S[(a, b)] = r * sqrt_pi[a] * sqrt_pi[b];
            S[(b, a)] = S[(a, b)];
        }
        SiteProcess::new(S, sqrt_pi)
    }

    /// Row a of P(t)
    fn transition_row(&self, a: usize, t: f64) -> SVector<f64, 20> {
        let row = self.V * SVector::<f64, 20>::from_fn(|k, _| self.V[(a, k)] * (self.lambda[k] * t).exp());
        SVector::from_fn(|b, _| (row[b] * self.sqrt_pi[b] / self.sqrt_pi[a]).max(0.0))
    }
}

/// Draws an index from unnormalized non-negative weights
fn sample(weights: &[f64], rng: &mut ChaCha8Rng) -> usize {
    let mut u = ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64 * weights.iter().sum::<f64>();
    for (index, &w) in weights.iter().enumerate() {
        u -= w;
        if u < 0.0 {
            return index;
        }
    }
    weights.iter().rposition(|&w| w > 0.0).unwrap()
}

/// The site models: `draws` per site, model `site * draws + k` built by `make`, drawn with `weights` (else uniformly)
struct SiteModels {
    num_sites: usize,
    draws: usize,
    weights: Option<Vec<f64>>,
    make: Box<dyn Fn(usize) -> SiteProcess + Sync>,
}

impl SiteModels {
    /// The binary site model file of IQ-TREE (write_binary_site_model_file in utils/mutsel_wrapper.cpp): the header
    /// ("UNUSED" or "DRAWS k [WEIGHTED]"), the number of models, all frequencies [models, 20], all exchangeabilities
    /// [models, 190] and, if WEIGHTED, the weight of every model, little-endian
    fn from_sitemodel(path: &str) -> Result<SiteModels> {
        let bytes = std::fs::read(path).map_err(|e| format!("Could not read {}: {}", path, e))?;
        let mut pos = 0;
        let mut take = |n: usize| -> Result<&[u8]> {
            pos += n;
            bytes.get(pos - n..pos).ok_or_else(|| format!("{} is truncated", path).into())
        };
        let u64_at = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap()) as usize;
        let f64s = |b: &[u8]| b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let header_len = u64_at(take(8)?);
        let header = String::from_utf8_lossy(take(header_len)?).to_string();
        let num_models = u64_at(take(8)?);
        let freqs = f64s(take(num_models * 20 * 8)?);
        let rates = f64s(take(num_models * 190 * 8)?);
        let mut words = header.split_whitespace();
        let draws = if words.next() == Some("DRAWS") { words.next().unwrap_or("").parse()? } else { 1 };
        let weights = if words.next() == Some("WEIGHTED") { Some(f64s(take(num_models * 8)?)) } else { None };
        if pos != bytes.len() || draws == 0 || num_models % draws != 0 {
            return Err(format!("{}: {} bytes, {} models with header {:?}", path, bytes.len(), num_models, header).into());
        }
        if freqs.iter().chain(&rates).any(|&x| !(x > 0.0)) {
            return Err(format!("{}: non-positive frequency or exchangeability", path).into());
        }
        let make = move |i: usize| {
            // As IQ-TREE's reader: the frequencies renormalized
            let pi = &freqs[i * 20..(i + 1) * 20];
            let sum: f64 = pi.iter().sum();
            SiteProcess::from_exchangeabilities(&pi.iter().map(|p| p / sum).collect::<Vec<_>>(), &rates[i * 190..(i + 1) * 190])
        };
        Ok(SiteModels { num_sites: num_models / draws, draws, weights, make: Box::new(make) })
    }

    /// The posterior samples of a .hmc.npz (hmc::sample_internal): pi_samples [sites, draws, 20] and, with site rates,
    /// log_site_rates [sites, draws], under Mu(log_exchangeabilities) * rate_scaling
    fn from_npz(npz: &Npz) -> Result<SiteModels> {
        let scaled_Mu = Mu(&npz.get("log_exchangeabilities")?.data) * npz.get("rate_scaling")?.to_scalar()?;
        let pi = npz.get("pi_samples")?;
        let [num_sites, draws, 20] = pi.shape[..] else {
            return Err(format!("pi_samples has shape {:?}", pi.shape).into());
        };
        let pi = pi.data.clone();
        let log_rates = npz.get_opt("log_site_rates").map(|r| r.data.clone());
        if log_rates.as_ref().is_some_and(|r| r.len() != pi.len() / 20) {
            return Err("log_site_rates and pi_samples differ in shape".into());
        }
        let make = move |i: usize| {
            let log_pi = SVector::<f64, 20>::from_fn(|a, _| pi[i * 20 + a].max(1e-300).ln());
            let (S, sqrt_pi) = model::rate_matrix(&scaled_Mu, &log_pi);
            SiteProcess::new(S * log_rates.as_ref().map_or(1.0, |r| r[i].exp()), sqrt_pi)
        };
        Ok(SiteModels { num_sites, draws, weights: None, make: Box::new(make) })
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tree
// ---------------------------------------------------------------------------------------------------------------------

/// Leaves first, every parent after its children, the root last (phylo_grad's order)
struct Tree {
    parents: Vec<usize>,
    branch_lengths: Vec<f64>,
    num_leaves: usize,
    /// Leaf names of a Newick tree; the leaves of the npz tree are the sequences of the alignment
    leaf_names: Option<Vec<String>>,
}

impl Tree {
    fn from_npz(npz: &Npz) -> Result<Tree> {
        let parents = &npz.get("parents")?.data;
        let branch_lengths = npz.get("branch_lengths")?.data.clone();
        let n = parents.len();
        let mut is_parent = vec![false; n];
        parents[..n - 1].iter().for_each(|&p| is_parent[p as usize] = true);
        let num_leaves = is_parent.iter().take_while(|&&p| !p).count();
        let sorted = parents[..n - 1].iter().enumerate().all(|(child, &p)| p as usize > child) && is_parent[num_leaves..].iter().all(|&p| p);
        if branch_lengths.len() != n || parents[n - 1] != -1.0 || !sorted {
            return Err("the npz tree is not a rooted tree sorted leaves first".into());
        }
        let parents = parents.iter().map(|&p| if p < 0.0 { usize::MAX } else { p as usize }).collect();
        Ok(Tree { parents, branch_lengths, num_leaves, leaf_names: None })
    }

    /// A Newick tree with branch lengths; internal labels are ignored, the outermost node is the root (the processes
    /// are reversible, so the rooting does not matter)
    fn from_newick(path: &str) -> Result<Tree> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("Could not read {}: {}", path, e))?;
        let s = text.as_bytes();
        // (name, branch length, children)
        let mut nodes: Vec<(String, Option<f64>, Vec<usize>)> = vec![];
        let root = newick_node(s, &mut 0, &mut nodes).map_err(|e| format!("{}: {}", path, e))?;
        let (mut leaves, mut internal) = (vec![], vec![]);
        fn order(node: usize, nodes: &[(String, Option<f64>, Vec<usize>)], leaves: &mut Vec<usize>, internal: &mut Vec<usize>) {
            nodes[node].2.iter().for_each(|&c| order(c, nodes, leaves, internal));
            if nodes[node].2.is_empty() { leaves.push(node) } else { internal.push(node) }
        }
        order(root, &nodes, &mut leaves, &mut internal);
        let num_leaves = leaves.len();
        let sorted: Vec<usize> = leaves.into_iter().chain(internal).collect();
        let mut new_id = vec![0; nodes.len()];
        sorted.iter().enumerate().for_each(|(id, &node)| new_id[node] = id);
        let (mut parents, mut branch_lengths) = (vec![usize::MAX; nodes.len()], vec![0.0; nodes.len()]);
        for (node, (name, _, children)) in nodes.iter().enumerate() {
            for &child in children {
                parents[new_id[child]] = new_id[node];
                branch_lengths[new_id[child]] = nodes[child].1.ok_or_else(|| format!("{}: no branch length below {:?}", path, name))?;
            }
        }
        let leaf_names: Vec<String> = sorted[..num_leaves].iter().map(|&leaf| nodes[leaf].0.clone()).collect();
        let mut seen = std::collections::HashSet::new();
        if let Some(name) = leaf_names.iter().find(|name| name.is_empty() || !seen.insert(*name)) {
            return Err(format!("{}: leaf {:?} is unnamed or appears twice", path, name).into());
        }
        Ok(Tree { parents, branch_lengths, num_leaves, leaf_names: Some(leaf_names) })
    }

    /// States of all nodes of one column, every branch length multiplied by `rate`
    fn simulate(&self, process: &SiteProcess, rate: f64, rng: &mut ChaCha8Rng, states: &mut [usize]) {
        let root = self.parents.len() - 1;
        states[root] = sample(process.sqrt_pi.map(|s| s * s).as_slice(), rng);
        // Parents have higher indices than their children: the reverse order is a pre-order
        for node in (0..root).rev() {
            let row = process.transition_row(states[self.parents[node]], rate * self.branch_lengths[node]);
            states[node] = sample(row.as_slice(), rng);
        }
    }
}

/// One Newick node (recursively its subtree) starting at s[*i]: its index in `nodes`
fn newick_node(s: &[u8], i: &mut usize, nodes: &mut Vec<(String, Option<f64>, Vec<usize>)>) -> Result<usize> {
    let skip_ws = |i: &mut usize| while s.get(*i).is_some_and(u8::is_ascii_whitespace) { *i += 1 };
    skip_ws(i);
    let mut children = vec![];
    if s.get(*i) == Some(&b'(') {
        loop {
            *i += 1;
            children.push(newick_node(s, i, nodes)?);
            skip_ws(i);
            match s.get(*i) {
                Some(b',') => {}
                Some(b')') => break *i += 1,
                _ => return Err(format!("expected ',' or ')' at byte {}", i).into()),
            }
        }
    }
    // Label (optionally single-quoted) and ":length"
    let token = |i: &mut usize| {
        let start = *i;
        while s.get(*i).is_some_and(|&c| !matches!(c, b':' | b',' | b')' | b'(' | b';') && !c.is_ascii_whitespace()) {
            *i += 1;
        }
        String::from_utf8_lossy(&s[start..*i]).to_string()
    };
    let name = if s.get(*i) == Some(&b'\'') {
        let end = *i + 1 + s[*i + 1..].iter().position(|&c| c == b'\'').ok_or("unterminated quote")?;
        let name = String::from_utf8_lossy(&s[*i + 1..end]).to_string();
        *i = end + 1;
        name
    } else {
        token(i)
    };
    skip_ws(i);
    let mut length = None;
    if s.get(*i) == Some(&b':') {
        *i += 1;
        skip_ws(i);
        let text = token(i);
        length = Some(text.parse::<f64>().map_err(|_| format!("branch length {:?}", text))?);
    }
    nodes.push((name, length, children));
    Ok(nodes.len() - 1)
}

// ---------------------------------------------------------------------------------------------------------------------

fn main() -> Result<()> {
    let args = parse_args()?;
    let (tree, models) = match (&args.sitemodel, &args.npz) {
        (Some(path), _) => (Tree::from_newick(args.tree.as_ref().unwrap())?, SiteModels::from_sitemodel(path)?),
        (_, Some(path)) => {
            let npz = Npz::read(std::path::Path::new(path))?;
            let tree = match &args.tree {
                Some(tree) => Tree::from_newick(tree)?,
                None => Tree::from_npz(&npz)?,
            };
            (tree, SiteModels::from_npz(&npz)?)
        }
        _ => unreachable!(),
    };
    let num_sites = models.num_sites;
    // A single model per site is the same in every replicate
    let fixed: Vec<SiteProcess> = if models.draws == 1 { (0..num_sites).into_par_iter().map(&models.make).collect() } else { vec![] };

    // Output rows: the leaf of each, its name and the cells kept from the alignment (gaps, X, ...)
    let (rows, names, original) = match args.alignment.as_deref().map(read_fasta).transpose()? {
        Some(alignment) => {
            if alignment[0].1.len() != num_sites || alignment.len() != tree.num_leaves {
                return Err(format!("the alignment has {} x {} cells, the model {} sites and {} leaves", alignment.len(),
                                   alignment[0].1.len(), num_sites, tree.num_leaves).into());
            }
            let rows: Vec<usize> = match &tree.leaf_names {
                None => (0..tree.num_leaves).collect(),
                Some(leaf_names) => {
                    let leaf: HashMap<&str, usize> = leaf_names.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
                    let find = |name: &String| leaf.get(name.as_str()).copied().ok_or_else(|| format!("{} is not in the tree", name));
                    alignment.iter().map(|(name, _)| find(name)).collect::<std::result::Result<_, _>>()?
                }
            };
            let (names, sequences): (Vec<String>, Vec<Vec<u8>>) = alignment.into_iter().unzip();
            (rows, names, (!args.no_gaps).then_some(sequences))
        }
        None => ((0..tree.num_leaves).collect(), tree.leaf_names.clone().unwrap(), None),
    };

    let replicates = args.replicates.unwrap_or(100);
    let out = args.out.as_ref().unwrap();
    println!(
        "mutsel_simulate: {} taxa, {} sites, tree length {:.4}, {} model(s) per site ({}), {} rate categories, {} replicates, seed {}, gaps {}",
        tree.num_leaves, num_sites, tree.branch_lengths.iter().sum::<f64>(), models.draws,
        if models.weights.is_some() { "weighted" } else { "uniform" }, args.rate_categories.as_ref().map_or(1, |c| c.0.len()),
        replicates, args.seed, if original.is_some() { "copied" } else { "none" }
    );
    if let Some(dir) = std::path::Path::new(out).parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    for replicate in 1..=replicates {
        // columns[site][row]
        let columns: Vec<Vec<u8>> = (0..num_sites)
            .into_par_iter()
            .map(|site| {
                // An independent stream per (seed, replicate, site): the result does not depend on the threads
                let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
                rng.set_stream(((replicate as u64) << 32) | site as u64);
                let k = match &models.weights {
                    _ if models.draws == 1 => 0,
                    Some(w) => sample(&w[site * models.draws..(site + 1) * models.draws], &mut rng),
                    None => (rng.next_u64() % models.draws as u64) as usize,
                };
                let built;
                let process = match fixed.get(site) {
                    Some(process) => process,
                    None => { built = (models.make)(site * models.draws + k); &built }
                };
                let rate = args.rate_categories.as_ref().map_or(1.0, |(rates, weights)| rates[sample(weights, &mut rng)]);
                let mut states = vec![0; tree.parents.len()];
                tree.simulate(process, rate, &mut rng, &mut states);
                rows.iter()
                    .enumerate()
                    .map(|(row, &leaf)| match &original {
                        Some(original) if !AMINO_ACIDS.contains(&original[row][site]) => original[row][site],
                        _ => AMINO_ACIDS[states[leaf]],
                    })
                    .collect()
            })
            .collect();
        let path = format!("{}_{}.fasta", out, replicate);
        let mut writer = BufWriter::new(std::fs::File::create(&path).map_err(|e| format!("Could not create {}: {}", path, e))?);
        for (row, name) in names.iter().enumerate() {
            writeln!(writer, ">{}", name)?;
            writer.write_all(&columns.iter().map(|column| column[row]).collect::<Vec<u8>>())?;
            writeln!(writer)?;
        }
        writer.flush()?;
    }
    println!("mutsel_simulate: wrote {}_1.fasta ... {}_{}.fasta", out, out, replicates);
    Ok(())
}
