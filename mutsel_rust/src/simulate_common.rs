//! Shared part of the simulators (mutsel_simulate, pmsf_simulate): site processes, the Newick tree, the common command
//! line options and the simulation of the replicates.
//!
//! Every column is simulated independently: the root state from the site's pi, every other node from the row
//! P(t) = exp(Q t) of its parent's state. With --alignment (FASTA) the output has its names, order and, unless
//! --no-gaps, its non-amino-acid cells; without it the leaves of the tree, gap-free. Writes <out>_1.fasta ...

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::io::{BufWriter, Write};

use mutsel_rust::Result;
use nuts_rs::rand::{Rng, SeedableRng, rngs::ChaCha8Rng};
use phylo_grad::nalgebra::{SMatrix, SVector, SymmetricEigen};
use rayon::prelude::*;

/// Amino acid order of IQ-TREE and PAML, which the state indices refer to
pub const AMINO_ACIDS: &[u8; 20] = b"ARNDCQEGHILKMFPSTWYV";

// ---------------------------------------------------------------------------------------------------------------------
// Substitution process of a site
// ---------------------------------------------------------------------------------------------------------------------

/// P(t)_ab = sqrt_pi_b / sqrt_pi_a sum_k V_ak V_bk exp(lambda_k t), from the eigendecomposition of the symmetric
/// A = D^1/2 Q D^-1/2 = S + diag(Q_aa), D = diag(pi), Q_ab = S_ab sqrt_pi_b / sqrt_pi_a (phylo_grad's parametrization)
pub struct SiteProcess {
    sqrt_pi: SVector<f64, 20>,
    V: SMatrix<f64, 20, 20>,
    lambda: SVector<f64, 20>,
}

impl SiteProcess {
    /// From S (its diagonal is ignored) and sqrt_pi
    pub fn new(mut A: SMatrix<f64, 20, 20>, sqrt_pi: SVector<f64, 20>) -> SiteProcess {
        for a in 0..20 {
            A[(a, a)] = 0.0;
            A[(a, a)] = -A.row(a).transpose().dot(&sqrt_pi) / sqrt_pi[a];
        }
        let eigen = SymmetricEigen::new(A);
        SiteProcess { sqrt_pi, V: eigen.eigenvectors, lambda: eigen.eigenvalues }
    }

    /// From IQ-TREE's parametrization Q_ab = scale R_ab pi_b (R symmetric, its diagonal ignored)
    pub fn from_exchangeabilities(R: &SMatrix<f64, 20, 20>, pi: &SVector<f64, 20>, scale: f64) -> SiteProcess {
        let sqrt_pi = pi.map(f64::sqrt);
        SiteProcess::new(R.component_mul(&(sqrt_pi * sqrt_pi.transpose())) * scale, sqrt_pi)
    }

    /// The process with every rate multiplied by r
    #[allow(dead_code)]
    pub fn scaled(&self, r: f64) -> SiteProcess {
        SiteProcess { sqrt_pi: self.sqrt_pi, V: self.V, lambda: self.lambda * r }
    }

    /// Row a of P(t)
    fn transition_row(&self, a: usize, t: f64) -> SVector<f64, 20> {
        let row = self.V * SVector::<f64, 20>::from_fn(|k, _| self.V[(a, k)] * (self.lambda[k] * t).exp());
        SVector::from_fn(|b, _| (row[b] * self.sqrt_pi[b] / self.sqrt_pi[a]).max(0.0))
    }
}

/// The site models: `draws` per site, model `site * draws + k` built by `make(site * draws + k, rng)`, one drawn per
/// site and replicate with `weights` (else uniformly). draws = 0: `make(site, rng)` draws a new model for every site
/// and replicate.
pub struct SiteModels {
    pub num_sites: usize,
    pub draws: usize,
    pub weights: Option<Vec<f64>>,
    pub make: Box<dyn Fn(usize, &mut ChaCha8Rng) -> SiteProcess + Sync>,
}

/// Uniform on (0, 1)
pub fn uniform(rng: &mut ChaCha8Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// Draws an index from unnormalized non-negative weights
pub fn sample(weights: &[f64], rng: &mut ChaCha8Rng) -> usize {
    let mut u = uniform(rng) * weights.iter().sum::<f64>();
    for (index, &w) in weights.iter().enumerate() {
        u -= w;
        if u < 0.0 {
            return index;
        }
    }
    weights.iter().rposition(|&w| w > 0.0).unwrap()
}

// ---------------------------------------------------------------------------------------------------------------------
// Input files
// ---------------------------------------------------------------------------------------------------------------------

pub fn read_text(path: &str) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| format!("Could not read {}: {}", path, e).into())
}

/// Sequences of a FASTA file, in file order
pub fn read_fasta(path: &str) -> Result<Vec<(String, Vec<u8>)>> {
    let mut sequences: Vec<(String, Vec<u8>)> = vec![];
    for line in read_text(path)?.lines().map(str::trim) {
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

/// Leaves first, every parent after its children, the root last (phylo_grad's order)
pub struct Tree {
    pub parents: Vec<usize>,
    pub branch_lengths: Vec<f64>,
    pub num_leaves: usize,
    /// Leaf names of a Newick tree; None: the leaves are the sequences of the alignment, in its order
    pub leaf_names: Option<Vec<String>>,
}

impl Tree {
    /// A Newick tree with branch lengths; internal labels are ignored, the outermost node is the root (the processes
    /// are reversible, so the rooting does not matter)
    pub fn from_newick(path: &str) -> Result<Tree> {
        let text = read_text(path)?;
        // (name, branch length, children)
        let mut nodes: Vec<(String, Option<f64>, Vec<usize>)> = vec![];
        let root = newick_node(text.as_bytes(), &mut 0, &mut nodes).map_err(|e| format!("{}: {}", path, e))?;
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

    /// States of all nodes of one column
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
// Command line and simulation
// ---------------------------------------------------------------------------------------------------------------------

/// The options of both simulators
pub struct Options {
    pub tree: Option<String>,
    pub alignment: Option<String>,
    pub out: String,
    pub replicates: usize,
    pub seed: u64,
    /// --rate-categories r1:w1,r2:w2,...: rates and weights of discrete rate variation on top of the site models
    pub rate_categories: Option<(Vec<f64>, Vec<f64>)>,
    pub no_gaps: bool,
}

/// Parses the command line: `specific(arg, value)` handles the simulator's own arguments (true if it knows `arg`,
/// `value()` takes its value), the common ones are handled here
pub fn parse_args(usage: &str, mut specific: impl FnMut(&str, &mut dyn FnMut() -> Result<String>) -> Result<bool>) -> Result<Options> {
    let mut o = Options { tree: None, alignment: None, out: String::new(), replicates: 100, seed: 1, rate_categories: None, no_gaps: false };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || -> Result<String> { args.next().ok_or_else(|| format!("{} needs a value\n{}", arg, usage).into()) };
        match arg.as_str() {
            "--tree" => o.tree = Some(value()?),
            "--alignment" => o.alignment = Some(value()?),
            "--out" => o.out = value()?,
            "--replicates" => o.replicates = value()?.parse()?,
            "--seed" => o.seed = value()?.parse()?,
            "--rate-categories" => o.rate_categories = Some(parse_rate_categories(&value()?)?),
            "--no-gaps" => o.no_gaps = true,
            "--threads" => rayon::ThreadPoolBuilder::new().num_threads(value()?.parse()?).build_global()?,
            "-h" | "--help" => return Err(usage.into()),
            other => {
                if !specific(other, &mut value)? {
                    return Err(format!("unknown argument {}\n{}", other, usage).into());
                }
            }
        }
    }
    if o.out.is_empty() || o.replicates == 0 {
        return Err(usage.into());
    }
    Ok(o)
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

/// Simulates the replicates and writes them; `name` and `source` only label the log line
pub fn simulate(name: &str, source: &str, tree: &Tree, models: &SiteModels, o: &Options) -> Result<()> {
    let num_sites = models.num_sites;
    // A single model per site is the same in every replicate
    let fixed: Vec<SiteProcess> = match models.draws {
        1 => (0..num_sites).into_par_iter().map(|site| (models.make)(site, &mut ChaCha8Rng::seed_from_u64(0))).collect(),
        _ => vec![],
    };

    // Output rows: the leaf of each, its name and the cells kept from the alignment (gaps, X, ...)
    let (rows, names, original) = match o.alignment.as_deref().map(read_fasta).transpose()? {
        Some(alignment) => {
            if alignment[0].1.len() != num_sites || alignment.len() != tree.num_leaves {
                return Err(format!("the alignment has {} sequences of {} sites, the model {} sites and the tree {} leaves",
                                   alignment.len(), alignment[0].1.len(), num_sites, tree.num_leaves).into());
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
            (rows, names, (!o.no_gaps).then_some(sequences))
        }
        None => ((0..tree.num_leaves).collect(), tree.leaf_names.clone().ok_or("--alignment is needed for the leaf names")?, None),
    };

    println!(
        "{}: {} taxa, {} sites, tree length {:.4}, {}, {} rate categories, {} replicates, seed {}, gaps {}",
        name, tree.num_leaves, num_sites, tree.branch_lengths.iter().sum::<f64>(), source,
        o.rate_categories.as_ref().map_or(1, |c| c.0.len()), o.replicates, o.seed, if original.is_some() { "copied" } else { "none" }
    );
    if let Some(dir) = std::path::Path::new(&o.out).parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    for replicate in 1..=o.replicates {
        // columns[site][row]
        let columns: Vec<Vec<u8>> = (0..num_sites)
            .into_par_iter()
            .map(|site| {
                // An independent stream per (seed, replicate, site): the result does not depend on the threads
                let mut rng = ChaCha8Rng::seed_from_u64(o.seed);
                rng.set_stream(((replicate as u64) << 32) | site as u64);
                let k = match &models.weights {
                    _ if models.draws <= 1 => 0,
                    Some(w) => sample(&w[site * models.draws..(site + 1) * models.draws], &mut rng),
                    None => (rng.next_u64() % models.draws as u64) as usize,
                };
                let built;
                let process = match fixed.get(site) {
                    Some(process) => process,
                    None => { built = (models.make)(site * models.draws.max(1) + k, &mut rng); &built }
                };
                let rate = o.rate_categories.as_ref().map_or(1.0, |(rates, weights)| rates[sample(weights, &mut rng)]);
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
        let path = format!("{}_{}.fasta", o.out, replicate);
        let mut writer = BufWriter::new(std::fs::File::create(&path).map_err(|e| format!("Could not create {}: {}", path, e))?);
        for (row, name) in names.iter().enumerate() {
            writeln!(writer, ">{}", name)?;
            writer.write_all(&columns.iter().map(|column| column[row]).collect::<Vec<u8>>())?;
            writeln!(writer)?;
        }
        writer.flush()?;
    }
    println!("{}: wrote {}_1.fasta ... {}_{}.fasta", name, o.out, o.out, o.replicates);
    Ok(())
}
