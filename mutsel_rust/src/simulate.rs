//! Simulation of alignments under a fitted MutSel model (parametric bootstrap / posterior predictive).
//!
//!   --sitemodel <run>.sitemodel --tree <newick>
//!       The binary site model file IQ-TREE writes (and reads with --site-model-file) for any site-specific model:
//!       per site pi and the 190 exchangeabilities R (upper triangle, row-major), Q_ab = R_ab pi_b, used as they are
//!       (they carry the run's rate normalization, the tree its branch lengths). "DRAWS k [WEIGHTED]": k posterior draws per
//!       site (the medians of k equal-mass strata), one drawn uniformly per site and replicate. The weights of a
//!       WEIGHTED file are ignored: they are importance weights P_j / L_j(b0) for the likelihood of the tree search
//!       (hmc::tree_draw_models), not the posterior probabilities of the draws.
//!   --npz <run>.hmc.npz [--tree <newick>]
//!       Posterior predictive simulation of a MUTSEL_BAYES run: every site of every replicate draws one of its
//!       posterior samples (pi_samples, log_site_rates) under the fitted Mu and rate_scaling, on the npz tree (leaf i
//!       is sequence i of --alignment, the file the run was given) or on --tree (leaves matched to --alignment by name).
//!
//!   --prior <file.npz | default> --tree <newick> (--sites N | --alignment <fasta>)
//!       Simulation from the prior alone: every site of every replicate draws its frequencies from the prior's
//!       Gaussian mixture on their Helmert coordinates and, if the prior has site rates, its rate from log r ~
//!       N(-sd^2/2, sd^2), under Mu of the prior's exchangeabilities, scaled to a mean substitution rate of 1 under
//!       the prior (so the branch lengths are expected substitutions per site). The file is a prior file
//!       (MUTSEL_PRIOR, the <run>.prior.npz MUTSEL_BAYES learns), `default` the prior compiled into the library.
//!
//! --rate-categories r1:w1,r2:w2,... adds discrete rate variation (e.g. the +G4 table of the .iqtree): every site of
//! every replicate draws a category and its branch lengths are multiplied by its rate. See simulate_common.rs for the
//! rest.

#![allow(non_snake_case)]

#[path = "simulate_common.rs"]
mod common;

use common::{SiteModels, SiteProcess, Tree};
use mutsel_rust::{Result, helmert, model, npz::Npz, optimization::Mu, prior::Prior};
use nuts_rs::rand::{SeedableRng, rngs::ChaCha8Rng};
use phylo_grad::nalgebra::{SMatrix, SVector};

const USAGE: &str = "usage: mutsel_simulate (--sitemodel <file> --tree <newick> | --npz <run.hmc.npz> [--tree <newick>] | \
--prior <file.npz|default> --tree <newick> [--sites N]) \
[--rate-categories r1:w1,...] [--alignment <fasta>] --out <prefix> [--replicates 100] [--seed 1] [--no-gaps] [--threads N]";

/// The binary site model file of IQ-TREE (write_binary_site_model_file in utils/mutsel_wrapper.cpp): the header
/// ("UNUSED" or "DRAWS k [WEIGHTED]"), the number of models, all frequencies [models, 20], all exchangeabilities
/// [models, 190] and, if WEIGHTED, the weight of every model (read, but unused: the draws are simulated with equal
/// weights), little-endian
fn read_sitemodel(path: &str) -> Result<SiteModels> {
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
    if words.next() == Some("WEIGHTED") {
        take(num_models * 8)?;
    }
    if pos != bytes.len() || draws == 0 || num_models % draws != 0 {
        return Err(format!("{}: {} bytes, {} models with header {:?}", path, bytes.len(), num_models, header).into());
    }
    if freqs.iter().chain(&rates).any(|&x| !(x > 0.0)) {
        return Err(format!("{}: non-positive frequency or exchangeability", path).into());
    }
    let make = move |i: usize, _: &mut ChaCha8Rng| {
        // As IQ-TREE's reader: the frequencies renormalized
        let pi = SVector::<f64, 20>::from_column_slice(&freqs[i * 20..(i + 1) * 20]);
        let mut R = SMatrix::<f64, 20, 20>::zeros();
        let upper = (0..20).flat_map(|a| ((a + 1)..20).map(move |b| (a, b)));
        for ((a, b), &r) in upper.zip(&rates[i * 190..(i + 1) * 190]) {
            (R[(a, b)], R[(b, a)]) = (r, r);
        }
        SiteProcess::from_exchangeabilities(&R, &(pi / pi.sum()), 1.0)
    };
    Ok(SiteModels { num_sites: num_models / draws, draws, weights: None, make: Box::new(make) })
}

/// The posterior samples of a .hmc.npz (hmc::sample_internal): pi_samples [sites, draws, 20] and, with site rates,
/// log_site_rates [sites, draws], under Mu(log_exchangeabilities) * rate_scaling
fn read_npz_samples(npz: &Npz) -> Result<SiteModels> {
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
    let make = move |i: usize, _: &mut ChaCha8Rng| {
        let log_pi = SVector::<f64, 20>::from_fn(|a, _| pi[i * 20 + a].max(1e-300).ln());
        let (S, sqrt_pi) = model::rate_matrix(&scaled_Mu, &log_pi);
        SiteProcess::new(S * log_rates.as_ref().map_or(1.0, |r| r[i].exp()), sqrt_pi)
    };
    Ok(SiteModels { num_sites, draws, weights: None, make: Box::new(make) })
}

/// Site models drawn from a prior file (see the module documentation), a new one for every site and replicate
fn prior_models(path: &str, num_sites: usize) -> Result<SiteModels> {
    let prior = if path == "default" { Prior::default_prior() } else { Prior::read(std::path::Path::new(path))? };
    let gmm = &prior.site_frequencies;
    let (weights, means) = (gmm.weights().to_vec(), gmm.means().to_vec());
    let factors = gmm.covs().iter().map(|c| c.cholesky().map(|c| c.l()).ok_or("a covariance of the prior is not positive definite"));
    let factors: Vec<_> = factors.collect::<std::result::Result<_, _>>()?;
    let sd = prior.site_rate.map_or(0.0, |p| p.sd);
    let num_components = means.len();
    // Standard normal (Box-Muller)
    let normal = |rng: &mut ChaCha8Rng| (-2.0 * common::uniform(rng).ln()).sqrt() * (std::f64::consts::TAU * common::uniform(rng)).cos();
    let log_pi = move |rng: &mut ChaCha8Rng| {
        let k = common::sample(&weights, rng);
        helmert::coordinates_to_log_freq(&(means[k] + factors[k] * SVector::from_fn(|_, _| normal(rng))))
    };
    // Mean substitution rate of the prior (E[r] = 1 and r is independent of the frequencies)
    let Mu = Mu(&prior.log_exchangeabilities);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let n = 100_000;
    let mean_rate = (0..n).map(|_| model::rate_matrix(&Mu, &log_pi(&mut rng))).map(|(S, sqrt_pi)| model::substitution_rate(&S, &sqrt_pi)).sum::<f64>() / n as f64;
    let scaled_Mu = Mu / mean_rate;
    println!("mutsel_simulate: prior {}: {} mixture components, site rate sd {}, Mu scaled by 1/{:.4}", path, num_components, sd, mean_rate);
    let make = move |_: usize, rng: &mut ChaCha8Rng| {
        let (S, sqrt_pi) = model::rate_matrix(&scaled_Mu, &log_pi(rng));
        SiteProcess::new(S * (sd * normal(rng) - 0.5 * sd * sd).exp(), sqrt_pi)
    };
    Ok(SiteModels { num_sites, draws: 0, weights: None, make: Box::new(make) })
}

/// The npz tree: sorted leaves first as phylo_grad's, its leaves the sequences of the alignment the run was given
fn read_npz_tree(npz: &Npz) -> Result<Tree> {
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

fn main() -> Result<()> {
    let (mut sitemodel, mut npz, mut prior, mut sites) = (None, None, None, None);
    let options = common::parse_args(USAGE, |arg, value| {
        match arg {
            "--sitemodel" => sitemodel = Some(value()?),
            "--npz" => npz = Some(value()?),
            "--prior" => prior = Some(value()?),
            "--sites" => sites = Some(value()?.parse::<usize>()?),
            // Kept for old command lines: --npz always simulates from the posterior samples
            "--mode" if value()? == "posterior" => {}
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    if prior.is_some() && (sitemodel.is_some() || npz.is_some()) {
        return Err(USAGE.into());
    }
    let (tree, models, source) = match (sitemodel, npz, &options.tree) {
        (None, None, Some(tree)) if prior.is_some() => {
            let num_sites = match (sites, &options.alignment) {
                (Some(n), _) => n,
                (None, Some(alignment)) => common::read_fasta(alignment)?[0].1.len(),
                (None, None) => return Err(format!("--prior needs --sites or --alignment\n{}", USAGE).into()),
            };
            let path = prior.unwrap();
            (Tree::from_newick(tree)?, prior_models(&path, num_sites)?, format!("a new draw from the prior {} per site", path))
        }
        (Some(path), None, Some(tree)) => {
            let models = read_sitemodel(&path)?;
            let source = format!("sitemodel, {} model(s) per site{}", models.draws, if models.draws > 1 { ", equally weighted" } else { "" });
            (Tree::from_newick(tree)?, models, source)
        }
        (None, Some(path), tree) if options.alignment.is_some() => {
            let npz = Npz::read(std::path::Path::new(&path))?;
            let tree = match tree {
                Some(tree) => Tree::from_newick(tree)?,
                None => read_npz_tree(&npz)?,
            };
            let models = read_npz_samples(&npz)?;
            let source = format!("npz, one of {} posterior samples per site", models.draws);
            (tree, models, source)
        }
        _ => return Err(USAGE.into()),
    };
    common::simulate("mutsel_simulate", &source, &tree, &models, &options)
}
