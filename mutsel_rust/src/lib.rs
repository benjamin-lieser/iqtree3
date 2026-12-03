#![allow(non_snake_case)]

pub mod batch;
pub mod data;
mod gen_normal;
pub mod helmert;
pub mod hmc;
mod hyperprior;
mod io;
mod lbfgs;
pub mod model;
pub mod npz;
pub mod optimization;
mod pca;
pub mod prior;

use std::{io::Write, mem::MaybeUninit};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

// These two functions are exported, nothing else.

#[unsafe(no_mangle)]
pub extern "C" fn rust_set_rayon_threads(num_threads: u32) {
    // Workers run stolen jobs on top of their own stack while waiting in a join, so phylo_grad's per-site
    // frames can nest deeply over all sites; the default 2 MB overflowed on 70k sites with 64 threads.
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads as usize)
        .stack_size(256 << 20)
        .build_global()
        .unwrap_or_else(|_| println!("Rust Threadnumber has already been set. Ignoring."));
}

/// parents: [num_nodes]
/// branch_lengths: [num_nodes]
/// alignment: [num_sites * num_leaves] (row-major)
/// model_str: MUTSEL{tau/rank/lambda}, see ModelParameters
/// num_tree_draws: 1 returns the posterior mean site model of every site, more returns that many posterior draws
/// per site (MUTSEL_TREE_DRAWS_MODE, see hmc::tree_draw_selection), which IQ-TREE uses as a weighted mixture
/// out_site_freq: [num_sites * num_tree_draws * 20] (row-major), the site frequencies of the models
/// out_rate_matrix: [num_sites * num_tree_draws * 190] (row-major), the upper triangle of their rate matrices
/// seed: the random seed of the sampling (IQ-TREE's -seed), overridden by MUTSEL_HMC_SEED
/// out_draw_weights: [num_sites * num_tree_draws], the weights of the draws of every site (summing to 1)
/// out variables do not need to be initialized
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_mutsel(
    parents: *const i32,
    branch_lengths: *const f64,
    alignment: *const u8,
    num_sites: u32,
    num_leaves: u32,
    num_nodes: u32,
    model_str: *const std::os::raw::c_char,
    verbose: u8,
    num_tree_draws: u32,
    seed: u64,
    out_site_freq: *mut f64,
    out_rate_matrix: *mut f64,
    out_draw_weights: *mut f64,
    output_prefix: *const std::os::raw::c_char,
) {
    let out_prefix = unsafe { std::ffi::CStr::from_ptr(output_prefix) }
        .to_str()
        .unwrap();
    let (saved_stdout, saved_stderr, tee_handle) = io::tee_to_file(&format!("{}.log", out_prefix));

    let parents = unsafe { std::slice::from_raw_parts(parents, num_nodes as usize) };
    // phylo_grad only checks this in debug builds
    assert!(
        parents.last() == Some(&-1)
            && parents[..parents.len() - 1]
                .iter()
                .enumerate()
                .all(|(child, &parent)| parent as usize > child && parent as u32 >= num_leaves && (parent as u32) < num_nodes),
        "parents are not topologically sorted with the leaves first"
    );
    let branch_lengths = unsafe { std::slice::from_raw_parts(branch_lengths, num_nodes as usize) };
    let alignment =
        unsafe { std::slice::from_raw_parts(alignment, (num_sites * num_leaves) as usize) };
    assert!(num_tree_draws >= 1);
    let num_models = (num_sites * num_tree_draws) as usize;

    let out_site_freq = unsafe {
        std::slice::from_raw_parts_mut(
            out_site_freq as *mut MaybeUninit<f64>,
            num_models * 20,
        )
    };

    let out_rate_matrix = unsafe {
        std::slice::from_raw_parts_mut(
            out_rate_matrix as *mut MaybeUninit<f64>,
            num_models * 190,
        )
    };

    let out_draw_weights =
        unsafe { std::slice::from_raw_parts_mut(out_draw_weights as *mut MaybeUninit<f64>, num_models) };

    let model_cstr = unsafe { std::ffi::CStr::from_ptr(model_str) };
    let model_str = model_cstr.to_str().unwrap();

    println!("Starting mutsel optimization");
    let (S, sqrt_pi, weights) = if is_bayes_model(model_str) {
        // MUTSEL_BAYES: posterior sampling of the site frequencies (their Helmert coordinates) with Mu and the
        // branch lengths from SAEM. The prior is the default prior or the file in MUTSEL_PRIOR (see prior.rs), the
        // hierarchical prior and the weight of the site-frequency prior are set in the model string
        let model = ModelParameters::parse(model_str).unwrap_or_else(|e| panic!("{}", e));
        hmc::sample_internal(
            parents,
            branch_lengths,
            alignment,
            num_sites as usize,
            num_leaves as usize,
            crate::Verbosity::from_u8(verbose),
            out_prefix,
            model,
            num_tree_draws as usize,
            seed,
        )
        .unwrap()
    } else {
        // MUTSEL: the joint MAP estimate of the generalized-normal model, the strengths of its priors set in the
        // model string
        let parameters = gen_normal::Parameters::parse(model_str).unwrap_or_else(|e| panic!("{}", e));
        gen_normal::run(
            parents,
            branch_lengths,
            alignment,
            num_sites as usize,
            num_leaves as usize,
            crate::Verbosity::from_u8(verbose),
            out_prefix,
            parameters,
            num_tree_draws as usize,
        )
        .unwrap()
    };

    assert_eq!(S.len(), num_models);
    assert_eq!(weights.len(), num_models);
    for (out, weight) in out_draw_weights.iter_mut().zip(&weights) {
        out.write(*weight);
    }
    // every frequency given to IQ-TREE is at least model::MIN_IQTREE_PI (flooring keeps the flux of every pair)
    let mut num_floored = 0;
    for (site_index, (S, sqrt_pi)) in S.iter().zip(&sqrt_pi).enumerate() {
        let (R, pi, floored) = model::phylograd2iqtree_parametrization_floored(S, sqrt_pi);
        num_floored += floored as usize;
        for aa_index in 0..20 {
            out_site_freq[site_index * 20 + aa_index].write(pi[aa_index]);
        }
        let mut idx = 0;
        // Upper diagonal
        for i in 0..20 {
            for j in (i + 1)..20 {
                out_rate_matrix[site_index * 190 + idx].write(R[(i, j)]);
                idx += 1;
            }
        }
    }
    println!(
        "MUTSEL: {} of {} site models given to IQ-TREE had frequencies below {:e}, floored to it",
        num_floored,
        num_models,
        model::MIN_IQTREE_PI
    );
    std::io::stdout().flush().unwrap();
    io::restore_stdout_stderr(saved_stdout, saved_stderr, tee_handle);
}

/// MUTSEL_BAYES (the Bayesian model, posterior sampling) rather than MUTSEL (the generalized-normal MAP model)
fn is_bayes_model(model: &str) -> bool {
    let model = model.trim();
    model.len() >= BAYES_NAME.len() && model[..BAYES_NAME.len()].eq_ignore_ascii_case(BAYES_NAME)
}

const BAYES_NAME: &str = "MUTSEL_BAYES";

/// Parameters of the model string MUTSEL_BAYES{tau/rank/lambda} (case-insensitive name, ',' also separates them, but
/// needs quotes in a shell). Trailing ones can be left out: MUTSEL, MUTSEL{tau} and MUTSEL{tau/rank} use the defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelParameters {
    /// tau, the strength of the prior file as hyperprior of the prior learned per alignment, in pseudo-sites (default
    /// 1000). 0 learns the prior from the alignment alone, without regularization; inf keeps the prior file fixed.
    pub prior_strength: f64,
    /// Rank of the low-rank part of the covariances of the learned prior, 0 to 19 (default 3)
    pub prior_rank: usize,
    /// lambda > 0, the power of the site-frequency prior in the posterior of every site (default 1): below 1 it is
    /// weaker, above 1 stronger than the (learned) prior. The prior of the site rates is not affected.
    pub site_frequency_weight: f64,
}

impl Default for ModelParameters {
    fn default() -> Self {
        ModelParameters {
            prior_strength: hyperprior::LearnSettings::DEFAULT_STRENGTH,
            prior_rank: hyperprior::LearnSettings::DEFAULT_RANK,
            site_frequency_weight: 1.0,
        }
    }
}

impl ModelParameters {
    pub fn parse(model: &str) -> std::result::Result<ModelParameters, String> {
        let model = model.trim();
        let usage = || {
            format!(
                "invalid model {}: use MUTSEL_BAYES{{tau/rank/lambda}}, trailing ones can be left out, e.g. MUTSEL_BAYES, \
                 MUTSEL_BAYES{{1000}}, MUTSEL_BAYES{{1000/3/0.5}} (tau >= 0, 0 to learn the prior from the alignment alone, inf to keep it fixed; \
                 rank 0 to 19; lambda > 0, the power of the site-frequency prior)",
                model
            )
        };
        let mut parameters = ModelParameters::default();
        if !is_bayes_model(model) {
            return Err(usage());
        }
        let rest = &model[BAYES_NAME.len()..];
        if rest.is_empty() {
            return Ok(parameters);
        }
        let values = rest.strip_prefix('{').and_then(|r| r.strip_suffix('}')).ok_or_else(usage)?;
        let values: Vec<&str> = values.split([',', '/']).map(str::trim).collect();
        if values.len() > 3 {
            return Err(usage());
        }
        parameters.prior_strength = values[0].parse().map_err(|_| usage())?;
        if let Some(rank) = values.get(1) {
            parameters.prior_rank = rank.parse().map_err(|_| usage())?;
        }
        if let Some(weight) = values.get(2) {
            parameters.site_frequency_weight = weight.parse().map_err(|_| usage())?;
        }
        let weight = parameters.site_frequency_weight;
        if !(parameters.prior_strength >= 0.0) || parameters.prior_rank > helmert::NUM_COORDINATES || !(weight > 0.0 && weight.is_finite()) {
            return Err(usage());
        }
        Ok(parameters)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verbosity {
    Quiet,
    Min,
    Med,
    Max,
    Debug,
}

impl Verbosity {
    fn from_u8(value: u8) -> Verbosity {
        match value {
            0 => Verbosity::Quiet,
            1 => Verbosity::Min,
            2 => Verbosity::Med,
            3 => Verbosity::Max,
            4 => Verbosity::Debug,
            _ => panic!("Invalid verbosity level"),
        }
    }

    /// True if the current verbosity is at least `level`, i.e. -v (Med) also
    /// enables everything gated at Min. Quiet never prints.
    fn should_print(&self, level: Verbosity) -> bool {
        *self != Verbosity::Quiet && *self >= level
    }
}

#[cfg(test)]
mod tests {
    use super::ModelParameters;

    #[test]
    fn model_string() {
        let parse = |s| ModelParameters::parse(s).map(|p| (p.prior_strength, p.prior_rank, p.site_frequency_weight));
        assert_eq!(parse("MUTSEL_BAYES"), Ok((1000.0, 3, 1.0)));
        assert_eq!(parse(" mutsel_bayes "), Ok((1000.0, 3, 1.0)));
        assert_eq!(parse("MUTSEL_BAYES{100}"), Ok((100.0, 3, 1.0)));
        assert_eq!(parse("MUTSEL_BAYES{2.5e3, 5}"), Ok((2500.0, 5, 1.0)));
        assert_eq!(parse("MUTSEL_BAYES{inf}"), Ok((f64::INFINITY, 3, 1.0)));
        assert_eq!(parse("MUTSEL_BAYES{1000,19}"), Ok((1000.0, 19, 1.0)));
        assert_eq!(parse("MUTSEL_BAYES{300/0}"), Ok((300.0, 0, 1.0)));
        assert_eq!(parse("MUTSEL_BAYES{0}"), Ok((0.0, 3, 1.0)));
        assert_eq!(parse("MUTSEL_BAYES{inf/5}"), Ok((f64::INFINITY, 5, 1.0)));
        assert_eq!(parse("MUTSEL_BAYES{1000/3/0.5}"), Ok((1000.0, 3, 0.5)));
        assert_eq!(parse("MUTSEL_BAYES{inf,3,2}"), Ok((f64::INFINITY, 3, 2.0)));
        for bad in ["MUTSEL_BAYES{}", "MUTSEL_BAYES{-1}", "MUTSEL_BAYES{-inf}", "MUTSEL_BAYES{nan}", "MUTSEL_BAYES{1000,20}", "MUTSEL_BAYES{1000/3/0}",
                    "MUTSEL_BAYES{1000/3/-1}", "MUTSEL_BAYES{1000/3/inf}", "MUTSEL_BAYES{1000/3/1/1}", "MUTSEL_BAYES{1000//0.5}", "MUTSEL_BAYES{1000,-3}",
                    "MUTSEL_BAYES{1000", "MUTSEL_BAYES+G4", "LG"] {
            assert!(parse(bad).is_err(), "{} parsed", bad);
        }
    }

    #[test]
    fn mutsel_is_the_map_model_and_mutsel_bayes_the_bayesian_one() {
        for bayes in ["MUTSEL_BAYES", "mutsel_bayes{1000}", " MUTSEL_BAYES{inf/3} "] {
            assert!(super::is_bayes_model(bayes), "{}", bayes);
        }
        for map in ["MUTSEL", "MUTSEL{1.0/3.78/inf}", "mutsel{0.32}"] {
            assert!(!super::is_bayes_model(map), "{}", map);
            assert!(crate::gen_normal::Parameters::parse(map).is_ok(), "{}", map);
            assert!(ModelParameters::parse(map).is_err(), "{}", map);
        }
        assert!(crate::gen_normal::Parameters::parse("MUTSEL_BAYES").is_err());
    }
}
