//! Per-site posterior sampling of the Helmert coordinates of the site frequencies with NUTS (nuts-rs).
//!
//! Mu, the branch lengths and the global rate normalization are shared and kept
//! constant while sampling. Site rates are fixed to 1, or with site_rate_sd > 0 in the prior sampled as a
//! log-normal correction of the MutSel rate (see SiteRatePrior). With everything shared fixed, the
//! posterior factorizes over alignment columns, so every column gets its own
//! independent 19-dimensional (20 with site rates) NUTS chain.
//!
//! Before the final sampling, Mu and the branch lengths are fitted with Monte Carlo EM
//! (see sample_internal).

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, HasDims, LogpError, Settings,
    rand::{SeedableRng, rngs::ChaCha8Rng},
};
use phylo_grad::{
    Workspace,
    nalgebra::{DMatrix, DVector, SMatrix, SVector},
};
use rayon::prelude::*;

use crate::{
    Result, Verbosity, batch,
    helmert::{self, NUM_COORDINATES},
    lbfgs::maximize_finite,
    model,
    npz::{Array, Npz, write_npz},
    optimization::{self, Convergence, MapEstimate, Mu, map_estimate},
    hyperprior::{Hyperprior, LearnSettings, LowRankGmm},
    prior::{Prior, SiteRatePrior},
};

/// Topologically sorted tree (see lib.rs) with its branch lengths in the same order
pub struct Tree {
    parents: Vec<i32>,
    branch_lengths: Vec<f64>,
}

impl Tree {
    pub fn new(parents: &[i32], branch_lengths: &[f64]) -> Tree {
        assert_eq!(parents.len(), branch_lengths.len());
        Tree { parents: parents.to_vec(), branch_lengths: branch_lengths.to_vec() }
    }

    fn num_nodes(&self) -> usize {
        self.parents.len()
    }
}

/// The leaf states of every site, columns of the alignment [num_sites * num_leaves]
fn alignment_columns(alignment: &[u8], num_leaves: usize) -> Vec<&[u8]> {
    alignment.chunks_exact(num_leaves).collect()
}

/// The distinct columns (patterns) of an alignment: identical columns have the same posterior, so every pattern
/// is sampled once and counts as many times as it occurs in the EM and the prior fit.
struct Patterns {
    /// [num_patterns * num_leaves], in the order of their first column
    alignment: Vec<u8>,
    /// Number of columns of every pattern
    counts: Vec<f64>,
    /// Pattern of every column
    site_to_pattern: Vec<usize>,
    /// First column of every pattern
    first_site: Vec<usize>,
}

impl Patterns {
    fn new(alignment: &[u8], num_leaves: usize) -> Patterns {
        let mut index: std::collections::HashMap<&[u8], usize> = std::collections::HashMap::new();
        let mut patterns = Patterns { alignment: Vec::new(), counts: Vec::new(), site_to_pattern: Vec::new(), first_site: Vec::new() };
        for (site, column) in alignment.chunks_exact(num_leaves).enumerate() {
            let pattern = *index.entry(column).or_insert_with(|| {
                patterns.alignment.extend_from_slice(column);
                patterns.counts.push(0.0);
                patterns.first_site.push(site);
                patterns.counts.len() - 1
            });
            patterns.counts[pattern] += 1.0;
            patterns.site_to_pattern.push(pattern);
        }
        patterns
    }

    fn num_patterns(&self) -> usize {
        self.counts.len()
    }

    /// Per-pattern values for every column
    fn expand<T: Clone>(&self, values: &[T]) -> Vec<T> {
        self.site_to_pattern.iter().map(|&p| values[p].clone()).collect()
    }

    /// Per-pattern rows of `width` values for every column
    fn expand_rows<T: Clone>(&self, values: &[T], width: usize) -> Vec<T> {
        self.site_to_pattern.iter().flat_map(|&p| values[p * width..(p + 1) * width].iter().cloned()).collect()
    }
}

/// Values of every pattern, each repeated as often as the pattern occurs (for summaries over the columns)
fn repeat_by_counts<'a>(values: &'a [f64], counts: &'a [f64]) -> impl Iterator<Item = f64> + 'a {
    values.iter().zip(counts).flat_map(|(&x, &c)| std::iter::repeat(x).take(c as usize))
}

pub(crate) fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    match std::env::var(name) {
        Ok(value) => value
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("Could not parse {}={}", name, value)),
        Err(_) => default,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HmcSettings {
    pub num_tune: u64,
    /// Draws after tuning before the effective sample size is checked for the first time
    pub num_draws: u64,
    /// Sampling continues until every Helmert coordinate of a site (or, with ess_on_flux, its equilibrium flux, see
    /// flux_effective_sample_size) reaches this effective sample size
    pub target_ess: usize,
    /// Upper limit of draws per site, even if target_ess is not reached
    pub max_draws: u64,
    /// Number of (approximately independent) samples per site written to the npz file
    pub num_output_samples: usize,
    pub seed: u64,
    /// Estimate the marginal likelihood of every site (see site_log_marginal)
    pub marginal: bool,
    /// Precondition every site at the mode of its posterior (Preconditioner, MUTSEL_HMC_METRIC=map)
    pub map_metric: bool,
    /// The effective sample size checked is the one of the equilibrium flux (flux_effective_sample_size), which is
    /// what the flux-matched posterior mean site model averages, instead of the minimum over the Helmert coordinates
    /// (MUTSEL_HMC_ESS_ON = flux, the default, or coordinates)
    pub ess_on_flux: bool,
    /// The final sampling continues the chains of the last E-step (after the EM burn-in) instead of starting tuned
    /// new chains at their last draws (MUTSEL_HMC_CONTINUE, 1 by default)
    pub continue_chains: bool,
}

impl HmcSettings {
    /// Reads MUTSEL_HMC_TUNE, MUTSEL_HMC_DRAWS, MUTSEL_HMC_ESS, MUTSEL_HMC_MAX_DRAWS,
    /// MUTSEL_HMC_SAMPLES, MUTSEL_HMC_SEED, MUTSEL_HMC_MARGINAL (0 or 1), MUTSEL_HMC_METRIC, MUTSEL_HMC_ESS_ON and
    /// MUTSEL_HMC_CONTINUE (0 or 1) from the environment.
    pub fn from_env() -> HmcSettings {
        HmcSettings {
            num_tune: env_or("MUTSEL_HMC_TUNE", 400),
            num_draws: env_or("MUTSEL_HMC_DRAWS", 500),
            target_ess: env_or("MUTSEL_HMC_ESS", 100),
            max_draws: env_or("MUTSEL_HMC_MAX_DRAWS", 20000),
            num_output_samples: env_or("MUTSEL_HMC_SAMPLES", 100),
            seed: env_or("MUTSEL_HMC_SEED", 42),
            marginal: env_or("MUTSEL_HMC_MARGINAL", 0u8) != 0,
            map_metric: use_map_metric(),
            ess_on_flux: match std::env::var("MUTSEL_HMC_ESS_ON").as_deref() {
                Err(_) | Ok("flux") => true,
                Ok("coordinates") => false,
                Ok(other) => panic!("MUTSEL_HMC_ESS_ON={other}: use flux or coordinates"),
            },
            continue_chains: env_or("MUTSEL_HMC_CONTINUE", 1u8) != 0,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SiteLogpError {
    #[error("non-finite log likelihood")]
    NonFinite,
}

impl LogpError for SiteLogpError {
    // Treated as a divergence by the sampler.
    fn is_recoverable(&self) -> bool {
        true
    }
}

/// Appends the prior mean of the log site rate to a position of only Helmert coordinates, if site rates are sampled
/// MUTSEL_SITE_RATE_SD_FIXED: the sd of the log site rates fixed at this value (> 0) instead of the prior file's,
/// and never refitted by EM / SAEM (neither by MUTSEL_SITE_RATE_FIT nor by the hierarchical prior)
fn fixed_site_rate_sd() -> Option<f64> {
    let sd = std::env::var("MUTSEL_SITE_RATE_SD_FIXED").ok()?.trim().parse::<f64>().expect("MUTSEL_SITE_RATE_SD_FIXED must be a number");
    assert!(sd > 0.0, "MUTSEL_SITE_RATE_SD_FIXED must be > 0 (a prior with site_rate_sd 0 has no site rates)");
    Some(sd)
}

fn with_initial_log_rate(mut position: Vec<f64>, site_rate_prior: Option<SiteRatePrior>) -> Vec<f64> {
    if let Some(prior) = site_rate_prior {
        if position.len() == NUM_COORDINATES {
            position.push(prior.mean());
        }
    }
    position
}

/// Constants of the per-site posterior which are shared by all sites.
struct SharedModel {
    /// Helmert basis [19, 20], log_pi = basis^T * x (up to a constant)
    basis: SMatrix<f64, NUM_COORDINATES, 20>,
    /// Mu with the fixed global rate normalization already applied
    scaled_Mu: SMatrix<f64, 20, 20>,
    /// The prior of the site frequencies is read from it
    prior: Arc<Prior>,
    /// If set, the position has the log site rate as an additional last coordinate
    site_rate_prior: Option<SiteRatePrior>,
}

impl SharedModel {
    fn new(Mu: &SMatrix<f64, 20, 20>, rate_scaling: f64, prior: Arc<Prior>) -> SharedModel {
        SharedModel {
            basis: helmert::basis(),
            scaled_Mu: Mu * rate_scaling,
            prior,
            site_rate_prior: None,
        }
    }

    fn with_site_rate_prior(self, site_rate_prior: Option<SiteRatePrior>) -> SharedModel {
        SharedModel { site_rate_prior, ..self }
    }

    /// Dimension of a site's position: the Helmert coordinates and, if sampled, the log site rate
    fn dim(&self) -> usize {
        NUM_COORDINATES + self.site_rate_prior.is_some() as usize
    }

    /// Site rate of a position, 1 if site rates are not sampled
    fn site_rate(&self, position: &[f64]) -> f64 {
        if self.site_rate_prior.is_some() { position[NUM_COORDINATES].exp() } else { 1.0 }
    }

    /// evaluate() at the Helmert coordinates of a position, with S multiplied by the site rate and the log prior of
    /// the log site rate added if site rates are sampled
    fn evaluate_position(&self, position: &[f64]) -> SiteModelEval {
        let mut eval = self.evaluate(&SVector::<f64, NUM_COORDINATES>::from_column_slice(&position[..NUM_COORDINATES]));
        if let Some(prior) = &self.site_rate_prior {
            eval.S *= position[NUM_COORDINATES].exp();
            eval.log_prior += prior.evaluate(position[NUM_COORDINATES]).0;
        }
        eval
    }

    /// Gradient of log_likelihood + log_prior w.r.t. the position (see backpropagate) for an eval of
    /// evaluate_position
    fn backpropagate_position(
        &self,
        position: &[f64],
        eval: &SiteModelEval,
        grad_S: &SMatrix<f64, 20, 20>,
        grad_sqrt_pi: &SVector<f64, 20>,
        gradient: &mut [f64],
    ) {
        // S scales with the site rate, so backpropagate gives the gradient w.r.t. the Helmert coordinates
        // with the scaled S, and d S_ij / d log r = S_ij
        gradient[..NUM_COORDINATES].copy_from_slice(self.backpropagate(eval, grad_S, grad_sqrt_pi).as_slice());
        if let Some(prior) = &self.site_rate_prior {
            let mut grad_log_rate = prior.evaluate(position[NUM_COORDINATES]).1;
            for i in 0..20 {
                for j in (i + 1)..20 {
                    grad_log_rate += grad_S[(i, j)] * eval.S[(i, j)];
                }
            }
            gradient[NUM_COORDINATES] = grad_log_rate;
        }
    }

    /// Site frequencies for the given Helmert coordinates
    fn pi(&self, x: &SVector<f64, NUM_COORDINATES>) -> (SVector<f64, 20>, SVector<f64, 20>) {
        let log_pi = self.basis.transpose() * x;
        let max_log_pi = log_pi.max();
        let unnormalized_pi = log_pi.map(|l| (l - max_log_pi).exp());
        (log_pi, unnormalized_pi / unnormalized_pi.sum())
    }

    /// S and sqrt_pi for log frequencies up to a constant
    fn rate_matrix(&self, log_pi: &SVector<f64, 20>) -> (SMatrix<f64, 20, 20>, SVector<f64, 20>) {
        model::rate_matrix(&self.scaled_Mu, log_pi)
    }

    /// Log prior, S and sqrt_pi for the Helmert coordinates x
    fn evaluate(&self, x: &SVector<f64, NUM_COORDINATES>) -> SiteModelEval {
        let (log_prior, grad_log_prior) = self.prior.evaluate_site_frequencies(x);
        // log_pi up to an additive constant
        let log_pi = self.basis.transpose() * x;
        let (S, sqrt_pi) = self.rate_matrix(&log_pi);
        SiteModelEval { log_prior, grad_log_prior, log_pi, sqrt_pi, S }
    }

    /// Gradient of log_likelihood + log_prior w.r.t. x, given the gradients of the log likelihood
    /// w.r.t. S (of which phylo_grad reads the upper triangle) and sqrt_pi
    fn backpropagate(
        &self,
        eval: &SiteModelEval,
        grad_S: &SMatrix<f64, 20, 20>,
        grad_sqrt_pi: &SVector<f64, 20>,
    ) -> SVector<f64, NUM_COORDINATES> {
        let (_, grad_log_pi) = model::rate_matrix_backward(
            &eval.log_pi,
            &eval.S,
            &eval.sqrt_pi,
            &self.scaled_Mu,
            &grad_S.upper_triangle(),
            grad_sqrt_pi,
        );
        eval.grad_log_prior + self.basis * grad_log_pi
    }
}

struct SiteModelEval {
    log_prior: f64,
    grad_log_prior: SVector<f64, NUM_COORDINATES>,
    log_pi: SVector<f64, 20>,
    sqrt_pi: SVector<f64, 20>,
    S: SMatrix<f64, 20, 20>,
}

/// Unnormalized log posterior of the Helmert coordinates of a single alignment column.
/// Same model as optimization::map_estimate with fixed Mu, branch lengths and normalization.
struct SiteLogp {
    shared: Arc<SharedModel>,
    tree: Arc<Tree>,
    /// Leaf states of the column
    leaves: Vec<u8>,
    workspace: Workspace<20>,
    /// If set, the chain samples y with x = center + L y (see Preconditioner)
    precond: Option<Arc<Preconditioner>>,
}

/// Affine reparameterization x = center + L y of a site, with L L^T the inverse of the negative Hessian of the log
/// posterior at its mode center (the Laplace covariance). Sampling y with NUTS is NUTS on x with the dense metric
/// L L^T: a fixed linear map, so the posterior of x is sampled exactly, and y is close to standard normal where the
/// posterior is close to Gaussian, which the diagonal adaptation then only fine-tunes.
struct Preconditioner {
    center: DVector<f64>,
    L: DMatrix<f64>,
    L_inv: DMatrix<f64>,
}

impl Preconditioner {
    fn to_x(&self, y: &[f64]) -> Vec<f64> {
        (&self.center + &self.L * DVector::from_column_slice(y)).as_slice().to_vec()
    }

    fn to_y(&self, x: &[f64]) -> Vec<f64> {
        (&self.L_inv * (DVector::from_column_slice(x) - &self.center)).as_slice().to_vec()
    }
}

/// MUTSEL_HMC_METRIC: map (default, Preconditioner at every site, on top of the diagonal adaptation) or diag (only
/// the adapted diagonal mass matrix of nuts-rs)
fn use_map_metric() -> bool {
    match std::env::var("MUTSEL_HMC_METRIC").as_deref() {
        Ok("diag") => false,
        Err(_) | Ok("map") => true,
        Ok(other) => panic!("MUTSEL_HMC_METRIC must be diag or map, not {}", other),
    }
}

/// Smallest eigenvalue of the negative Hessian kept in the Preconditioner (sd at most 10 along any direction)
const MIN_PRECISION: f64 = 1e-2;

impl SiteLogp {
    fn with_precond(mut self, precond: Option<Arc<Preconditioner>>) -> SiteLogp {
        self.precond = precond;
        self
    }

    /// Log posterior and gradient at x (the Helmert coordinates and, if sampled, the log site rate)
    fn logp_x(&mut self, position: &[f64], gradient: &mut [f64]) -> std::result::Result<f64, SiteLogpError> {
        let model = &*self.shared;
        let eval = model.evaluate_position(position);

        let result = phylo_grad::calculate_gradients_single_column(
            &self.tree.parents,
            &self.leaves,
            &self.tree.branch_lengths,
            eval.S.as_view(),
            eval.sqrt_pi.as_view(),
            &mut self.workspace,
            None,
        );

        let logp = result.log_likelihood + eval.log_prior;
        if !logp.is_finite() {
            return Err(SiteLogpError::NonFinite);
        }

        model.backpropagate_position(position, &eval, &result.grad_s, &result.grad_sqrt_pi, gradient);
        if gradient.iter().any(|g| !g.is_finite()) {
            return Err(SiteLogpError::NonFinite);
        }

        Ok(logp)
    }

    /// Preconditioner at the mode of this site's log posterior, found by L-BFGS from init, with the Hessian from
    /// central differences of the gradient. None (no preconditioning) if the log posterior is not finite there.
    fn preconditioner(&mut self, init: &[f64]) -> Option<Arc<Preconditioner>> {
        let dim = init.len();
        let mut x = init.to_vec();
        maximize_finite(
            |x| {
                let mut gradient = vec![0.0; dim];
                self.logp_x(x, &mut gradient).ok().map(|logp| (logp, gradient))
            },
            &mut x,
            200,
            1e-10,
        );
        let h = 1e-4;
        let mut hessian = DMatrix::<f64>::zeros(dim, dim);
        for k in 0..dim {
            let (mut plus, mut minus) = (x.clone(), x.clone());
            plus[k] += h;
            minus[k] -= h;
            let (mut g_plus, mut g_minus) = (vec![0.0; dim], vec![0.0; dim]);
            self.logp_x(&plus, &mut g_plus).ok()?;
            self.logp_x(&minus, &mut g_minus).ok()?;
            for i in 0..dim {
                hessian[(i, k)] = (g_plus[i] - g_minus[i]) / (2.0 * h);
            }
        }
        let precision = -(&hessian + hessian.transpose()) * 0.5;
        let eigen = precision.symmetric_eigen();
        if eigen.eigenvalues.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let scales = eigen.eigenvalues.map(|v| v.max(MIN_PRECISION).sqrt());
        let L = &eigen.eigenvectors * DMatrix::from_diagonal(&scales.map(|s| 1.0 / s));
        let L_inv = DMatrix::from_diagonal(&scales) * eigen.eigenvectors.transpose();
        Some(Arc::new(Preconditioner { center: DVector::from_vec(x), L, L_inv }))
    }
}

impl HasDims for SiteLogp {
    fn dim_sizes(&self) -> std::collections::HashMap<String, u64> {
        [("unconstrained_parameter".to_string(), self.shared.dim() as u64)]
            .into_iter()
            .collect()
    }
}

impl CpuLogpFunc for SiteLogp {
    type LogpError = SiteLogpError;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;

    fn dim(&self) -> usize {
        self.shared.dim()
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> std::result::Result<f64, SiteLogpError> {
        match self.precond.clone() {
            None => self.logp_x(position, gradient),
            Some(precond) => {
                let x = precond.to_x(position);
                let mut grad_x = vec![0.0; x.len()];
                let logp = self.logp_x(&x, &mut grad_x)?;
                let grad_y = precond.L.transpose() * DVector::from_vec(grad_x);
                gradient.copy_from_slice(grad_y.as_slice());
                Ok(logp)
            }
        }
    }

    fn expand_vector<R: nuts_rs::rand::Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        array: &[f64],
    ) -> std::result::Result<Vec<f64>, CpuMathError> {
        Ok(array.to_vec())
    }
}

struct SiteSamples {
    /// Dimension of a draw, the Helmert coordinates and, if sampled, the log site rate
    dim: usize,
    /// Evenly thinned draws [num_output_samples * dim]
    thinned_draws: Vec<f64>,
    /// Posterior mean of the site frequencies over all draws
    mean_pi: SVector<f64, 20>,
    /// Posterior mean of the site rate over all draws, 1 if site rates are not sampled
    mean_site_rate: f64,
    /// Posterior mean of the equilibrium flux r pi_i Q_ij over all draws (upper triangle)
    mean_flux: SMatrix<f64, 20, 20>,
    num_draws: usize,
    /// Effective sample size of all draws: the minimum over the Helmert coordinates, or with settings.ess_on_flux
    /// the one of the flux (flux_effective_sample_size)
    ess: f64,
    num_divergences: usize,
    step_size: f64,
    mean_num_steps: f64,
    /// Mean and covariance of the draws in the first half of the chain, if settings.marginal
    proposal: Option<(DVector<f64>, DMatrix<f64>)>,
    /// Thinned draws from the second half of the chain, which are independent of the proposal
    bridge_draws: Vec<DVector<f64>>,
    /// Log marginal likelihood (log likelihood and log prior integrated over the Helmert coordinates and the log
    /// site rate), NaN if not estimated
    log_marginal: f64,
}

/// Posterior means over the draws [n * dim] of the site frequencies, the site rate and the equilibrium flux
/// r pi_i Q_ij = r S_ij sqrt(pi_i pi_j) (symmetric in every draw, upper triangle)
fn posterior_means(shared: &SharedModel, draws: &[f64], dim: usize) -> (SVector<f64, 20>, f64, SMatrix<f64, 20, 20>) {
    let mut mean_pi = SVector::<f64, 20>::zeros();
    let mut mean_site_rate = 0.0;
    let mut mean_flux = SMatrix::<f64, 20, 20>::zeros();
    for draw in draws.chunks_exact(dim) {
        let (log_pi, pi) = shared.pi(&SVector::<f64, NUM_COORDINATES>::from_column_slice(&draw[..NUM_COORDINATES]));
        let rate = shared.site_rate(draw);
        mean_pi += pi;
        mean_site_rate += rate;
        let (S, sqrt_pi) = shared.rate_matrix(&log_pi);
        for i in 0..20 {
            for j in (i + 1)..20 {
                mean_flux[(i, j)] += rate * S[(i, j)] * sqrt_pi[i] * sqrt_pi[j];
            }
        }
    }
    let n = (draws.len() / dim) as f64;
    (mean_pi / n, mean_site_rate / n, mean_flux / n)
}

/// Effective sample size of a single chain with Geyer's initial monotone sequence estimator.
/// draws: [n * dim] row-major, returns the minimum over the dimensions.
fn min_effective_sample_size(draws: &[f64], dim: usize) -> f64 {
    min_effective_sample_size_of(draws, dim, 0..dim)
}

/// As min_effective_sample_size, the minimum over the given dimensions
fn min_effective_sample_size_of(draws: &[f64], dim: usize, dims: impl Iterator<Item = usize>) -> f64 {
    let n = draws.len() / dim;
    if n < 4 {
        return 0.0;
    }
    let mut min_ess = f64::INFINITY;
    let mut centered = vec![0.0; n];
    for d in dims {
        let mean = (0..n).map(|t| draws[t * dim + d]).sum::<f64>() / n as f64;
        for t in 0..n {
            centered[t] = draws[t * dim + d] - mean;
        }
        let autocov = |lag: usize| -> f64 {
            centered[..n - lag]
                .iter()
                .zip(&centered[lag..])
                .map(|(a, b)| a * b)
                .sum::<f64>()
                / n as f64
        };
        let variance = autocov(0);
        if variance <= 0.0 {
            // A coordinate which does not move at all has no information
            return 0.0;
        }
        // tau = -1 + 2 * sum_k P_k, P_k = rho_{2k} + rho_{2k+1}, truncated at the first negative
        // pair and forced to be monotonically decreasing
        let mut sum_pairs = 0.0;
        let mut previous_pair = f64::INFINITY;
        let mut lag = 0;
        while lag + 1 < n {
            let pair = (autocov(lag) + autocov(lag + 1)) / variance;
            if pair <= 0.0 {
                break;
            }
            let pair = pair.min(previous_pair);
            sum_pairs += pair;
            previous_pair = pair;
            lag += 2;
        }
        let tau = (2.0 * sum_pairs - 1.0).max(1.0 / (n as f64).log10());
        min_ess = min_ess.min(n as f64 / tau);
    }
    min_ess
}

/// Number of entries of a flux draw: the total flux and the upper triangle
const FLUX_DIM: usize = 1 + 190;

/// Smallest share of the posterior mean total flux for a pair to enter flux_effective_sample_size
const MIN_FLUX_SHARE: f64 = 0.05;

/// The total equilibrium flux sum_{i<j} r pi_i Q_ij of a draw followed by the flux of every pair i < j
fn flux_of_draw(shared: &SharedModel, draw: &[f64], out: &mut Vec<f64>) {
    let (log_pi, _) = shared.pi(&SVector::<f64, NUM_COORDINATES>::from_column_slice(&draw[..NUM_COORDINATES]));
    let rate = shared.site_rate(draw);
    let (S, sqrt_pi) = shared.rate_matrix(&log_pi);
    let start = out.len();
    out.push(0.0);
    let mut total = 0.0;
    for i in 0..20 {
        for j in (i + 1)..20 {
            let flux = rate * S[(i, j)] * sqrt_pi[i] * sqrt_pi[j];
            out.push(flux);
            total += flux;
        }
    }
    out[start] = total;
}

/// Effective sample size of the flux draws [n * FLUX_DIM] (flux_of_draw): the minimum over the total flux and the
/// pairs with at least MIN_FLUX_SHARE of the posterior mean total flux, so the pairs which dominate the flux-matched
/// site model, and with it the substitution rate of the site, are estimated to the target precision
fn flux_effective_sample_size(flux_draws: &[f64]) -> f64 {
    let n = flux_draws.len() / FLUX_DIM;
    if n == 0 {
        return 0.0;
    }
    let mut mean = vec![0.0; FLUX_DIM];
    for draw in flux_draws.chunks_exact(FLUX_DIM) {
        for (m, f) in mean.iter_mut().zip(draw) {
            *m += f;
        }
    }
    let threshold = MIN_FLUX_SHARE * mean[0];
    let dims = std::iter::once(0).chain((1..FLUX_DIM).filter(|&d| mean[d] >= threshold));
    min_effective_sample_size_of(flux_draws, FLUX_DIM, dims)
}

type SiteChain = <DiagNutsSettings as Settings>::Chain<CpuMath<SiteLogp>>;

fn new_site_chain(logp: SiteLogp, init: &[f64], settings: &HmcSettings, site_index: usize) -> SiteChain {
    let mut nuts_settings = DiagNutsSettings::default();
    nuts_settings.num_tune = settings.num_tune;
    nuts_settings.num_draws = settings.max_draws;
    nuts_settings.num_chains = 1;
    nuts_settings.seed = settings.seed;

    let mut rng = ChaCha8Rng::seed_from_u64(
        settings.seed ^ (site_index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );

    let init = match &logp.precond {
        Some(precond) => precond.to_y(init),
        None => init.to_vec(),
    };
    let math = CpuMath::new(logp);
    let mut chain = nuts_settings.new_chain(site_index as u64, math, &mut rng);
    chain
        .set_position(&init)
        .unwrap_or_else(|e| panic!("Site {}: could not initialize HMC chain: {:?}", site_index, e));
    chain
}

fn sample_site(logp: SiteLogp, init: &[f64], settings: &HmcSettings, site_index: usize) -> SiteSamples {
    let mut chain = new_site_chain(logp, init, settings, site_index);
    draw_site(&mut chain, settings, 0, site_index)
}

/// Draws from a chain until the ESS target is reached, after its tuning draws and then burn_in further draws
fn draw_site(chain: &mut SiteChain, settings: &HmcSettings, burn_in: usize, site_index: usize) -> SiteSamples {
    let shared = Arc::clone(&chain.math().logp_func().shared);
    let precond = chain.math().logp_func().precond.clone();
    let dim = shared.dim();
    let mut num_burn_in = 0;
    let mut draws = Vec::with_capacity(settings.num_draws as usize * dim);
    let mut flux_draws = Vec::with_capacity(if settings.ess_on_flux { settings.num_draws as usize * FLUX_DIM } else { 0 });
    let mut num_divergences = 0;
    let mut num_steps = 0u64;
    let mut step_size;
    // Enough draws to pick num_output_samples distinct ones when thinning
    let min_draws = (settings.num_draws as usize).max(settings.num_output_samples);
    let mut next_check = min_draws.min(settings.max_draws as usize);
    let mut ess;
    loop {
        let (draw, progress) = chain
            .draw()
            .unwrap_or_else(|e| panic!("Site {}: HMC sampling failed: {:?}", site_index, e));
        if progress.tuning {
            continue;
        }
        if num_burn_in < burn_in {
            num_burn_in += 1;
            continue;
        }
        match &precond {
            Some(precond) => draws.extend_from_slice(&precond.to_x(&draw)),
            None => draws.extend_from_slice(&draw),
        }
        if settings.ess_on_flux {
            flux_of_draw(&shared, &draws[draws.len() - dim..], &mut flux_draws);
        }
        num_divergences += progress.diverging as usize;
        num_steps += progress.num_steps;
        step_size = progress.step_size;

        let num_draws = draws.len() / dim;
        if num_draws < next_check {
            continue;
        }
        ess = if settings.ess_on_flux { flux_effective_sample_size(&flux_draws) } else { min_effective_sample_size(&draws, dim) };
        if ess >= settings.target_ess as f64 || num_draws as u64 >= settings.max_draws {
            break;
        }
        // Extrapolate the number of draws needed, with some margin
        let needed = (num_draws as f64 * 1.2 * settings.target_ess as f64 / ess.max(1.0)) as usize;
        next_check = needed
            .clamp(num_draws + num_draws / 4 + 1, 2 * num_draws)
            .min(settings.max_draws as usize);
    }
    let num_draws = draws.len() / dim;

    let mut thinned_draws = Vec::with_capacity(settings.num_output_samples * dim);
    for i in 0..settings.num_output_samples {
        // Last draw of each of num_output_samples equally sized blocks
        let draw = ((i + 1) * num_draws) / settings.num_output_samples - 1;
        thinned_draws.extend_from_slice(&draws[draw * dim..(draw + 1) * dim]);
    }

    let mut proposal = None;
    let mut bridge_draws = vec![];
    if settings.marginal {
        let first_half: Vec<_> = draws[..(num_draws / 2) * dim].chunks_exact(dim).map(DVector::from_column_slice).collect();
        let mean = first_half.iter().fold(DVector::zeros(dim), |sum, x| sum + x) / first_half.len() as f64;
        let mut cov = DMatrix::<f64>::zeros(dim, dim);
        for x in &first_half {
            let difference = x - &mean;
            cov += &difference * difference.transpose();
        }
        cov /= (first_half.len() - 1) as f64;
        proposal = Some((mean, cov));
        for i in 0..settings.num_output_samples {
            let draw = ((i + 1) * num_draws) / settings.num_output_samples - 1;
            if draw >= num_draws / 2 {
                bridge_draws.push(DVector::from_column_slice(&draws[draw * dim..(draw + 1) * dim]));
            }
        }
    }

    let (mean_pi, mean_site_rate, mean_flux) = posterior_means(&shared, &draws, dim);

    SiteSamples {
        dim,
        thinned_draws,
        mean_pi,
        mean_site_rate,
        mean_flux,
        num_draws,
        ess,
        num_divergences,
        step_size,
        mean_num_steps: num_steps as f64 / num_draws.max(1) as f64,
        proposal,
        bridge_draws,
        log_marginal: f64::NAN,
    }
}

/// Number of draws from the Gaussian proposal of the marginal likelihood estimate
const NUM_PROPOSAL_DRAWS: usize = 200;

/// Log marginal likelihood of a site with bridge sampling (Meng & Wong 1996, as in the bridgesampling R package):
/// a Gaussian fitted to the first half of the chain is bridged with the thinned draws of the second half.
/// The proposal only has to overlap with this site's own posterior, so this works for any prior.
fn site_log_marginal(logp: &mut SiteLogp, samples: &SiteSamples, seed: u64) -> f64 {
    let (mean, cov) = samples.proposal.as_ref().unwrap();
    let dim = mean.len();
    // A small jitter keeps the proposal proper if a coordinate barely moved
    let jitter = 1e-10 * cov.trace().max(1e-300) / dim as f64;
    let chol = match (cov + DMatrix::<f64>::identity(dim, dim) * jitter).cholesky() {
        Some(chol) => chol,
        None => return f64::NAN,
    };
    let l = chol.l();
    let log_norm = -l.diagonal().map(f64::ln).sum() - 0.5 * dim as f64 * (2.0 * std::f64::consts::PI).ln();
    let log_proposal = |x: &DVector<f64>| {
        let z = l.solve_lower_triangular(&(x - mean)).unwrap();
        log_norm - 0.5 * z.norm_squared()
    };
    let mut gradient = vec![0.0; dim];
    let mut log_posterior = |x: &DVector<f64>| {
        logp.logp(x.as_slice(), &mut gradient).unwrap_or(f64::NEG_INFINITY)
    };

    // Standard normal draws with Box-Muller
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut uniform = || ((nuts_rs::rand::Rng::next_u64(&mut rng) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let mut normal = DVector::<f64>::zeros(dim);
    let mut log_ratio_proposal = Vec::with_capacity(NUM_PROPOSAL_DRAWS);
    for _ in 0..NUM_PROPOSAL_DRAWS {
        for k in (0..dim).step_by(2) {
            let r = (-2.0 * uniform().ln()).sqrt();
            let phi = 2.0 * std::f64::consts::PI * uniform();
            normal[k] = r * phi.cos();
            if k + 1 < dim {
                normal[k + 1] = r * phi.sin();
            }
        }
        let x = mean + &l * &normal;
        log_ratio_proposal.push(log_posterior(&x) - log_proposal(&x));
    }
    let log_ratio_posterior: Vec<f64> = samples
        .bridge_draws
        .iter()
        .map(|x| log_posterior(x) - log_proposal(x))
        .collect();
    bridge_fixed_point(&log_ratio_posterior, &log_ratio_proposal)
}

fn log_sum_exp(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let max = values.clone().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + values.map(|v| (v - max).exp()).sum::<f64>().ln()
}

/// log(a + b) for log a, log b
fn log_add_exp(a: f64, b: f64) -> f64 {
    let max = a.max(b);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + ((a - max).exp() + (b - max).exp()).ln()
}

/// Iterative optimal bridge estimate of log Z, given log(q / g) at the posterior draws (target q / Z)
/// and at the proposal draws (normalized proposal g)
fn bridge_fixed_point(log_ratio_posterior: &[f64], log_ratio_proposal: &[f64]) -> f64 {
    let n1 = log_ratio_posterior.len() as f64;
    let n2 = log_ratio_proposal.len() as f64;
    if n1 == 0.0 {
        return f64::NAN;
    }
    let log_s1 = (n1 / (n1 + n2)).ln();
    let log_s2 = (n2 / (n1 + n2)).ln();
    let mut sorted = log_ratio_posterior.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut log_z = sorted[sorted.len() / 2];
    for _ in 0..1000 {
        let numerator = log_sum_exp(log_ratio_proposal.iter().map(|&l| l - log_add_exp(log_s1 + l, log_s2 + log_z))) - n2.ln();
        let denominator = log_sum_exp(log_ratio_posterior.iter().map(|&l| -log_add_exp(log_s1 + l, log_s2 + log_z))) - n1.ln();
        let next = numerator - denominator;
        if !next.is_finite() {
            return f64::NAN;
        }
        let converged = (next - log_z).abs() < 1e-10;
        log_z = next;
        if converged {
            break;
        }
    }
    log_z
}

/// Settings of the Monte Carlo EM for Mu and the branch lengths
#[derive(Debug, Clone, Copy)]
pub struct EmSettings {
    /// Maximum number of EM iterations (E-step and M-step) before the final sampling, 0 keeps the MAP Mu and
    /// branch lengths
    pub iterations: usize,
    /// EM stops once the tree length changed by less than this fraction over the last `window` iterations,
    /// 0 always runs all iterations
    pub tree_length_tolerance: f64,
    /// Number of iterations the tree length change is measured over. The tree length is noisy from iteration to
    /// iteration because of the Monte Carlo E-step, but drifts slowly and steadily until EM has converged.
    pub window: usize,
    /// Posterior samples per site the M-step averages the log likelihood over
    pub num_samples: usize,
    /// NUTS tuning draws per site in the first E-step
    pub num_tune: u64,
    /// Draws per site discarded in the later E-steps, whose chains continue from the previous E-step with the new
    /// Mu and branch lengths and keep their step size and mass matrix
    pub num_burn_in: usize,
    /// Maximum number of L-BFGS iterations per M-step
    pub max_mstep_iterations: usize,
    /// Number of first EM iterations whose M-step uses fewer samples and L-BFGS iterations (see mstep_schedule)
    pub mstep_ramp: usize,
    /// Convergence of the MAP estimate EM starts from
    pub map_convergence: Convergence,
    /// Draws per sample of the E-step: every E-step draws at least draws_per_sample * num_samples (and at least
    /// 5 * draws_per_sample) per site before its ESS is checked. Default 10: with 3 the learned prior came out sharper
    /// (smaller rate sd, more peaked site posteriors) and the LBA stem of microsporidia longer, presumably because the
    /// persistent chains lag behind the posterior when they move too few steps between M-steps.
    pub draws_per_sample: usize,
}

impl EmSettings {
    /// Reads MUTSEL_EM_ITERATIONS, MUTSEL_EM_TOL, MUTSEL_EM_WINDOW, MUTSEL_EM_SAMPLES, MUTSEL_EM_TUNE, MUTSEL_EM_BURNIN, MUTSEL_EM_MSTEP_ITERATIONS,
    /// MUTSEL_MAP_MAX_ITERATIONS, MUTSEL_MAP_REL_IMPROVEMENT and MUTSEL_EM_DRAWS_PER_SAMPLE from the environment.
    pub fn from_env() -> EmSettings {
        EmSettings {
            iterations: env_or("MUTSEL_EM_ITERATIONS", 50),
            tree_length_tolerance: env_or("MUTSEL_EM_TOL", 0.005),
            window: env_or("MUTSEL_EM_WINDOW", 5),
            num_samples: env_or("MUTSEL_EM_SAMPLES", 8),
            num_tune: env_or("MUTSEL_EM_TUNE", 200),
            num_burn_in: env_or("MUTSEL_EM_BURNIN", 20),
            max_mstep_iterations: env_or("MUTSEL_EM_MSTEP_ITERATIONS", 50),
            mstep_ramp: env_or("MUTSEL_EM_MSTEP_RAMP", 3),
            map_convergence: Convergence {
                max_iterations: env_or("MUTSEL_MAP_MAX_ITERATIONS", Convergence::MAP.max_iterations),
                min_rel_improvement: env_or("MUTSEL_MAP_REL_IMPROVEMENT", Convergence::MAP.min_rel_improvement),
            },
            draws_per_sample: env_or("MUTSEL_EM_DRAWS_PER_SAMPLE", 10),
        }
    }

    /// Relative change of the tree length over the last `window` iterations, None if there are not enough iterations
    fn tree_length_change(&self, tree_lengths: &[f64]) -> Option<f64> {
        let n = tree_lengths.len();
        if self.window == 0 || n <= self.window {
            return None;
        }
        Some((tree_lengths[n - 1] - tree_lengths[n - 1 - self.window]).abs() / tree_lengths[n - 1])
    }

    /// Number of samples per site and maximum number of L-BFGS iterations of the M-step. In the first
    /// mstep_ramp iterations Mu and the branch lengths are still far from the optimum and the next E-step
    /// resamples the sites anyway, so both rise linearly from 1/(mstep_ramp+1) of the full values.
    fn mstep_schedule(&self, iteration: usize) -> (usize, usize) {
        if iteration >= self.mstep_ramp {
            return (self.num_samples, self.max_mstep_iterations);
        }
        let fraction = |full: usize| (full * (iteration + 1) / (self.mstep_ramp + 1)).max(1);
        (fraction(self.num_samples).max(2.min(self.num_samples)), fraction(self.max_mstep_iterations))
    }

    /// NUTS settings of the E-step: about num_samples independent samples per site
    fn hmc_settings(&self, settings: &HmcSettings, iteration: usize) -> HmcSettings {
        HmcSettings {
            num_tune: self.num_tune,
            num_draws: (self.draws_per_sample * self.num_samples).max(5 * self.draws_per_sample).max(1) as u64,
            target_ess: self.num_samples,
            max_draws: settings.max_draws,
            num_output_samples: self.num_samples,
            seed: settings.seed.wrapping_add(iteration as u64 + 1),
            marginal: false,
            map_metric: settings.map_metric,
            // the M-steps use the coordinates of the samples
            ess_on_flux: false,
            continue_chains: false,
        }
    }
}

fn new_site_logp(
    shared: &Arc<SharedModel>,
    tree: &Arc<Tree>,
    alignment: &[u8],
    num_leaves: usize,
    site: usize,
) -> SiteLogp {
    SiteLogp {
        shared: Arc::clone(shared),
        tree: Arc::clone(tree),
        leaves: alignment[site * num_leaves..(site + 1) * num_leaves].to_vec(),
        workspace: Workspace::new(tree.num_nodes(), num_leaves),
        precond: None,
    }
}

/// Prints the number of sampled sites every 10% of the sites
struct SamplingProgress<'a> {
    label: &'a str,
    num_sites: usize,
    verbosity: Verbosity,
    start: std::time::Instant,
    num_done: AtomicUsize,
}

impl<'a> SamplingProgress<'a> {
    fn new(label: &'a str, num_sites: usize, verbosity: Verbosity) -> Self {
        SamplingProgress { label, num_sites, verbosity, start: std::time::Instant::now(), num_done: AtomicUsize::new(0) }
    }

    fn site_done(&self) {
        let done = self.num_done.fetch_add(1, Ordering::Relaxed) + 1;
        let report_every = (self.num_sites / 10).max(1);
        if self.verbosity.should_print(Verbosity::Min) && (done % report_every == 0 || done == self.num_sites) {
            println!(
                "MUTSEL HMC {}: {}/{} sites sampled ({:.1}s)",
                self.label,
                done,
                self.num_sites,
                self.start.elapsed().as_secs_f64()
            );
        }
    }

    fn summary(&self, site_samples: &[SiteSamples], settings: &HmcSettings) {
        let num_sites = site_samples.len();
        let total_divergences: usize = site_samples.iter().map(|s| s.num_divergences).sum();
        let sites_with_divergences = site_samples.iter().filter(|s| s.num_divergences > 0).count();
        let total_draws: usize = site_samples.iter().map(|s| s.num_draws).sum();
        let mean_steps = site_samples
            .iter()
            .map(|s| s.mean_num_steps * s.num_draws as f64)
            .sum::<f64>()
            / total_draws.max(1) as f64;
        let min_ess = site_samples.iter().map(|s| s.ess).fold(f64::INFINITY, f64::min);
        let sites_below_target = site_samples
            .iter()
            .filter(|s| s.ess < settings.target_ess as f64)
            .count();
        println!(
            "MUTSEL HMC {}: done in {:.1}s, {} draws per site on average, {} divergent transitions in {} sites, mean {:.1} leapfrog steps per draw",
            self.label,
            self.start.elapsed().as_secs_f64(),
            total_draws / num_sites.max(1),
            total_divergences,
            sites_with_divergences,
            mean_steps
        );
        println!(
            "MUTSEL HMC {}: minimum ESS over sites {:.0}, {} sites below the target ESS {} after {} draws",
            self.label, min_ess, sites_below_target, settings.target_ess, settings.max_draws
        );
    }
}

/// Runs an independent NUTS chain for every site, starting at init[site]
fn sample_sites(
    shared: &Arc<SharedModel>,
    tree: &Arc<Tree>,
    alignment: &[u8],
    num_leaves: usize,
    init: &[Vec<f64>],
    settings: &HmcSettings,
    verbosity: Verbosity,
    label: &str,
) -> Vec<SiteSamples> {
    let num_sites = init.len();
    let progress = SamplingProgress::new(label, num_sites, verbosity);
    let map_metric = settings.map_metric;

    let site_samples: Vec<SiteSamples> = (0..num_sites)
        .into_par_iter()
        .map(|site| {
            let mut logp = new_site_logp(shared, tree, alignment, num_leaves, site);
            if map_metric {
                let precond = logp.preconditioner(&init[site]);
                logp = logp.with_precond(precond);
            }
            let mut samples = sample_site(logp, &init[site], settings, site);
            if settings.marginal {
                let mut logp = new_site_logp(shared, tree, alignment, num_leaves, site);
                samples.log_marginal = site_log_marginal(&mut logp, &samples, settings.seed ^ (site as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
            }
            progress.site_done();
            samples
        })
        .collect();

    progress.summary(&site_samples, settings);
    site_samples
}

/// Samples every site with a NUTS chain that is kept between calls (the E-steps of EM). If chains is empty, the
/// chains start at init[site] and are tuned. Otherwise each chain continues from its last draw under the new shared
/// model and tree, with the step size and mass matrix of its tuning, after burn_in draws. Any fixed step size and
/// mass matrix leave the new posterior invariant, and the posterior moves little between EM iterations.
fn sample_sites_persistent(
    chains: &mut Vec<SiteChain>,
    shared: &Arc<SharedModel>,
    tree: &Arc<Tree>,
    alignment: &[u8],
    num_leaves: usize,
    init: &[Vec<f64>],
    settings: &HmcSettings,
    burn_in: usize,
    verbosity: Verbosity,
    label: &str,
) -> Vec<SiteSamples> {
    let num_sites = init.len();
    let progress = SamplingProgress::new(label, num_sites, verbosity);
    let map_metric = settings.map_metric;
    // The workspace is only allocated while a site is sampled, so that the kept chains are small
    let free_buffers = |chain: &mut SiteChain| {
        let mut math = chain.math_mut();
        let logp = math.logp_func_mut();
        logp.leaves = Vec::new();
        logp.workspace = Workspace::new(0, 0);
    };
    let burn_in = if chains.is_empty() {
        *chains = (0..num_sites)
            .into_par_iter()
            .map(|site| {
                let mut logp = new_site_logp(shared, tree, alignment, num_leaves, site);
                if map_metric {
                    let precond = logp.preconditioner(&init[site]);
                    logp = logp.with_precond(precond);
                }
                let mut chain = new_site_chain(logp, &init[site], settings, site);
                free_buffers(&mut chain);
                chain
            })
            .collect();
        // The tuning draws already move the chains into the posterior
        0
    } else {
        burn_in
    };
    assert_eq!(chains.len(), num_sites);

    let site_samples: Vec<SiteSamples> = chains
        .par_iter_mut()
        .enumerate()
        .map(|(site, chain)| {
            // The preconditioner of the chain stays fixed, so that the chain continues in the same coordinates
            let precond = chain.math().logp_func().precond.clone();
            *chain.math_mut().logp_func_mut() = new_site_logp(shared, tree, alignment, num_leaves, site).with_precond(precond);
            chain
                .refresh_state()
                .unwrap_or_else(|e| panic!("Site {}: could not continue HMC chain: {:?}", site, e));
            let mut samples = draw_site(chain, settings, burn_in, site);
            if settings.marginal {
                let mut logp = new_site_logp(shared, tree, alignment, num_leaves, site);
                samples.log_marginal = site_log_marginal(&mut logp, &samples, settings.seed ^ (site as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
            }
            free_buffers(chain);
            progress.site_done();
            samples
        })
        .collect();

    progress.summary(&site_samples, settings);
    site_samples
}

/// log pi [num_sites] (up to a constant per site) for each of the thinned draws
fn thinned_log_pi(site_samples: &[SiteSamples], num_samples: usize) -> Vec<Vec<SVector<f64, 20>>> {
    (0..num_samples)
        .map(|k| {
            site_samples
                .iter()
                .map(|s| {
                    let x = SVector::<f64, NUM_COORDINATES>::from_column_slice(&s.thinned_draws[k * s.dim..k * s.dim + NUM_COORDINATES]);
                    helmert::coordinates_to_log_freq(&x)
                })
                .collect()
        })
        .collect()
}

/// Helmert coordinates of the thinned draws first..num_samples of every site
fn thinned_coordinates(site_samples: &[SiteSamples], first: usize, num_samples: usize) -> Vec<SVector<f64, NUM_COORDINATES>> {
    site_samples
        .iter()
        .flat_map(|s| {
            (first..num_samples).map(move |k| SVector::from_column_slice(&s.thinned_draws[k * s.dim..k * s.dim + NUM_COORDINATES]))
        })
        .collect()
}

/// Site rates [num_sites] for each of the thinned draws, None if site rates are not sampled
fn thinned_site_rates(site_samples: &[SiteSamples], num_samples: usize) -> Option<Vec<Vec<f64>>> {
    if site_samples.first().map_or(true, |s| s.dim == NUM_COORDINATES) {
        return None;
    }
    Some(
        (0..num_samples)
            .map(|k| site_samples.iter().map(|s| s.thinned_draws[k * s.dim + NUM_COORDINATES].exp()).collect())
            .collect(),
    )
}

/// Average substitution rate over all sites and samples, without normalization. Only the site frequencies
/// enter, the site rates have prior mean 1 and are a correction on top of the normalized MutSel rates.
fn mean_substitution_rate(Mu: &SMatrix<f64, 20, 20>, log_pi_samples: &[Vec<SVector<f64, 20>>], site_weights: &[f64]) -> f64 {
    log_pi_samples.iter().map(|log_pi| batch::mean_substitution_rate(Mu, log_pi, Some(site_weights))).sum::<f64>()
        / log_pi_samples.len() as f64
}

/// M-step: maximizes the log likelihood averaged over the posterior samples of the site frequencies (and site
/// rates, if site_rate_samples are given for the same samples) plus the log prior of the exchangeabilities,
/// with the rate normalization fixed. The log exchangeabilities log_S and the
/// branch lengths are updated in place. sample_weights [sample][site] (mean 1 over the samples of a site) weight the
/// samples of the Laplace E-step with importance weights. Returns the averaged log likelihood at the optimum.
fn m_step(
    parents: &[i32],
    columns: &[&[u8]],
    log_S: &mut [f64],
    branch_lengths: &mut [f64],
    log_pi_samples: &[Vec<SVector<f64, 20>>],
    site_rate_samples: Option<&[Vec<f64>]>,
    rate_scaling: f64,
    prior: &Prior,
    max_iterations: usize,
    verbosity: Verbosity,
    site_weights: &[f64],
    sample_weights: Option<&[Vec<f64>]>,
) -> f64 {
    // L-BFGS on the deterministic objective (given the samples), stopped once an iteration improves it by less
    // than this relative to its value. It starts at the previous Mu and branch lengths and never ends worse.
    const REL_IMPROVEMENT: f64 = 1e-7;

    let num_samples = log_pi_samples.len() as f64;
    let num_branches = branch_lengths.len();

    // Expected log likelihood, objective (expected log likelihood plus log prior) and its gradient at
    // x = [log exchangeabilities, log branch lengths]
    let num_exchangeabilities = optimization::NUM_EXCHANGEABILITIES;
    let evaluate = |x: &[f64]| -> (f64, f64, Vec<f64>) {
        let log_S = &x[..num_exchangeabilities];
        let branch_lengths: Vec<f64> = x[num_exchangeabilities..].iter().map(|l| l.exp()).collect();
        let Mu = Mu(log_S);
        let mut log_likelihood = 0.0;
        let mut grad_Mu = SMatrix::<f64, 20, 20>::zeros();
        let mut grad_branch_lengths = vec![0.0; num_branches];
        for (k, log_pi) in log_pi_samples.iter().enumerate() {
            // With importance weights (Laplace E-step) every sample k has its own weight per site, with mean 1 over k
            let weighted: Option<Vec<f64>> =
                sample_weights.map(|w| w[k].iter().zip(site_weights).map(|(a, b)| a * b).collect());
            let result = batch::log_likelihood_and_gradients(
                parents,
                columns,
                &Mu,
                log_pi,
                &branch_lengths,
                batch::RateScaling::Fixed(rate_scaling),
                site_rate_samples.map(|rates| rates[k].as_slice()),
                Some(weighted.as_deref().unwrap_or(site_weights)),
            );
            log_likelihood += result.log_likelihood / num_samples;
            grad_Mu += result.grad_Mu / num_samples;
            for (sum, g) in grad_branch_lengths.iter_mut().zip(&result.grad_branch_lengths) {
                *sum += g / num_samples;
            }
        }
        let (log_prior, grad_log_prior) = prior.evaluate_exchangeabilities(log_S);
        let mut gradient: Vec<f64> =
            optimization::Mu_backward(log_S, &grad_Mu).iter().zip(&grad_log_prior).map(|(g, p)| g + p).collect();
        gradient.extend(branch_lengths.iter().zip(&grad_branch_lengths).map(|(b, g)| g * b));
        let objective = log_likelihood + log_prior;
        (log_likelihood, objective, gradient)
    };

    let mut x = log_S.to_vec();
    x.extend(branch_lengths.iter().map(|b| b.ln()));
    let start = std::time::Instant::now();
    let num_evaluations = maximize_finite(
        |x| {
            let (_, objective, gradient) = evaluate(x);
            Some((objective, gradient))
        },
        &mut x,
        max_iterations,
        REL_IMPROVEMENT,
    );
    let (log_likelihood, objective, _) = evaluate(&x);
    log_S.copy_from_slice(&x[..num_exchangeabilities]);
    for (b, l) in branch_lengths.iter_mut().zip(&x[num_exchangeabilities..]) {
        *b = l.exp();
    }
    if verbosity.should_print(Verbosity::Min) {
        println!(
            "MUTSEL HMC M-step: expected log likelihood {:.3}, objective {:.3} after {} evaluations with {} samples per site ({:.1}s)",
            log_likelihood,
            objective,
            num_evaluations,
            log_pi_samples.len(),
            start.elapsed().as_secs_f64()
        );
    }
    log_likelihood
}

/// S (upper triangle) and sqrt_pi of every site at the given frequencies, S multiplied by the site rate
fn rate_matrices(
    shared: &SharedModel,
    pi: &[SVector<f64, 20>],
    site_rates: &[f64],
) -> (Vec<SMatrix<f64, 20, 20>>, Vec<SVector<f64, 20>>) {
    pi.par_iter()
        .zip(site_rates)
        .map(|(pi, rate)| {
            let (S, sqrt_pi) = shared.rate_matrix(&pi.map(f64::ln));
            (S * *rate, sqrt_pi)
        })
        .unzip()
}

/// MUTSEL_MEAN: how the posterior is summarized into one site model, "flux" (default) or "arith"
fn flux_matched_mean() -> bool {
    match std::env::var("MUTSEL_MEAN").as_deref() {
        Err(_) | Ok("flux") => true,
        Ok("arith") => false,
        Ok(other) => panic!("MUTSEL_MEAN={other}: use flux or arith"),
    }
}

/// Flux-matched posterior mean site models: stationary frequencies E[pi] and S_ij = E[r pi_i Q_ij] / sqrt(E[pi_i]
/// E[pi_j]), so the reversible model has the posterior mean equilibrium flux of every pair (the pair distribution
/// E[diag(pi) P(t)] matches to first order in t) and the posterior mean frequencies (t to infinity)
fn flux_matched_rate_matrices(site_samples: &[SiteSamples]) -> (Vec<SMatrix<f64, 20, 20>>, Vec<SVector<f64, 20>>) {
    site_samples.iter().map(|s| flux_matched_rate_matrix(&s.mean_pi, &s.mean_flux)).unzip()
}

fn flux_matched_rate_matrix(
    mean_pi: &SVector<f64, 20>,
    mean_flux: &SMatrix<f64, 20, 20>,
) -> (SMatrix<f64, 20, 20>, SVector<f64, 20>) {
    let sqrt_pi = mean_pi.map(f64::sqrt);
    let mut S = SMatrix::<f64, 20, 20>::zeros();
    for i in 0..20 {
        for j in (i + 1)..20 {
            S[(i, j)] = mean_flux[(i, j)] / (sqrt_pi[i] * sqrt_pi[j]);
            S[(j, i)] = S[(i, j)];
        }
    }
    (S, sqrt_pi)
}

/// MUTSEL_TREE_DRAWS_MODE: marginal (default) gives the posterior draws for the tree search importance weights, so
/// that their mixture estimates the marginal likelihood of every site; equal weights them equally (the posterior
/// mean of the likelihood, which counts the data twice)
fn tree_draws_marginal() -> bool {
    match std::env::var("MUTSEL_TREE_DRAWS_MODE").as_deref() {
        Err(_) | Ok("marginal") => true,
        Ok("equal") => false,
        Ok(other) => panic!("MUTSEL_TREE_DRAWS_MODE={other}: use marginal or equal"),
    }
}

/// The posterior draws of a site for the tree search (indices into its thinned draws) and their masses P_j.
/// marginal: the thinned draws sorted by the site rate (with site rates, else by the substitution rate of the draw)
/// in num_tree_draws strata of equal size (up to one draw), the median draw of every stratum with the stratum's
/// share of the draws as mass. equal: evenly spaced draws with mass 1 / num_tree_draws.
fn tree_draw_selection(shared: &SharedModel, samples: &SiteSamples, num_tree_draws: usize, marginal: bool) -> Vec<(usize, f64)> {
    let draws: Vec<&[f64]> = samples.thinned_draws.chunks_exact(samples.dim).collect();
    let n = draws.len();
    assert!(num_tree_draws <= n, "MUTSEL_TREE_DRAWS={} is more than the {} thinned draws per site", num_tree_draws, n);
    if !marginal {
        return (0..num_tree_draws).map(|j| (((j + 1) * n) / num_tree_draws - 1, 1.0 / num_tree_draws as f64)).collect();
    }
    let key = |draw: &[f64]| {
        if shared.site_rate_prior.is_some() {
            draw[NUM_COORDINATES]
        } else {
            let eval = shared.evaluate_position(draw);
            model::substitution_rate(&eval.S, &eval.sqrt_pi).ln()
        }
    };
    let keys: Vec<f64> = draws.iter().map(|d| key(d)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| keys[a].total_cmp(&keys[b]));
    (0..num_tree_draws)
        .map(|j| {
            let (lo, hi) = (j * n / num_tree_draws, (j + 1) * n / num_tree_draws);
            (order[lo + (hi - lo) / 2], (hi - lo) as f64 / n as f64)
        })
        .collect()
}

/// Site models of the tree search with num_tree_draws posterior draws per site (site-major, see
/// tree_draw_selection), their weights (summing to 1 per site) and their log likelihoods at the tree of the final
/// sampling. With MUTSEL_TREE_DRAWS_MODE=marginal the weights are w_j proportional to P_j / L_j(b0), so that
/// sum_j w_j L_j(b) estimates p(y | b) / p(y | b0) up to a constant per site (importance sampling with the posterior at
/// b0 as proposal, exact at b0).
fn tree_draw_models(
    shared: &SharedModel,
    tree: &Tree,
    alignment: &[u8],
    num_leaves: usize,
    site_samples: &[SiteSamples],
    num_tree_draws: usize,
    marginal: bool,
) -> (Vec<SMatrix<f64, 20, 20>>, Vec<SVector<f64, 20>>, Vec<f64>, Vec<usize>, Vec<f64>) {
    let per_site: Vec<_> = site_samples
        .par_iter()
        .enumerate()
        .map_init(
            || Workspace::new(tree.num_nodes(), num_leaves),
            |workspace, (site, samples)| {
                let leaves = &alignment[site * num_leaves..(site + 1) * num_leaves];
                let selection = tree_draw_selection(shared, samples, num_tree_draws, marginal);
                let mut models = Vec::with_capacity(num_tree_draws);
                let mut log_weights = Vec::with_capacity(num_tree_draws);
                let mut log_liks = Vec::with_capacity(num_tree_draws);
                for &(index, mass) in &selection {
                    let eval = shared.evaluate_position(&samples.thinned_draws[index * samples.dim..(index + 1) * samples.dim]);
                    let log_lik = phylo_grad::calculate_gradients_single_column(
                        &tree.parents,
                        leaves,
                        &tree.branch_lengths,
                        eval.S.as_view(),
                        eval.sqrt_pi.as_view(),
                        workspace,
                        None,
                    )
                    .log_likelihood;
                    log_weights.push(if marginal { mass.ln() - log_lik } else { mass.ln() });
                    log_liks.push(log_lik);
                    models.push((eval.S, eval.sqrt_pi));
                }
                let norm = log_sum_exp(log_weights.iter().copied());
                let weights: Vec<f64> = log_weights.iter().map(|w| (w - norm).exp()).collect();
                (models, weights, selection.iter().map(|s| s.0).collect::<Vec<_>>(), log_liks)
            },
        )
        .collect();
    let mut S = Vec::with_capacity(site_samples.len() * num_tree_draws);
    let mut sqrt_pi = Vec::with_capacity(site_samples.len() * num_tree_draws);
    let (mut weights, mut indices, mut log_liks) = (vec![], vec![], vec![]);
    for (models, w, i, l) in per_site {
        for (s, p) in models {
            S.push(s);
            sqrt_pi.push(p);
        }
        weights.extend(w);
        indices.extend(i);
        log_liks.extend(l);
    }
    (S, sqrt_pi, weights, indices, log_liks)
}

/// E-step of the Monte Carlo EM (MUTSEL_ESTEP): NUTS draws from the persistent chains (nuts, the default), or draws
/// from the Laplace approximation of every site's posterior (laplace), optionally reweighted to the posterior with
/// importance weights (laplace_is). fixed_draws (MUTSEL_LAPLACE_FIXED_DRAWS, 1 by default) uses the same standard
/// normal draws in every EM iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
enum EStep {
    Nuts,
    Laplace { importance: bool, fixed_draws: bool },
}

fn e_step_mode() -> EStep {
    let fixed_draws = env_or("MUTSEL_LAPLACE_FIXED_DRAWS", 1u8) != 0;
    match std::env::var("MUTSEL_ESTEP").as_deref() {
        Err(_) | Ok("nuts") => EStep::Nuts,
        Ok("laplace") => EStep::Laplace { importance: false, fixed_draws },
        Ok("laplace_is") => EStep::Laplace { importance: true, fixed_draws },
        Ok(other) => panic!("MUTSEL_ESTEP={other}: use nuts, laplace or laplace_is"),
    }
}

/// Result of laplace_e_step
struct LaplaceDraws {
    /// num_samples draws per site in thinned_draws (the other fields are not filled)
    samples: Vec<SiteSamples>,
    /// The mode of every site
    modes: Vec<Vec<f64>>,
    /// Importance weights [sample][site] with mean 1 over the samples of a site, if requested
    weights: Option<Vec<Vec<f64>>>,
}

/// Laplace E-step: for every site the mode of its posterior (L-BFGS from init[site]) and the inverse of the negative
/// Hessian there (SiteLogp::preconditioner), and num_samples draws mode + L z from this Gaussian in antithetic pairs
/// (z, -z), so that their mean is the mode. With importance, every draw gets the self-normalized importance weight
/// p(x) / N(x; mode, L L^T) (mean 1 over the draws of a site), which corrects the M-step towards the exact posterior
/// as far as the draws allow. The draws only depend on seed and the site.
fn laplace_e_step(
    shared: &Arc<SharedModel>,
    tree: &Arc<Tree>,
    alignment: &[u8],
    num_leaves: usize,
    init: &[Vec<f64>],
    num_samples: usize,
    seed: u64,
    importance: bool,
    site_weights: &[f64],
    verbosity: Verbosity,
    label: &str,
) -> LaplaceDraws {
    let start = std::time::Instant::now();
    let dim = shared.dim();
    let num_failed = AtomicUsize::new(0);
    let per_site: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..init.len())
        .into_par_iter()
        .map(|site| {
            let mut logp = new_site_logp(shared, tree, alignment, num_leaves, site);
            let (center, L) = match logp.preconditioner(&init[site]) {
                Some(precond) => (precond.center.clone(), precond.L.clone()),
                None => {
                    // The posterior is not finite around the start: unit covariance there, the importance
                    // weights (if any) correct for it
                    num_failed.fetch_add(1, Ordering::Relaxed);
                    (DVector::from_column_slice(&init[site]), DMatrix::identity(dim, dim))
                }
            };
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ (site as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut uniform = || ((nuts_rs::rand::Rng::next_u64(&mut rng) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let mut draws = Vec::with_capacity(num_samples * dim);
            let mut log_weights = Vec::with_capacity(num_samples);
            let mut z = DVector::<f64>::zeros(dim);
            let mut gradient = vec![0.0; dim];
            for k in 0..num_samples {
                if k % 2 == 0 {
                    // Box-Muller
                    for i in 0..dim {
                        let (u1, u2) = (uniform(), uniform());
                        z[i] = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                    }
                } else {
                    z.neg_mut();
                }
                let x = &center + &L * &z;
                if importance {
                    // log p(x) - log N(x; center, L L^T) up to a constant of the site
                    log_weights.push(logp.logp_x(x.as_slice(), &mut gradient).map_or(f64::NEG_INFINITY, |l| l + 0.5 * z.norm_squared()));
                }
                draws.extend_from_slice(x.as_slice());
            }
            let weights = if importance {
                let norm = log_sum_exp(log_weights.iter().copied());
                log_weights.iter().map(|w| (w - norm).exp() * num_samples as f64).collect()
            } else {
                vec![]
            };
            (draws, center.as_slice().to_vec(), weights)
        })
        .collect();

    let mut samples = Vec::with_capacity(per_site.len());
    let mut modes = Vec::with_capacity(per_site.len());
    let mut site_sample_weights = Vec::with_capacity(per_site.len());
    for (draws, mode, weights) in per_site {
        samples.push(SiteSamples {
            dim,
            thinned_draws: draws,
            mean_pi: SVector::zeros(),
            mean_site_rate: 1.0,
            mean_flux: SMatrix::zeros(),
            num_draws: num_samples,
            ess: f64::NAN,
            num_divergences: 0,
            step_size: 0.0,
            mean_num_steps: 0.0,
            proposal: None,
            bridge_draws: vec![],
            log_marginal: f64::NAN,
        });
        modes.push(mode);
        site_sample_weights.push(weights);
    }
    let weights = importance.then(|| {
        (0..num_samples).map(|k| site_sample_weights.iter().map(|w| w[k]).collect::<Vec<f64>>()).collect::<Vec<_>>()
    });
    if verbosity.should_print(Verbosity::Min) {
        let ess_note = match &weights {
            Some(_) => {
                // ESS of the importance weights as a fraction of the draws, over the columns
                let ess: Vec<f64> = site_sample_weights
                    .iter()
                    .map(|w| w.iter().sum::<f64>().powi(2) / w.iter().map(|w| w * w).sum::<f64>() / num_samples as f64)
                    .collect();
                let mut ess: Vec<f64> = repeat_by_counts(&ess, site_weights).collect();
                ess.sort_by(|a, b| a.total_cmp(b));
                format!(
                    ", ESS of the importance weights / draws median {:.3}, 5% quantile {:.3}, 1% quantile {:.3}",
                    ess[ess.len() / 2],
                    ess[ess.len() / 20],
                    ess[ess.len() / 100]
                )
            }
            None => String::new(),
        };
        println!(
            "MUTSEL HMC {}: Laplace E-step done in {:.1}s, {} draws per site, {} sites without a finite Laplace approximation{}",
            label,
            start.elapsed().as_secs_f64(),
            num_samples,
            num_failed.load(Ordering::Relaxed),
            ess_note
        );
    }
    LaplaceDraws { samples, modes, weights }
}

/// Mu, the global rate normalization and the branch lengths the final sampling is conditioned on
struct FittedModel {
    log_S: Vec<f64>,
    rate_scaling: f64,
    branch_lengths: Vec<f64>,
    /// Initial position of the final chain of every site
    positions: Vec<Vec<f64>>,
    /// The chains of the last E-step (empty without EM), which the final sampling continues if
    /// settings.continue_chains
    chains: Vec<SiteChain>,
    init_coordinates: Vec<SVector<f64, NUM_COORDINATES>>,
    em_log_likelihood: Vec<f64>,
    em_tree_length: Vec<f64>,
    /// Prior of the site rates, with the sd fitted by EM if MUTSEL_SITE_RATE_FIT is set or the prior is learned
    site_rate_prior: Option<SiteRatePrior>,
    /// Prior of the site frequencies (and exchangeabilities): the prior file, or the prior learned by EM
    prior: Arc<Prior>,
    /// The learned mixture of factor analyzers, if the prior is learned
    learned_gmm: Option<LowRankGmm>,
}

/// Prints the mean and the quantiles of site rates (draws over all sites)
fn print_site_rate_summary(label: &str, rates: impl Iterator<Item = f64>) {
    let mut rates: Vec<f64> = rates.collect();
    rates.sort_by(|a, b| a.total_cmp(b));
    let quantile = |q: f64| rates[((rates.len() - 1) as f64 * q).round() as usize];
    let log_sd = {
        let logs: Vec<f64> = rates.iter().map(|r| r.ln()).collect();
        let mean = logs.iter().sum::<f64>() / logs.len() as f64;
        (logs.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / logs.len() as f64).sqrt()
    };
    println!(
        "MUTSEL HMC {}: site rates mean {:.3}, quantiles 5/25/50/75/95% {:.3} {:.3} {:.3} {:.3} {:.3}, sd of log rates {:.3}",
        label,
        rates.iter().sum::<f64>() / rates.len() as f64,
        quantile(0.05),
        quantile(0.25),
        quantile(0.5),
        quantile(0.75),
        quantile(0.95),
        log_sd
    );
}

/// Mu and the branch lengths from the MAP estimate refined with Monte Carlo EM, see sample_internal
fn fit_with_em(
    parents: &[i32],
    branch_lengths: &[f64],
    alignment: &[u8],
    num_leaves: usize,
    verbosity: Verbosity,
    settings: &HmcSettings,
    em: &EmSettings,
    prior: &Arc<Prior>,
    fit_site_rate_sd: bool,
    learn: Option<LearnSettings>,
    site_weights: &[f64],
) -> FittedModel {
    let mut site_rate_prior = prior.site_rate;
    let estep = e_step_mode();
    if verbosity.should_print(Verbosity::Min) {
        println!("MUTSEL HMC: E-step {:?} (MUTSEL_ESTEP=nuts, laplace or laplace_is; MUTSEL_LAPLACE_FIXED_DRAWS=0 for new draws in every iteration)", estep);
    }
    let num_columns: f64 = site_weights.iter().sum();
    let shared_model = |Mu: &SMatrix<f64, 20, 20>, rate_scaling: f64, prior: &Arc<Prior>, site_rate_prior: Option<SiteRatePrior>| {
        Arc::new(
            SharedModel::new(Mu, rate_scaling, Arc::clone(prior)).with_site_rate_prior(site_rate_prior),
        )
    };
    // Hierarchical prior: the prior file is the hyperprior, the per-alignment prior starts at its low-rank
    // approximation after the first E-step (which, like the MAP estimate, uses the prior file)
    let hyperprior = learn.map(|settings| Hyperprior::new(prior, settings.strength));
    let mut learned_gmm = learn.map(|settings| LowRankGmm::from_gmm(&prior.site_frequencies, settings.rank));
    let mut current_prior = Arc::clone(prior);
    let columns = alignment_columns(alignment, num_leaves);
    // The joint MAP estimate of Mu, the site frequencies and the branch lengths
    let map_start = std::time::Instant::now();
    let map = map_estimate(parents, &columns, branch_lengths, prior, em.map_convergence, verbosity, Some(site_weights));
    if verbosity.should_print(Verbosity::Min) {
        println!("MUTSEL HMC: MAP estimate done in {:.1}s", map_start.elapsed().as_secs_f64());
    }
    let MapEstimate { mut log_S, mut branch_lengths, coordinates: init_coordinates } = map;
    let init_log_pi: Vec<SVector<f64, 20>> =
        init_coordinates.iter().map(helmert::coordinates_to_log_freq).collect();

    // Initial normalization: average substitution rate 1 at the initial frequencies, the same as in the
    // MAP estimate, so the branch lengths stay valid.
    let mut rate_scaling = 1.0 / mean_substitution_rate(&Mu(&log_S), &[init_log_pi], site_weights);
    if verbosity.should_print(Verbosity::Min) {
        println!(
            "MUTSEL HMC: starting from the MAP estimate, tree length {:.4}, rate normalization 1/{:.5}",
            branch_lengths.iter().sum::<f64>(),
            1.0 / rate_scaling
        );
    }
    let mut positions: Vec<Vec<f64>> = init_coordinates
        .iter()
        .map(|x| with_initial_log_rate(x.as_slice().to_vec(), site_rate_prior))
        .collect();

    let mut chains: Vec<SiteChain> = Vec::new();
    let mut em_log_likelihood = Vec::with_capacity(em.iterations);
    let mut em_tree_length = Vec::with_capacity(em.iterations);
    for iteration in 0..em.iterations {
        let label = format!("EM iteration {}", iteration + 1);
        let old_Mu = Mu(&log_S);
        let shared = shared_model(&old_Mu, rate_scaling, &current_prior, site_rate_prior);
        let tree = Arc::new(Tree::new(parents, &branch_lengths));
        let em_settings = em.hmc_settings(&settings, iteration);
        // sample_weights [sample][site]: importance weights of the Laplace draws (MUTSEL_ESTEP=laplace_is), else None
        let (site_samples, sample_weights) = match estep {
            EStep::Nuts => {
                let site_samples = sample_sites_persistent(
                    &mut chains,
                    &shared,
                    &tree,
                    alignment,
                    num_leaves,
                    &positions,
                    &em_settings,
                    em.num_burn_in,
                    verbosity,
                    &label,
                );
                // The last draw, which is the last thinned draw, for the final sampling
                positions = site_samples
                    .iter()
                    .map(|s| s.thinned_draws[(em.num_samples - 1) * s.dim..].to_vec())
                    .collect();
                (site_samples, None)
            }
            EStep::Laplace { importance, fixed_draws } => {
                // Common random numbers: the same standard normal draws in every iteration, so that the E-step is a
                // deterministic function of Mu, the branch lengths and the prior
                let seed = if fixed_draws { settings.seed } else { em_settings.seed };
                let laplace = laplace_e_step(&shared, &tree, alignment, num_leaves, &positions, em.num_samples, seed, importance, site_weights, verbosity, &label);
                // The modes start the next E-step (and the final sampling)
                positions = laplace.modes;
                (laplace.samples, laplace.weights)
            }
        };

        // The last thinned draws are the furthest from the chain starts
        let (mstep_samples, mstep_iterations) = em.mstep_schedule(iteration);
        let log_pi_samples = thinned_log_pi(&site_samples, em.num_samples);
        let site_rate_samples = thinned_site_rates(&site_samples, em.num_samples);
        let coordinate_samples =
            learn.map(|_| thinned_coordinates(&site_samples, em.num_samples - mstep_samples, em.num_samples));
        drop(site_samples);
        if fixed_site_rate_sd().is_none() && let Some(rates) = &site_rate_samples {
            if verbosity.should_print(Verbosity::Min) {
                print_site_rate_summary(&label, rates.iter().flat_map(|r| repeat_by_counts(r, site_weights)));
            }
            if let Some(hyperprior) = &hyperprior {
                let first = em.num_samples - mstep_samples;
                let fitted = hyperprior.fit_site_rate((first..em.num_samples).flat_map(|k| {
                    let sample_weights = &sample_weights;
                    rates[k].iter().zip(site_weights).enumerate().map(move |(s, (r, w))| {
                        (r.ln(), w / mstep_samples as f64 * sample_weights.as_ref().map_or(1.0, |sw| sw[k][s]))
                    })
                }));
                if verbosity.should_print(Verbosity::Min) {
                    println!(
                        "MUTSEL HMC prior M-step: sd of the log site rates {:.4} (was {:.4}, hyperprior {:.4})",
                        fitted.map_or(0.0, |p| p.sd),
                        site_rate_prior.map_or(0.0, |p| p.sd),
                        prior.site_rate.map_or(0.0, |p| p.sd)
                    );
                }
                site_rate_prior = fitted;
            } else if fit_site_rate_sd {
                let fitted = SiteRatePrior::fit_weighted(rates.iter().enumerate().flat_map(|(k, r)| {
                    let sample_weights = &sample_weights;
                    r.iter().zip(site_weights).enumerate().map(move |(s, (r, w))| (r.ln(), w * sample_weights.as_ref().map_or(1.0, |sw| sw[k][s])))
                }));
                if verbosity.should_print(Verbosity::Min) {
                    println!(
                        "MUTSEL HMC M-step: sd of the log site rates {:.4} (was {:.4})",
                        fitted.sd,
                        site_rate_prior.map_or(0.0, |p| p.sd)
                    );
                }
                site_rate_prior = Some(fitted);
            }
        }
        if let (Some(gmm), Some(hyperprior), Some(points), Some(settings)) =
            (learned_gmm.as_mut(), &hyperprior, &coordinate_samples, learn)
        {
            // points: mstep_samples per pattern, in the order of the patterns
            let first = em.num_samples - mstep_samples;
            let point_weights: Vec<f64> = site_weights
                .iter()
                .enumerate()
                .flat_map(|(s, &w)| {
                    let sample_weights = &sample_weights;
                    (first..em.num_samples)
                        .map(move |k| w / mstep_samples as f64 * sample_weights.as_ref().map_or(1.0, |sw| sw[k][s]))
                })
                .collect();
            let report = gmm.fit(points, &point_weights, hyperprior, settings.max_iterations);
            current_prior = Arc::new(Prior {
                site_frequencies: gmm.to_gmm().expect("L-BFGS keeps the covariances positive definite"),
                site_rate: site_rate_prior,
                ..(**prior).clone()
            });
            if verbosity.should_print(Verbosity::Min) {
                print_prior_mstep(&label, &report, gmm, prior, num_columns as usize);
            }
        }
        let log_likelihood = m_step(
            parents,
            &columns,
            &mut log_S,
            &mut branch_lengths,
            &log_pi_samples[em.num_samples - mstep_samples..],
            site_rate_samples.as_deref().map(|rates| &rates[em.num_samples - mstep_samples..]),
            rate_scaling,
            prior,
            mstep_iterations,
            verbosity,
            site_weights,
            sample_weights.as_deref().map(|w| &w[em.num_samples - mstep_samples..]),
        );

        let new_Mu = Mu(&log_S);
        let new_rate_scaling = 1.0 / mean_substitution_rate(&new_Mu, &log_pi_samples, site_weights);
        // Rescale the branch lengths so the likelihood is unchanged with the new normalization
        for b in branch_lengths.iter_mut() {
            *b *= rate_scaling / new_rate_scaling;
        }
        rate_scaling = new_rate_scaling;

        let tree_length: f64 = branch_lengths.iter().sum();
        let max_rel_Mu_change = (0..20)
            .flat_map(|i| (0..20).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| ((new_Mu[(i, j)] - old_Mu[(i, j)]) / old_Mu[(i, j)]).abs())
            .fold(0.0, f64::max);
        em_log_likelihood.push(log_likelihood);
        em_tree_length.push(tree_length);
        if verbosity.should_print(Verbosity::Min) {
            println!(
                "MUTSEL HMC {}: expected log likelihood {:.3}, tree length {:.4}, rate normalization 1/{:.5}, max relative change of Mu {:.4}",
                label,
                log_likelihood,
                tree_length,
                1.0 / rate_scaling,
                max_rel_Mu_change
            );
        }
        if let Some(change) = em.tree_length_change(&em_tree_length) {
            if change < em.tree_length_tolerance {
                println!(
                    "MUTSEL HMC: EM converged after {} iterations, tree length changed by {:.2}% over the last {} iterations",
                    iteration + 1,
                    100.0 * change,
                    em.window
                );
                break;
            }
        }
        if iteration + 1 == em.iterations && em.tree_length_tolerance > 0.0 {
            println!("MUTSEL HMC: WARNING: EM stopped after the maximum of {} iterations without converging", em.iterations);
        }
    }

    FittedModel {
        log_S,
        rate_scaling,
        branch_lengths,
        positions,
        chains,
        init_coordinates,
        em_log_likelihood,
        em_tree_length,
        site_rate_prior,
        prior: current_prior,
        learned_gmm,
    }
}

/// Settings of the stochastic approximation EM (MUTSEL_SAEM=1), which replaces the Monte Carlo EM of fit_with_em
#[derive(Debug, Clone, Copy)]
pub struct SaemSettings {
    /// Maximum number of iterations (E-step and M-step)
    pub iterations: usize,
    /// NUTS draws per site in every E-step after the first; the last one is the site's state of the iteration
    pub draws: usize,
    /// Minimum number of iterations of the warm-up phase, whose M-steps use the states of only the last warmup_window
    /// iterations. The warm-up ends once the tree length has stopped drifting (see warmup_done), at the latest after
    /// max_warmup iterations: averaging over the states of older iterations damps the remaining movement of Mu and the
    /// branch lengths, so ending it early freezes the fit short of the fixed point
    pub warmup: usize,
    pub max_warmup: usize,
    /// Number of the last iterations whose tree lengths the linear trend of warmup_done is fitted to
    pub trend_window: usize,
    /// Number of the last iterations whose site states the M-step averages over during the warm-up
    pub warmup_window: usize,
    /// After the warm-up the window grows by one state per iteration up to this size (the stochastic approximation
    /// with step size 1/k over the states since the warm-up, truncated to the last max_window)
    pub max_window: usize,
    /// Maximum number of L-BFGS iterations of the M-step of Mu and the branch lengths (warm-started)
    pub mstep_iterations: usize,
    /// Maximum number of L-BFGS iterations of the M-step of the learned prior (warm-started)
    pub prior_iterations: usize,
    /// SAEM stops once the window is full and the tree length changed by less than this fraction over the last
    /// `tol_window` iterations
    pub tree_length_tolerance: f64,
    pub tol_window: usize,
    /// Draws per site of every warm-up E-step for the Newton step on the tree length scale (tree_scale_step) after
    /// the M-step, 0 without it
    pub newton_draws: usize,
    /// Site states per iteration: the last `samples` thinned draws of every E-step each become a state, so the M-step
    /// averages over window * samples draws per site. Few draws per site bias the M-step fixed point (shorter long
    /// branches, like Monte Carlo EM with 2 samples), so the warm-up needs several
    pub samples: usize,
}

impl SaemSettings {
    /// The default fit of MUTSEL_BAYES; None (Monte Carlo EM instead) with MUTSEL_SAEM=0. Reads MUTSEL_SAEM_ITERATIONS, MUTSEL_SAEM_DRAWS, MUTSEL_SAEM_WARMUP,
    /// MUTSEL_SAEM_MAX_WARMUP, MUTSEL_SAEM_TREND_WINDOW, MUTSEL_SAEM_WARMUP_WINDOW, MUTSEL_SAEM_WINDOW, MUTSEL_SAEM_MSTEP_ITERATIONS, MUTSEL_SAEM_PRIOR_ITERATIONS,
    /// MUTSEL_SAEM_TOL, MUTSEL_SAEM_TOL_WINDOW and MUTSEL_SAEM_NEWTON (draws per site of the Newton step on the tree
    /// length scale during the warm-up, 0 = off).
    pub fn from_env() -> Option<SaemSettings> {
        if env_or("MUTSEL_SAEM", 1u8) == 0 {
            return None;
        }
        let settings = SaemSettings {
            iterations: env_or("MUTSEL_SAEM_ITERATIONS", 150),
            draws: env_or("MUTSEL_SAEM_DRAWS", 10),
            warmup: env_or("MUTSEL_SAEM_WARMUP", 20),
            max_warmup: env_or("MUTSEL_SAEM_MAX_WARMUP", 100),
            trend_window: env_or("MUTSEL_SAEM_TREND_WINDOW", 20),
            warmup_window: env_or("MUTSEL_SAEM_WARMUP_WINDOW", 2),
            max_window: env_or("MUTSEL_SAEM_WINDOW", 2),
            mstep_iterations: env_or("MUTSEL_SAEM_MSTEP_ITERATIONS", 5),
            prior_iterations: env_or("MUTSEL_SAEM_PRIOR_ITERATIONS", 20),
            tree_length_tolerance: env_or("MUTSEL_SAEM_TOL", 0.005),
            tol_window: env_or("MUTSEL_SAEM_TOL_WINDOW", 10),
            newton_draws: env_or("MUTSEL_SAEM_NEWTON", 0),
            samples: env_or("MUTSEL_SAEM_SAMPLES", 4),
        };
        assert!(settings.samples >= 1 && settings.samples <= settings.draws, "MUTSEL_SAEM_SAMPLES must be between 1 and MUTSEL_SAEM_DRAWS");
        assert!(settings.draws >= 1 && settings.warmup_window >= 1 && settings.max_window >= 1, "MUTSEL_SAEM_*: draws and windows must be at least 1");
        Some(settings)
    }

    /// Number of the last site states the M-step of iteration (0-based) averages over, given the iteration at which
    /// the warm-up ended (None while it lasts)
    fn window(&self, iteration: usize, averaging_start: Option<usize>) -> usize {
        match averaging_start {
            None => self.warmup_window.min(iteration + 1),
            Some(start) => (self.warmup_window + iteration + 1 - start).min(self.max_window),
        }
    }

    /// Relative change of the tree length over tol_window iterations projected from the least-squares slope of the
    /// last trend_window tree lengths (None with fewer)
    fn projected_drift(&self, tree_lengths: &[f64]) -> Option<f64> {
        let n = self.trend_window.max(2);
        if tree_lengths.len() < n {
            return None;
        }
        let y = &tree_lengths[tree_lengths.len() - n..];
        let x_mean = (n as f64 - 1.0) / 2.0;
        let y_mean = y.iter().sum::<f64>() / n as f64;
        let (mut sxy, mut sxx) = (0.0, 0.0);
        for (i, v) in y.iter().enumerate() {
            let dx = i as f64 - x_mean;
            sxy += dx * (v - y_mean);
            sxx += dx * dx;
        }
        Some((sxy / sxx * self.tol_window as f64 / y_mean).abs())
    }

    /// Whether the warm-up ends before iteration (0-based), given the tree lengths of the iterations so far: after at
    /// least `warmup` iterations once the projected drift is below the tolerance, at the latest after max_warmup
    fn warmup_done(&self, iteration: usize, tree_lengths: &[f64]) -> bool {
        iteration >= self.max_warmup.max(self.warmup)
            || (iteration >= self.warmup && self.projected_drift(tree_lengths).is_some_and(|d| d < self.tree_length_tolerance))
    }

    /// NUTS settings of an E-step: `draws` draws per site after the tuning of the first, keeping the last one
    fn hmc_settings(&self, settings: &HmcSettings, em: &EmSettings, iteration: usize) -> HmcSettings {
        HmcSettings {
            num_tune: em.num_tune,
            num_draws: self.draws as u64,
            target_ess: 0,
            max_draws: self.draws as u64,
            num_output_samples: self.newton_draws.max(self.samples).clamp(1, self.draws),
            seed: settings.seed.wrapping_add(iteration as u64 + 1),
            marginal: false,
            map_metric: settings.map_metric,
            ess_on_flux: false,
            continue_chains: false,
        }
    }
}

/// The site state of one SAEM iteration: log pi (up to a constant), the site rate and the Helmert coordinates of
/// every pattern
struct SiteState {
    log_pi: Vec<SVector<f64, 20>>,
    site_rates: Option<Vec<f64>>,
    coordinates: Vec<SVector<f64, NUM_COORDINATES>>,
}

/// Result of tree_scale_step
struct TreeScaleStep {
    /// Factor the branch lengths are multiplied with (1 if no step)
    factor: f64,
    /// Estimated change of the marginal log likelihood from the parameters of the E-step to the M-step result, and
    /// to the M-step result with the scaled branch lengths
    gain_mstep: f64,
    gain_scaled: f64,
    /// Median over the sites of the effective sample size of the importance weights at the chosen factor / draws
    median_ess: f64,
}

/// Newton step of the marginal log likelihood along the overall scale of the branch lengths. EM converges slowly along
/// this direction: the site posteriors absorb most of a change of the tree length, so the M-step, which keeps the
/// posteriors of the E-step fixed, moves the tree length only by a small fraction of the way. The marginal log
/// likelihood relative to the parameters of the E-step (Mu_old, scale_old, branch_old, at which the draws were made)
/// is estimated by importance sampling per site, log p(y_s | theta) - log p(y_s | theta_old) = log mean_k
/// p(y_s | x_k, theta) / p(y_s | x_k, theta_old), at the M-step result with the branch lengths times exp(u) for
/// u = -h, 0, h. The maximum of the parabola through these (at most a factor max_factor away) is taken if its
/// estimate is better than u = 0.
#[allow(clippy::too_many_arguments)]
fn tree_scale_step(
    parents: &[i32],
    columns: &[&[u8]],
    Mu_old: &SMatrix<f64, 20, 20>,
    scale_old: f64,
    branch_old: &[f64],
    Mu_new: &SMatrix<f64, 20, 20>,
    scale_new: f64,
    branch_new: &[f64],
    log_pi_draws: &[Vec<SVector<f64, 20>>],
    site_rate_draws: Option<&[Vec<f64>]>,
    site_weights: &[f64],
) -> TreeScaleStep {
    const H: f64 = 0.1;
    let max_u = 1.25f64.ln();
    let num_draws = log_pi_draws.len();
    let num_sites = site_weights.len();
    let site_lls = |Mu: &SMatrix<f64, 20, 20>, scale: f64, branch_lengths: &[f64]| -> Vec<Vec<f64>> {
        (0..num_draws)
            .map(|k| {
                batch::site_log_likelihoods(parents, columns, Mu, &log_pi_draws[k], branch_lengths, scale, site_rate_draws.map(|r| r[k].as_slice()))
            })
            .collect()
    };
    let old = site_lls(Mu_old, scale_old, branch_old);
    // log importance weights [draw][site] at the branch lengths branch_new * exp(u)
    let log_weights = |u: f64| -> Vec<Vec<f64>> {
        let scaled: Vec<f64> = branch_new.iter().map(|b| b * u.exp()).collect();
        let new = site_lls(Mu_new, scale_new, &scaled);
        new.iter().zip(&old).map(|(n, o)| n.iter().zip(o).map(|(a, b)| a - b).collect()).collect()
    };
    let gain = |lw: &[Vec<f64>]| -> f64 {
        batch::deterministic_sum(num_sites, 0.0, |site| {
            let m = lw.iter().map(|w| w[site]).fold(f64::NEG_INFINITY, f64::max);
            let mean = lw.iter().map(|w| (w[site] - m).exp()).sum::<f64>() / num_draws as f64;
            site_weights[site] * (m + mean.ln())
        })
    };
    let median_ess = |lw: &[Vec<f64>]| -> f64 {
        let mut ess: Vec<f64> = (0..num_sites)
            .map(|site| {
                let m = lw.iter().map(|w| w[site]).fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = lw.iter().map(|w| (w[site] - m).exp()).collect();
                w.iter().sum::<f64>().powi(2) / w.iter().map(|x| x * x).sum::<f64>() / num_draws as f64
            })
            .collect();
        ess.sort_by(f64::total_cmp);
        ess[num_sites / 2]
    };
    let lw0 = log_weights(0.0);
    let (f0, fm, fp) = (gain(&lw0), gain(&log_weights(-H)), gain(&log_weights(H)));
    let curvature = (fp - 2.0 * f0 + fm) / (H * H);
    let slope = (fp - fm) / (2.0 * H);
    let u = if curvature < 0.0 {
        (-slope / curvature).clamp(-max_u, max_u)
    } else if fp.max(fm) > f0 {
        max_u.copysign(fp - fm)
    } else {
        0.0
    };
    let no_step = TreeScaleStep { factor: 1.0, gain_mstep: f0, gain_scaled: f0, median_ess: median_ess(&lw0) };
    if u == 0.0 || !u.is_finite() {
        return no_step;
    }
    let lw = log_weights(u);
    let f = gain(&lw);
    if !(f > f0) {
        return no_step;
    }
    TreeScaleStep { factor: u.exp(), gain_mstep: f0, gain_scaled: f, median_ess: median_ess(&lw) }
}

/// Mu and the branch lengths with stochastic approximation EM (MUTSEL_SAEM=1) instead of fit_with_em: every
/// iteration continues the persistent site chains by only saem.draws draws and keeps the last draw as the site's
/// state, and the M-step averages the log likelihood over the states of the last window(iteration) iterations
/// (warm-started L-BFGS with at most saem.mstep_iterations iterations). During the warm-up the window is short, so
/// Mu and the branch lengths move quickly; afterwards it grows by one state per iteration up to saem.max_window,
/// which averages the Monte Carlo noise over the iterations instead of within an E-step. The fixed point is the one
/// of fit_with_em. The learned prior and the sd of the site rates are fitted to the states of the same window.
fn fit_with_saem(
    parents: &[i32],
    branch_lengths: &[f64],
    alignment: &[u8],
    num_leaves: usize,
    verbosity: Verbosity,
    settings: &HmcSettings,
    em: &EmSettings,
    saem: &SaemSettings,
    prior: &Arc<Prior>,
    fit_site_rate_sd: bool,
    learn: Option<LearnSettings>,
    site_weights: &[f64],
    init_map: Option<MapEstimate>,
) -> FittedModel {
    let start = std::time::Instant::now();
    let mut site_rate_prior = prior.site_rate;
    let num_columns: f64 = site_weights.iter().sum();
    let hyperprior = learn.map(|settings| Hyperprior::new(prior, settings.strength));
    let mut learned_gmm = learn.map(|settings| LowRankGmm::from_gmm(&prior.site_frequencies, settings.rank));
    let mut current_prior = Arc::clone(prior);
    let columns = alignment_columns(alignment, num_leaves);
    let map_start = std::time::Instant::now();
    let from_file = init_map.is_some();
    let map = init_map
        .unwrap_or_else(|| map_estimate(parents, &columns, branch_lengths, prior, em.map_convergence, verbosity, Some(site_weights)));
    if verbosity.should_print(Verbosity::Min) {
        if from_file {
            println!("MUTSEL HMC: start from the given MAP estimate (generalized-normal by default, or MUTSEL_INIT_MAP) instead of the joint MAP estimate of this model");
        } else {
            println!("MUTSEL HMC: MAP estimate done in {:.1}s", map_start.elapsed().as_secs_f64());
        }
    }
    let MapEstimate { mut log_S, mut branch_lengths, coordinates: init_coordinates } = map;
    let init_log_pi: Vec<SVector<f64, 20>> = init_coordinates.iter().map(helmert::coordinates_to_log_freq).collect();
    let mut rate_scaling = 1.0 / mean_substitution_rate(&Mu(&log_S), &[init_log_pi], site_weights);
    if verbosity.should_print(Verbosity::Min) {
        println!(
            "MUTSEL HMC SAEM: starting from the MAP estimate, tree length {:.4}, rate normalization 1/{:.5}",
            branch_lengths.iter().sum::<f64>(),
            1.0 / rate_scaling
        );
    }
    let mut positions: Vec<Vec<f64>> =
        init_coordinates.iter().map(|x| with_initial_log_rate(x.as_slice().to_vec(), site_rate_prior)).collect();

    let mut chains: Vec<SiteChain> = Vec::new();
    let mut states: std::collections::VecDeque<SiteState> = std::collections::VecDeque::new();
    let mut em_log_likelihood = Vec::with_capacity(saem.iterations);
    let mut em_tree_length = Vec::with_capacity(saem.iterations);
    let mut averaging_start: Option<usize> = None;
    for iteration in 0..saem.iterations {
        let label = format!("SAEM iteration {}", iteration + 1);
        if averaging_start.is_none() && saem.warmup_done(iteration, &em_tree_length) {
            averaging_start = Some(iteration);
            if verbosity.should_print(Verbosity::Min) {
                println!(
                    "MUTSEL HMC SAEM: warm-up ended after {} iterations, projected tree length change over {} iterations {:.2}%",
                    iteration,
                    saem.tol_window,
                    100.0 * saem.projected_drift(&em_tree_length).unwrap_or(f64::NAN)
                );
            }
        }
        let estep_start = std::time::Instant::now();
        let old_Mu = Mu(&log_S);
        let (old_rate_scaling, old_branch_lengths) = (rate_scaling, branch_lengths.clone());
        let shared = Arc::new(SharedModel::new(&old_Mu, rate_scaling, Arc::clone(&current_prior)).with_site_rate_prior(site_rate_prior));
        let tree = Arc::new(Tree::new(parents, &branch_lengths));
        let hmc = saem.hmc_settings(settings, em, iteration);
        let site_samples =
            sample_sites_persistent(&mut chains, &shared, &tree, alignment, num_leaves, &positions, &hmc, 0, Verbosity::Quiet, &label);
        // the last draw of every site is its state; with the Newton step there are hmc.num_output_samples draws
        let num_out = hmc.num_output_samples;
        positions = site_samples.iter().map(|s| s.thinned_draws[(num_out - 1) * s.dim..num_out * s.dim].to_vec()).collect();
        let mut draws_log_pi = thinned_log_pi(&site_samples, num_out);
        let mut draws_site_rates = thinned_site_rates(&site_samples, num_out);
        // the last saem.samples draws are the states of this iteration
        let new_states: Vec<SiteState> = (num_out - saem.samples..num_out)
            .map(|k| SiteState {
                log_pi: draws_log_pi[k].clone(),
                site_rates: draws_site_rates.as_ref().map(|r| r[k].clone()),
                coordinates: thinned_coordinates(&site_samples, k, k + 1),
            })
            .collect();
        drop(site_samples);
        if !(saem.newton_draws > 0 && averaging_start.is_none()) {
            draws_log_pi.clear();
            draws_site_rates = None;
        }
        let estep_seconds = estep_start.elapsed().as_secs_f64();

        let window = saem.window(iteration, averaging_start);
        states.extend(new_states);
        while states.len() > window * saem.samples {
            states.pop_front();
        }
        let mstep_start = std::time::Instant::now();
        let log_pi_samples: Vec<Vec<SVector<f64, 20>>> = states.iter().map(|s| s.log_pi.clone()).collect();
        let site_rate_samples: Option<Vec<Vec<f64>>> = states.iter().map(|s| s.site_rates.clone()).collect();

        if fixed_site_rate_sd().is_none() && let Some(rates) = &site_rate_samples {
            let w = states.len() as f64;
            if let Some(hyperprior) = &hyperprior {
                site_rate_prior = hyperprior.fit_site_rate(
                    rates.iter().flat_map(|r| r.iter().zip(site_weights).map(move |(r, sw)| (r.ln(), sw / w))),
                );
            } else if fit_site_rate_sd {
                site_rate_prior =
                    Some(SiteRatePrior::fit_weighted(rates.iter().flat_map(|r| r.iter().zip(site_weights).map(move |(r, sw)| (r.ln(), sw / w)))));
            }
        }
        let mut prior_note = String::new();
        if let (Some(gmm), Some(hyperprior)) = (learned_gmm.as_mut(), &hyperprior) {
            let w = states.len();
            // points: the window's states of every pattern, in the order of the states
            let points: Vec<SVector<f64, NUM_COORDINATES>> = states.iter().flat_map(|s| s.coordinates.iter().copied()).collect();
            let point_weights: Vec<f64> = states.iter().flat_map(|_| site_weights.iter().map(move |&sw| sw / w as f64)).collect();
            let report = gmm.fit(&points, &point_weights, hyperprior, saem.prior_iterations);
            current_prior = Arc::new(Prior {
                site_frequencies: gmm.to_gmm().expect("L-BFGS keeps the covariances positive definite"),
                site_rate: site_rate_prior,
                ..(**prior).clone()
            });
            prior_note = format!(
                ", prior mean log density per site {:.4} ({} evaluations)",
                report.after.log_density / num_columns,
                report.num_evaluations
            );
        }
        let log_likelihood = m_step(
            parents,
            &columns,
            &mut log_S,
            &mut branch_lengths,
            &log_pi_samples,
            site_rate_samples.as_deref(),
            rate_scaling,
            prior,
            saem.mstep_iterations,
            Verbosity::Quiet,
            site_weights,
            None,
        );
        let new_Mu = Mu(&log_S);
        let new_rate_scaling = 1.0 / mean_substitution_rate(&new_Mu, &log_pi_samples, site_weights);
        for b in branch_lengths.iter_mut() {
            *b *= rate_scaling / new_rate_scaling;
        }
        rate_scaling = new_rate_scaling;
        if !draws_log_pi.is_empty() {
            let newton_start = std::time::Instant::now();
            let step = tree_scale_step(
                parents,
                &columns,
                &old_Mu,
                old_rate_scaling,
                &old_branch_lengths,
                &new_Mu,
                rate_scaling,
                &branch_lengths,
                &draws_log_pi,
                draws_site_rates.as_deref(),
                site_weights,
            );
            for b in branch_lengths.iter_mut() {
                *b *= step.factor;
            }
            if verbosity.should_print(Verbosity::Min) {
                println!(
                    "MUTSEL HMC {}: Newton step on the tree length scale: factor {:.4}, estimated marginal log likelihood gain M-step {:.3}, with the step {:.3}, median ESS of the importance weights / draws {:.3} ({} draws, {:.1}s)",
                    label,
                    step.factor,
                    step.gain_mstep,
                    step.gain_scaled,
                    step.median_ess,
                    draws_log_pi.len(),
                    newton_start.elapsed().as_secs_f64()
                );
            }
        }

        let tree_length: f64 = branch_lengths.iter().sum();
        em_log_likelihood.push(log_likelihood);
        em_tree_length.push(tree_length);
        if verbosity.should_print(Verbosity::Min) {
            println!(
                "MUTSEL HMC {}: window {}, expected log likelihood {:.3}, tree length {:.4}, rate normalization 1/{:.5}, site rate sd {:.4}{}, E-step {:.1}s, M-step {:.1}s, total {:.1}s",
                label,
                states.len(),
                log_likelihood,
                tree_length,
                1.0 / rate_scaling,
                site_rate_prior.map_or(0.0, |p| p.sd),
                prior_note,
                estep_seconds,
                mstep_start.elapsed().as_secs_f64(),
                start.elapsed().as_secs_f64()
            );
        }
        let n = em_tree_length.len();
        if averaging_start.is_some() && states.len() == saem.max_window * saem.samples && n > saem.tol_window {
            let change = (em_tree_length[n - 1] - em_tree_length[n - 1 - saem.tol_window]).abs() / em_tree_length[n - 1];
            if change < saem.tree_length_tolerance {
                println!(
                    "MUTSEL HMC: SAEM converged after {} iterations ({:.1}s), tree length changed by {:.2}% over the last {} iterations",
                    iteration + 1,
                    start.elapsed().as_secs_f64(),
                    100.0 * change,
                    saem.tol_window
                );
                break;
            }
        }
        if iteration + 1 == saem.iterations {
            println!("MUTSEL HMC: WARNING: SAEM stopped after the maximum of {} iterations without converging", saem.iterations);
        }
    }
    FittedModel {
        log_S,
        rate_scaling,
        branch_lengths,
        positions,
        chains,
        init_coordinates,
        em_log_likelihood,
        em_tree_length,
        site_rate_prior,
        prior: current_prior,
        learned_gmm,
    }
}

/// Prints the result of the M-step of the learned prior: its objective per site and how far it is from the prior file
fn print_prior_mstep(label: &str, report: &crate::hyperprior::FitReport, gmm: &LowRankGmm, hyperprior: &Prior, num_sites: usize) {
    let weights = gmm.weights();
    let weight_distance: f64 =
        0.5 * weights.iter().zip(hyperprior.site_frequencies.weights()).map(|(w, w0)| (w - w0).abs()).sum::<f64>();
    let mean_shift: f64 = weights
        .iter()
        .zip(gmm.to_gmm().expect("positive definite").means().iter().zip(hyperprior.site_frequencies.means()))
        .map(|(w, (mu, mu0))| w * (mu - mu0).norm())
        .sum();
    println!(
        "MUTSEL HMC {} prior M-step: mean log density per site {:.4} -> {:.4}, log hyperprior {:.3} -> {:.3}, after {} evaluations ({:.1}s); weights differ from the hyperprior by {:.4} (total variation), weighted mean shift of the means {:.4}",
        label,
        report.before.log_density / num_sites as f64,
        report.after.log_density / num_sites as f64,
        report.before.log_hyperprior,
        report.after.log_hyperprior,
        report.num_evaluations,
        report.seconds,
        weight_distance,
        mean_shift
    );
}

/// Mu, the rate normalization and the branch lengths of an earlier run (its hmc.npz output) instead of fitting them,
/// for MUTSEL_FIXED_SHARED. The tree must be the same (same parents). The chains start at the run's initial
/// coordinates, and the site rate prior is the one of the current prior (MUTSEL_PRIOR).
/// The model of an earlier run of the same alignment and tree; first_site: the first column of every pattern
/// With input_branch_lengths (MUTSEL_FIXED_SHARED_TREE) the branch lengths are those of the input tree instead of the
/// run's, and the tree may differ (e.g. with taxa removed for the clade cross-validation).
fn fixed_shared(
    path: &Path,
    parents: &[i32],
    num_sites: usize,
    first_site: &[usize],
    prior: &Prior,
    input_branch_lengths: Option<&[f64]>,
) -> Result<FittedModel> {
    let npz = Npz::read(path)?;
    let run_parents = &npz.get("parents")?.data;
    if input_branch_lengths.is_none()
        && (run_parents.len() != parents.len() || run_parents.iter().zip(parents).any(|(&a, &b)| a != b as f64))
    {
        return Err(format!("The tree of {} is not the tree of this run", path.display()).into());
    }
    let init_coordinates = npz.get("init_coordinates")?.rows::<NUM_COORDINATES>()?;
    if init_coordinates.len() != num_sites {
        return Err(format!("{} has {} sites, this alignment {}", path.display(), init_coordinates.len(), num_sites).into());
    }
    let init_coordinates: Vec<_> = first_site.iter().map(|&site| init_coordinates[site]).collect();
    let fitted = FittedModel {
        log_S: npz.get("log_exchangeabilities")?.data.clone(),
        rate_scaling: npz.get("rate_scaling")?.to_scalar()?,
        branch_lengths: match input_branch_lengths {
            Some(b) => b.to_vec(),
            None => npz.get("branch_lengths")?.data.clone(),
        },
        positions: init_coordinates.iter().map(|x| with_initial_log_rate(x.as_slice().to_vec(), prior.site_rate)).collect(),
        chains: Vec::new(),
        init_coordinates,
        em_log_likelihood: vec![],
        em_tree_length: vec![],
        site_rate_prior: prior.site_rate,
        prior: Arc::new(prior.clone()),
        learned_gmm: None,
    };
    println!(
        "MUTSEL HMC: Mu, rate normalization 1/{:.5} and branch lengths (tree length {:.4}) fixed from {}, no EM",
        1.0 / fitted.rate_scaling,
        fitted.branch_lengths.iter().sum::<f64>(),
        path.display()
    );
    Ok(fitted)
}

/// The joint MAP estimate of another model (MUTSEL_INIT_MAP, e.g. the map.npz of the generalized-normal model
/// MUTSEL{pi_reg/mu_reg/inf}) as the start of SAEM instead of map_estimate: Mu, the branch lengths and the site
/// frequencies (as Helmert coordinates). Both models normalize the rate matrices to a mean substitution rate of 1, so
/// the branch lengths carry over. The tree must be the same (same parents); first_site: the first column of every pattern
fn read_init_map(path: &Path, parents: &[i32], num_sites: usize, first_site: &[usize]) -> Result<MapEstimate> {
    let npz = Npz::read(path)?;
    let run_parents = &npz.get("parents")?.data;
    if run_parents.len() != parents.len() || run_parents.iter().zip(parents).any(|(&a, &b)| a != b as f64) {
        return Err(format!("The tree of {} is not the tree of this run", path.display()).into());
    }
    let pi = npz.get("pi")?.rows::<20>()?;
    if pi.len() != num_sites {
        return Err(format!("{} has {} sites, this alignment {}", path.display(), pi.len(), num_sites).into());
    }
    let coordinates = first_site
        .iter()
        .map(|&site| helmert::log_freq_to_coordinates(&pi[site].map(|p| p.max(1e-300).ln())))
        .collect();
    Ok(MapEstimate {
        log_S: npz.get("log_exchangeabilities")?.data.clone(),
        branch_lengths: npz.get("branch_lengths")?.data.clone(),
        coordinates,
    })
}

/// The generalized-normal MAP estimate (gen_normal.rs) as the start of SAEM: no site rates, the site-frequency prior
/// with strength pi_reg (MUTSEL_INIT_PI_REG, default 1) and the exchangeability prior of the prior file (its
/// exchangeabilities and strength). Its site frequencies become Helmert coordinates; both models normalize the rate
/// matrices to a mean substitution rate of 1, so the branch lengths carry over. alignment: the patterns, counts their
/// numbers of columns
fn gen_normal_init(
    parents: &[i32],
    branch_lengths: &[f64],
    alignment: &[u8],
    num_leaves: usize,
    prior: &Prior,
    counts: &[f64],
    verbosity: Verbosity,
) -> MapEstimate {
    let parameters = crate::gen_normal::Parameters {
        pi_reg: env_or("MUTSEL_INIT_PI_REG", 1.0),
        mu_reg: prior.exchangeability_reg,
        rate_reg: f64::INFINITY,
        bl_reg: 0.0,
    };
    assert!(parameters.pi_reg > 0.0 && parameters.pi_reg.is_finite(), "MUTSEL_INIT_PI_REG must be positive");
    let start = std::time::Instant::now();
    println!(
        "MUTSEL HMC SAEM: start from the generalized-normal MAP estimate (pi_reg {}, mu_reg {} around the exchangeabilities of the prior, no site rates)",
        parameters.pi_reg, parameters.mu_reg
    );
    let columns = alignment_columns(alignment, num_leaves);
    let estimate = crate::gen_normal::estimate(
        parents,
        &columns,
        branch_lengths,
        &crate::prior::ExchangeabilityPrior::from_prior(prior),
        parameters,
        Convergence::MAP,
        verbosity,
        counts,
    );
    if verbosity.should_print(Verbosity::Min) {
        println!(
            "MUTSEL HMC SAEM: generalized-normal MAP estimate done in {:.1}s, tree length {:.4}",
            start.elapsed().as_secs_f64(),
            estimate.branch_lengths.iter().sum::<f64>()
        );
    }
    MapEstimate {
        coordinates: estimate
            .coordinates
            .iter()
            .map(|c| helmert::log_freq_to_coordinates(&crate::pca::coordinates_to_log_freq(c)))
            .collect(),
        log_S: estimate.log_S,
        branch_lengths: estimate.branch_lengths,
    }
}

/// MUTSEL_EVAL_DRAWS (clade cross-validation): the log likelihood of every column of this alignment under every stored
/// posterior draw of an earlier run (pi_samples, log_site_rates of its hmc.npz, same columns) with that run's Mu and
/// rate normalization and the branch lengths of the input tree, written to <out_prefix>.draw_ll.npz as
/// draw_log_likelihood [sites, draws]
fn eval_draws(
    path: &Path,
    parents: &[i32],
    branch_lengths: &[f64],
    alignment: &[u8],
    num_sites: usize,
    num_leaves: usize,
    out_prefix: &str,
) -> Result<()> {
    let npz = Npz::read(path)?;
    let Mu = Mu(&npz.get("log_exchangeabilities")?.data);
    let rate_scaling = npz.get("rate_scaling")?.to_scalar()?;
    let pi = npz.get("pi_samples")?;
    let [sites, draws, 20] = pi.shape[..] else {
        return Err(format!("pi_samples of {} has shape {:?}", path.display(), pi.shape).into());
    };
    if sites != num_sites {
        return Err(format!("{} has {} sites, this alignment {}", path.display(), sites, num_sites).into());
    }
    let log_rates = npz.get_opt("log_site_rates").map(|a| a.data.clone());
    let columns = alignment_columns(alignment, num_leaves);
    println!(
        "MUTSEL HMC: evaluating the {} draws per site of {} ({}) on the input tree (tree length {:.4})",
        draws,
        path.display(),
        if log_rates.is_some() { "with site rates" } else { "without site rates" },
        branch_lengths.iter().sum::<f64>()
    );
    let mut out = vec![0.0; num_sites * draws];
    for k in 0..draws {
        let log_pi: Vec<SVector<f64, 20>> = (0..num_sites)
            .map(|s| SVector::<f64, 20>::from_fn(|a, _| pi.data[(s * draws + k) * 20 + a].max(1e-300).ln()))
            .collect();
        let rates: Option<Vec<f64>> = log_rates.as_ref().map(|l| (0..num_sites).map(|s| l[s * draws + k].exp()).collect());
        let ll = batch::site_log_likelihoods(parents, &columns, &Mu, &log_pi, branch_lengths, rate_scaling, rates.as_deref());
        for s in 0..num_sites {
            out[s * draws + k] = ll[s];
        }
    }
    let out_path = format!("{}.draw_ll.npz", out_prefix);
    write_npz(Path::new(&out_path), &[("draw_log_likelihood", &Array::new(&[num_sites, draws], out))])?;
    println!("MUTSEL HMC: draw log likelihoods written to {}", out_path);
    Ok(())
}

/// Samples the Helmert coordinates of every site from its posterior and returns (S, sqrt_pi) of every site, S with
/// its upper triangle set, evaluated at the posterior mean of the site frequencies.
///
/// Mu and the branch lengths start at the joint MAP estimate (optimization::map_estimate, which also
/// gives the initial site positions) and are then refined with Monte Carlo EM: the E-step samples the sites
/// given Mu and the branch lengths, the M-step maximizes the log likelihood averaged over these
/// samples plus the log prior of the exchangeabilities. This converges to their MAP estimate with
/// the site frequencies integrated out. The rate normalization is kept fixed within each iteration and
/// afterwards reset to an average substitution rate of 1 over the posterior samples, rescaling the
/// branch lengths so that the likelihood stays the same.
///
/// The prior is hierarchical (see hyperprior.rs, unless tau is inf): every M-step also fits the prior of
/// samples, regularized by the prior file as hyperprior of strength model.prior_strength (tau, in pseudo-sites), and the
/// next E-step and the final sampling use the fitted prior, which is written to <out_prefix>.prior.npz. The
/// posterior of every site uses the site-frequency prior to the power model.site_frequency_weight (lambda).
pub fn sample_internal(
    parents: &[i32],
    branch_lengths: &[f64],
    alignment: &[u8],
    num_sites: usize,
    num_leaves: usize,
    verbosity: Verbosity,
    out_prefix: &str,
    model: crate::ModelParameters,
    num_tree_draws: usize,
    seed: u64,
) -> Result<(Vec<SMatrix<f64, 20, 20>>, Vec<SVector<f64, 20>>, Vec<f64>)> {
    // The seed of IQ-TREE (-seed), unless MUTSEL_HMC_SEED is set. All random numbers derive from it per site and
    // EM iteration and all sums over the sites are in a fixed order, so the results only depend on the seed (not on
    // the number of threads).
    let settings = HmcSettings { seed: env_or("MUTSEL_HMC_SEED", seed), ..HmcSettings::from_env() };
    let em = EmSettings::from_env();
    let mut prior = Prior { site_frequency_weight: model.site_frequency_weight, ..Prior::from_env() };
    if let Some(sd) = fixed_site_rate_sd() {
        prior.site_rate = Some(SiteRatePrior { sd });
        println!("MUTSEL HMC: sd of the log site rates fixed at {} (MUTSEL_SITE_RATE_SD_FIXED), not fitted", sd);
    }
    let prior = Arc::new(prior);
    let fit_site_rate_sd = env_or("MUTSEL_SITE_RATE_FIT", 0u8) != 0;
    let learn = LearnSettings::new(model.prior_strength, model.prior_rank);
    assert!(
        !fit_site_rate_sd || prior.site_rate.is_some(),
        "MUTSEL_SITE_RATE_FIT needs a starting site_rate_sd > 0 in the prior"
    );
    println!(
        "MUTSEL HMC: sampling Helmert coordinates per site with NUTS ({} tuning, at least {} draws, until ESS >= {} or {} draws, {} thinned samples per site, seed {}), {}",
        settings.num_tune,
        settings.num_draws,
        settings.target_ess,
        settings.max_draws,
        settings.num_output_samples,
        settings.seed,
        match prior.site_rate {
            Some(prior) => format!(
                "with a log-normal site rate multiplying the MutSel rate (log rate ~ N(-sd^2/2, sd^2), mean rate 1, sd {}{})",
                prior.sd,
                if fit_site_rate_sd { " at the start, fitted in every M-step" } else { "" }
            ),
            None => "site rates 1".to_string(),
        }
    );
    println!(
        "MUTSEL HMC: Mu and branch lengths from the MAP estimate (L-BFGS, at most {} iterations, relative improvement {:.0e}) refined by Monte Carlo EM until the tree length changes by less than {:.1}% over {} iterations, at most {} iterations ({} samples per site, {} tuning draws in the first iteration, then the chains continue with {} burn-in draws, at most {} M-step iterations, fewer samples and M-step iterations in the first {})",
        em.map_convergence.max_iterations,
        em.map_convergence.min_rel_improvement,
        100.0 * em.tree_length_tolerance,
        em.window,
        em.iterations,
        em.num_samples,
        em.num_tune,
        em.num_burn_in,
        em.max_mstep_iterations,
        em.mstep_ramp
    );
    if let Some(learn) = learn {
        println!(
            "MUTSEL HMC: hierarchical prior: the Gaussian mixture (low-rank plus diagonal covariances of rank {}){} fitted per alignment in every M-step (at most {} L-BFGS iterations), with the prior file as hyperprior of strength {} pseudo-sites",
            learn.rank,
            if prior.site_rate.is_some() { " and the sd of the site rates" } else { "" },
            learn.max_iterations,
            learn.strength
        );
        if fit_site_rate_sd {
            println!("MUTSEL HMC: MUTSEL_SITE_RATE_FIT is replaced by the regularized fit of the hierarchical prior");
        }
    } else {
        println!("MUTSEL HMC: the prior is fixed (tau = inf)");
    }
    if settings.map_metric {
        println!("MUTSEL HMC: every site sampled in the coordinates of the Laplace approximation at its mode (MUTSEL_HMC_METRIC=map, diag to turn off)");
    }
    if prior.site_frequency_weight != 1.0 {
        println!(
            "MUTSEL HMC: the site-frequency prior enters the posterior of every site to the power lambda = {}",
            prior.site_frequency_weight
        );
    }
    assert!(settings.num_output_samples >= 1 && (em.iterations == 0 || em.num_samples >= 1));

    if let Ok(path) = std::env::var("MUTSEL_EVAL_DRAWS") {
        eval_draws(Path::new(path.trim()), parents, branch_lengths, alignment, num_sites, num_leaves, out_prefix)?;
        println!("MUTSEL HMC: MUTSEL_EVAL_DRAWS done, exiting");
        std::io::Write::flush(&mut std::io::stdout()).ok();
        std::process::exit(0);
    }

    // Identical columns have the same posterior: every distinct pattern is sampled once (one chain) and counts
    // as often as it occurs in the EM and the prior fit; the outputs are per column again
    assert_eq!(alignment.len(), num_sites * num_leaves);
    let patterns = Patterns::new(alignment, num_leaves);
    let num_patterns = patterns.num_patterns();
    println!(
        "MUTSEL HMC: {} sites, {} distinct patterns: one chain per pattern, counted as often as it occurs",
        num_sites, num_patterns
    );
    let alignment = &patterns.alignment[..];
    let counts = &patterns.counts[..];

    let fitted = match std::env::var("MUTSEL_FIXED_SHARED") {
        Ok(path) => fixed_shared(Path::new(path.trim()), parents, num_sites, &patterns.first_site, &prior, None)?,
        Err(_) if std::env::var("MUTSEL_FIXED_SHARED_TREE").is_ok() => {
            let path = std::env::var("MUTSEL_FIXED_SHARED_TREE").unwrap();
            println!(
                "MUTSEL HMC: Mu and rate normalization from {} with the branch lengths of the input tree (tree length {:.4}), no EM",
                path.trim(),
                branch_lengths.iter().sum::<f64>()
            );
            fixed_shared(Path::new(path.trim()), parents, num_sites, &patterns.first_site, &prior, Some(branch_lengths))?
        }
        Err(_) => match SaemSettings::from_env() {
            Some(saem) => {
                println!(
                    "MUTSEL HMC: stochastic approximation EM (MUTSEL_SAEM=0 for Monte Carlo EM): at most {} iterations of {} NUTS draws per site (the last {} are the states), M-step over the states of the last {} iterations during the warm-up ({} to {} iterations, until the trend of the last {} tree lengths projects a change below the tolerance), then of the last {} iterations, at most {} L-BFGS iterations per M-step and {} per prior M-step, until the tree length changes by less than {:.1}% over {} iterations",
                    saem.iterations, saem.draws, saem.samples, saem.warmup_window, saem.warmup, saem.max_warmup, saem.trend_window, saem.max_window, saem.mstep_iterations, saem.prior_iterations,
                    100.0 * saem.tree_length_tolerance, saem.tol_window
                );
                {
                    // The start: by default the generalized-normal MAP estimate (MUTSEL{1/mu_reg/inf}), MUTSEL_INIT_MAP an
                    // earlier map.npz, MUTSEL_SAEM_INIT=map the joint MAP estimate of this model (map_estimate)
                    let init_map = match std::env::var("MUTSEL_INIT_MAP") {
                        Ok(path) => Some(read_init_map(Path::new(path.trim()), parents, num_sites, &patterns.first_site)?),
                        Err(_) if std::env::var("MUTSEL_SAEM_INIT").is_ok_and(|v| v.trim() == "map") => None,
                        Err(_) => Some(gen_normal_init(parents, branch_lengths, alignment, num_leaves, &prior, counts, verbosity)),
                    };
                    fit_with_saem(parents, branch_lengths, alignment, num_leaves, verbosity, &settings, &em, &saem, &prior, fit_site_rate_sd, learn, counts, init_map)
                }
            }
            None => fit_with_em(parents, branch_lengths, alignment, num_leaves, verbosity, &settings, &em, &prior, fit_site_rate_sd, learn, counts),
        },
    };
    let FittedModel {
        log_S,
        rate_scaling,
        branch_lengths,
        positions,
        mut chains,
        init_coordinates,
        em_log_likelihood,
        em_tree_length,
        site_rate_prior,
        prior: fitted_prior,
        learned_gmm,
    } = fitted;
    if let Some(gmm) = &learned_gmm {
        let prior_path = format!("{}.prior.npz", out_prefix);
        let (factors, psi) = gmm.factor_data();
        let num_components = gmm.weights().len();
        fitted_prior.write(
            Path::new(&prior_path),
            &[
                ("factors", &Array::new(&[num_components, NUM_COORDINATES, gmm.rank()], factors)),
                ("psi", &Array::new(&[num_components, NUM_COORDINATES], psi)),
                ("strength", &Array::scalar(learn.map_or(0.0, |l| l.strength))),
            ],
        )?;
        println!("MUTSEL HMC: learned prior written to {} (usable as MUTSEL_PRIOR)", prior_path);
    }
    drop(prior);
    let shared = Arc::new(
        SharedModel::new(&Mu(&log_S), rate_scaling, fitted_prior).with_site_rate_prior(site_rate_prior),
    );
    let tree = Arc::new(Tree::new(parents, &branch_lengths));
    let site_samples = if settings.continue_chains && !chains.is_empty() {
        if verbosity.should_print(Verbosity::Min) {
            println!(
                "MUTSEL HMC: the final sampling continues the chains of the last E-step after {} burn-in draws (MUTSEL_HMC_CONTINUE=0 for tuned new chains)",
                em.num_burn_in
            );
        }
        sample_sites_persistent(&mut chains, &shared, &tree, alignment, num_leaves, &positions, &settings, em.num_burn_in, verbosity, "final")
    } else {
        sample_sites(&shared, &tree, alignment, num_leaves, &positions, &settings, verbosity, "final")
    };
    drop(chains);
    if settings.ess_on_flux && verbosity.should_print(Verbosity::Min) {
        println!(
            "MUTSEL HMC final: ESS of the equilibrium flux (total and the pairs with at least {}% of it, MUTSEL_HMC_ESS_ON=coordinates for the Helmert coordinates)",
            100.0 * MIN_FLUX_SHARE
        );
    }
    let dim = shared.dim();
    if site_rate_prior.is_some() && verbosity.should_print(Verbosity::Min) {
        print_site_rate_summary(
            "final",
            patterns.site_to_pattern.iter().flat_map(|&p| site_samples[p].thinned_draws.chunks_exact(dim).map(|draw| draw[NUM_COORDINATES].exp())),
        );
    }

    let num_output_samples = settings.num_output_samples;
    // The samples of every column (site), from its pattern
    let column_samples = || patterns.site_to_pattern.iter().map(|&p| &site_samples[p]);
    // coordinate_samples [num_sites, num_output_samples, 19]
    let coordinate_samples: Vec<f64> = column_samples()
        .flat_map(|s| s.thinned_draws.chunks_exact(dim).flat_map(|draw| draw[..NUM_COORDINATES].iter().copied()))
        .collect();
    let pi_samples: Vec<f64> = coordinate_samples
        .par_chunks_exact(NUM_COORDINATES)
        .flat_map_iter(|x| shared.pi(&SVector::from_column_slice(x)).1.iter().copied().collect::<Vec<_>>())
        .collect();
    let coordinate_samples = Array::new(&[num_sites, num_output_samples, NUM_COORDINATES], coordinate_samples);

    // log_site_rates [num_sites, num_output_samples], if site rates are sampled
    let log_site_rates = site_rate_prior.map(|_| {
        Array::new(
            &[num_sites, num_output_samples],
            column_samples().flat_map(|s| s.thinned_draws.chunks_exact(dim).map(|draw| draw[NUM_COORDINATES])).collect(),
        )
    });

    // Posterior mean of the site frequencies and the site rates over all draws (per pattern)
    let mean_pi: Vec<SVector<f64, 20>> = site_samples.iter().map(|s| s.mean_pi).collect();
    let mean_site_rate: Vec<f64> = site_samples.iter().map(|s| s.mean_site_rate).collect();

    let (S, sqrt_pi) = if flux_matched_mean() {
        flux_matched_rate_matrices(&site_samples)
    } else {
        rate_matrices(&shared, &mean_pi, &mean_site_rate)
    };
    let site_model_rate: Vec<f64> = S.iter().zip(&sqrt_pi).map(|(S, sqrt_pi)| model::substitution_rate(S, sqrt_pi)).collect();
    let average_rate_mean_pi = site_model_rate.iter().zip(counts).map(|(r, c)| r * c).sum::<f64>() / num_sites as f64;
    if verbosity.should_print(Verbosity::Min) {
        println!(
            "MUTSEL HMC: average substitution rate of the posterior mean site models ({}) {:.4}",
            if flux_matched_mean() { "flux-matched: E[pi] and the posterior mean flux r pi_i Q_ij" } else { "E[pi] and E[r]" },
            average_rate_mean_pi
        );
    }

    // With MUTSEL_TREE_DRAWS > 1 the tree search uses that many posterior draws per site as a weighted mixture
    // instead of the posterior mean site model
    let tree_draws = (num_tree_draws > 1).then(|| {
        let marginal = tree_draws_marginal();
        let result = tree_draw_models(&shared, &tree, alignment, num_leaves, &site_samples, num_tree_draws, marginal);
        if verbosity.should_print(Verbosity::Min) {
            let (_, _, weights, _, log_liks) = &result;
            if marginal {
                // log sum_j w_j L_j(b0) per site, the log likelihood IQ-TREE reports at the tree of the final sampling
                let log_lik: f64 = weights
                    .chunks_exact(num_tree_draws)
                    .zip(log_liks.chunks_exact(num_tree_draws))
                    .zip(counts)
                    .map(|((w, l), c)| c * log_sum_exp(w.iter().zip(l).map(|(w, l)| w.ln() + l)))
                    .sum();
                let ess: Vec<f64> = weights
                    .chunks_exact(num_tree_draws)
                    .map(|w| 1.0 / w.iter().map(|w| w * w).sum::<f64>() / num_tree_draws as f64)
                    .collect();
                let mut ess: Vec<f64> = repeat_by_counts(&ess, counts).collect();
                ess.sort_by(|a, b| a.total_cmp(b));
                println!(
                    "MUTSEL HMC: tree search with {} posterior draws per site (the median draw of {} strata of the {}), importance weights P_j / L_j(b0) at the tree of the final sampling (MUTSEL_TREE_DRAWS_MODE=marginal): log likelihood there {:.4}, ESS of the weights / draws median {:.3}, 5% quantile {:.3}",
                    num_tree_draws,
                    num_tree_draws,
                    if shared.site_rate_prior.is_some() { "site rates" } else { "substitution rates" },
                    log_lik,
                    ess[ess.len() / 2],
                    ess[ess.len() / 20]
                );
            } else {
                println!(
                    "MUTSEL HMC: tree search with {} evenly spaced posterior draws per site, equally weighted (MUTSEL_TREE_DRAWS_MODE=equal)",
                    num_tree_draws
                );
            }
        }
        result
    });

    let npz_path = format!("{}.hmc.npz", out_prefix);
    let per_site = |f: &dyn Fn(&SiteSamples) -> f64| Array::vector(column_samples().map(f).collect());
    let mut arrays: Vec<(&str, Array)> = vec![
        ("coordinate_samples", coordinate_samples),
        ("pi_samples", Array::new(&[num_sites, num_output_samples, 20], pi_samples)),
        ("init_coordinates", Array::from_rows(&patterns.expand(&init_coordinates))),
        ("mean_pi", Array::from_rows(&patterns.expand(&mean_pi))),
        // substitution rate of the posterior mean site model of every site (the one IQ-TREE uses)
        ("site_model_rate", Array::vector(patterns.expand(&site_model_rate))),
        ("Mu", Array::from_matrix(&Mu(&log_S))),
        ("log_exchangeabilities", Array::vector(log_S.clone())),
        ("rate_scaling", Array::scalar(rate_scaling)),
        ("branch_lengths", Array::vector(branch_lengths.clone())),
        ("em_log_likelihood", Array::vector(em_log_likelihood)),
        ("em_tree_length", Array::vector(em_tree_length)),
        ("ess", per_site(&|s| s.ess)),
        ("num_draws", per_site(&|s| s.num_draws as f64)),
        ("num_divergences", per_site(&|s| s.num_divergences as f64)),
        ("step_size", per_site(&|s| s.step_size)),
        ("mean_num_steps", per_site(&|s| s.mean_num_steps)),
        ("log_marginal", per_site(&|s| s.log_marginal)),
        ("parents", Array::vector(parents.iter().map(|&p| p as f64).collect())),
    ];
    if let Some(log_site_rates) = log_site_rates {
        arrays.push(("log_site_rates", log_site_rates));
        arrays.push(("mean_site_rate", Array::vector(patterns.expand(&mean_site_rate))));
        arrays.push(("site_rate_sd", Array::scalar(site_rate_prior.map_or(0.0, |p| p.sd))));
    }
    if let Some((_, _, weights, indices, log_liks)) = &tree_draws {
        // the draws of the tree search: indices into the thinned draws, weights, log likelihoods at the final tree
        let indices: Vec<f64> = indices.iter().map(|&i| i as f64).collect();
        arrays.push(("tree_draw_index", Array::new(&[num_sites, num_tree_draws], patterns.expand_rows(&indices, num_tree_draws))));
        arrays.push(("tree_draw_weight", Array::new(&[num_sites, num_tree_draws], patterns.expand_rows(weights, num_tree_draws))));
        arrays.push(("tree_draw_log_lik", Array::new(&[num_sites, num_tree_draws], patterns.expand_rows(log_liks, num_tree_draws))));
    }
    write_npz(Path::new(&npz_path), &arrays.iter().map(|(name, array)| (*name, array)).collect::<Vec<_>>())?;
    println!("MUTSEL HMC: samples written to {}", npz_path);

    // Identical columns get identical models, so IQ-TREE keeps them as one pattern
    Ok(match tree_draws {
        Some((S, sqrt_pi, weights, _, _)) => (
            patterns.expand_rows(&S, num_tree_draws),
            patterns.expand_rows(&sqrt_pi, num_tree_draws),
            patterns.expand_rows(&weights, num_tree_draws),
        ),
        None => (patterns.expand(&S), patterns.expand(&sqrt_pi), vec![1.0; num_sites]),
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn patterns_are_the_distinct_columns() {
        // 4 leaves, columns 0 and 2 and 3 identical
        let alignment: Vec<u8> = [[1u8, 2, 3, 20], [4, 4, 4, 4], [1, 2, 3, 20], [1, 2, 3, 20], [0, 0, 0, 1]].concat();
        let patterns = Patterns::new(&alignment, 4);
        assert_eq!(patterns.num_patterns(), 3);
        assert_eq!(patterns.counts, vec![3.0, 1.0, 1.0]);
        assert_eq!(patterns.site_to_pattern, vec![0, 1, 0, 0, 2]);
        assert_eq!(patterns.first_site, vec![0, 1, 4]);
        assert_eq!(patterns.expand_rows(&patterns.alignment, 4), alignment);
        assert_eq!(repeat_by_counts(&[0.5, 2.0, 3.0], &patterns.counts).collect::<Vec<_>>(), vec![0.5, 0.5, 0.5, 2.0, 3.0]);
    }

    use super::*;
    use crate::{
        data::LOG_M_EQUI,
        prior::tests::{isotropic_gmm, test_prior},
    };

    const RATE_SCALING: f64 = 1.3;

    fn test_tree() -> Tree {
        // ((0,1),(2,3)) plus a fifth leaf at the root
        let parents = [5, 5, 6, 6, 7, 7, 7, -1];
        let branch_lengths = [0.1, 0.3, 0.2, 0.05, 0.4, 0.15, 0.25, 0.0];
        Tree::new(&parents, &branch_lengths)
    }

    fn test_Mu() -> SMatrix<f64, 20, 20> {
        Mu(&test_prior().log_exchangeabilities)
    }

    fn test_shared(rate_scaling: f64) -> SharedModel {
        SharedModel::new(&test_Mu(), rate_scaling, Arc::new(test_prior()))
    }

    /// Shared model whose prior on the site frequencies is a single isotropic Gaussian
    fn gaussian_shared(mean: SVector<f64, NUM_COORDINATES>, std: f64) -> SharedModel {
        let prior = Prior { site_frequencies: isotropic_gmm(&[1.0], &[mean], &[std]), ..test_prior() };
        SharedModel::new(&test_Mu(), RATE_SCALING, Arc::new(prior))
    }

    const ALIGNMENT: [u8; 5] = [0u8, 0, 3, 20, 7];

    fn test_logp() -> SiteLogp {
        let shared = Arc::new(test_shared(RATE_SCALING));
        new_site_logp(&shared, &Arc::new(test_tree()), &ALIGNMENT, 5, 0)
    }

    fn test_point() -> Vec<f64> {
        (0..NUM_COORDINATES).map(|i| 0.3 * ((i as f64) * 1.7).sin()).collect()
    }

    /// The draws of every site only depend on the seed and the site (each chain has its own RNG seeded from
    /// both), not on the number of threads or the scheduling, also when the chains continue in a second E-step
    #[test]
    fn draws_do_not_depend_on_the_threads() {
        let num_sites = 16;
        let alignment: Vec<u8> = (0..num_sites * 5).map(|i| ((i * 7 + i / 5) % 21) as u8).collect();
        let shared = Arc::new(test_shared(RATE_SCALING));
        let tree = Arc::new(test_tree());
        let init = vec![test_point(); num_sites];
        let settings = HmcSettings {
            num_tune: 50,
            num_draws: 30,
            target_ess: 10,
            max_draws: 200,
            num_output_samples: 5,
            seed: 7,
            marginal: true,
            map_metric: false,
            ess_on_flux: false,
            continue_chains: false,
        };
        let run = |num_threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(num_threads).build().unwrap();
            pool.install(|| {
                let fresh = sample_sites(&shared, &tree, &alignment, 5, &init, &settings, Verbosity::Quiet, "test");
                let mut chains = Vec::new();
                let first = sample_sites_persistent(&mut chains, &shared, &tree, &alignment, 5, &init, &settings, 0, Verbosity::Quiet, "test");
                let second = sample_sites_persistent(&mut chains, &shared, &tree, &alignment, 5, &init, &settings, 10, Verbosity::Quiet, "test");
                [fresh, first, second]
                    .iter()
                    .flatten()
                    .map(|s| (s.thinned_draws.clone(), s.num_draws, s.log_marginal.to_bits()))
                    .collect::<Vec<_>>()
            })
        };
        let single = run(1);
        for num_threads in [2, 8] {
            for _ in 0..3 {
                assert!(run(num_threads) == single, "draws differ with {} threads", num_threads);
            }
        }
    }

    #[test]
    fn rate_matrix_is_invariant_to_a_constant_in_log_pi() {
        let logp = test_logp();
        let x = SVector::<f64, NUM_COORDINATES>::from_column_slice(&test_point());
        let eval = logp.shared.evaluate(&x);
        // log_pi up to a constant
        let (S, sqrt_pi) = logp.shared.rate_matrix(&(logp.shared.basis.transpose() * x).add_scalar(0.7));
        assert!((S - eval.S).abs().max() < 1e-13 * eval.S.abs().max());
        assert!((sqrt_pi - eval.sqrt_pi).abs().max() < 1e-14);
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let mut logp = test_logp();
        let x = test_point();
        let mut grad = vec![0.0; NUM_COORDINATES];
        let value = logp.logp(&x, &mut grad).unwrap();
        assert!(value.is_finite());

        let eps = 1e-6;
        let mut dummy = vec![0.0; NUM_COORDINATES];
        for i in 0..NUM_COORDINATES {
            let mut xp = x.clone();
            xp[i] += eps;
            let mut xm = x.clone();
            xm[i] -= eps;
            let fd = (logp.logp(&xp, &mut dummy).unwrap() - logp.logp(&xm, &mut dummy).unwrap()) / (2.0 * eps);
            assert!(
                (fd - grad[i]).abs() < 1e-5 * (1.0 + fd.abs()),
                "component {}: finite difference {} vs gradient {}",
                i,
                fd,
                grad[i]
            );
        }
    }

    fn test_logp_with_site_rates(rate_scaling: f64, sd: f64) -> SiteLogp {
        let mut logp = test_logp();
        logp.shared = Arc::new(
            test_shared(rate_scaling)
                .with_site_rate_prior(Some(SiteRatePrior { sd })),
        );
        logp
    }

    #[test]
    fn site_rate_gradient_matches_finite_differences() {
        let mut logp = test_logp_with_site_rates(RATE_SCALING, 0.5);
        let mut x = test_point();
        x.push(0.3);
        let mut grad = vec![0.0; NUM_COORDINATES + 1];
        logp.logp(&x, &mut grad).unwrap();
        let eps = 1e-6;
        let mut dummy = vec![0.0; NUM_COORDINATES + 1];
        for i in 0..=NUM_COORDINATES {
            let mut xp = x.clone();
            xp[i] += eps;
            let mut xm = x.clone();
            xm[i] -= eps;
            let fd = (logp.logp(&xp, &mut dummy).unwrap() - logp.logp(&xm, &mut dummy).unwrap()) / (2.0 * eps);
            assert!((fd - grad[i]).abs() < 1e-5 * (1.0 + fd.abs()), "component {}: finite difference {} vs gradient {}", i, fd, grad[i]);
        }
    }

    /// The flux ESS is the minimum over the total flux and the pairs with at least MIN_FLUX_SHARE of it: a slowly
    /// mixing pair only counts if it carries enough of the flux
    #[test]
    fn flux_effective_sample_size_ignores_small_pairs() {
        let n = 4000;
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut normal = || {
            let u = |r: &mut ChaCha8Rng| ((nuts_rs::rand::Rng::next_u64(r) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let (a, b) = (u(&mut rng), u(&mut rng));
            (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
        };
        let draws = |slow_mean: f64, normal: &mut dyn FnMut() -> f64| {
            let mut slow = 0.0;
            let mut out = Vec::with_capacity(n * FLUX_DIM);
            for _ in 0..n {
                slow = 0.99 * slow + 0.14 * normal();
                let mut draw = vec![0.0; FLUX_DIM];
                draw[1] = 5.0 + normal();
                draw[2] = slow_mean * (1.0 + 0.1 * slow);
                draw[0] = draw[1] + draw[2];
                out.extend_from_slice(&draw);
            }
            out
        };
        let fast = flux_effective_sample_size(&draws(0.01, &mut normal));
        assert!(fast > 0.5 * n as f64, "{fast}");
        let slow = flux_effective_sample_size(&draws(2.0, &mut normal));
        assert!(slow < 0.1 * n as f64, "{slow}");
    }

    #[test]
    fn flux_matched_mean_site_model() {
        let shared = test_shared(RATE_SCALING).with_site_rate_prior(Some(SiteRatePrior { sd: 0.5 }));
        let a: Vec<f64> = test_point().into_iter().chain([0.3]).collect();
        let b: Vec<f64> = (0..NUM_COORDINATES).map(|i| -0.8 * ((i as f64) * 0.9).cos()).chain([-0.6]).collect();
        let dim = NUM_COORDINATES + 1;
        let model_rate = |draw: &[f64]| {
            let (S, sqrt_pi) = shared.rate_matrix(&shared.pi(&SVector::from_column_slice(&draw[..NUM_COORDINATES])).0);
            (S * shared.site_rate(draw), sqrt_pi)
        };
        // a posterior concentrated on one point gives that point's model
        let (pi, _, flux) = posterior_means(&shared, &[a.clone(), a.clone()].concat(), dim);
        let (S, sqrt_pi) = flux_matched_rate_matrix(&pi, &flux);
        let (S_a, sqrt_pi_a) = model_rate(&a);
        assert!((S - S_a).abs().max() < 1e-12 * S_a.abs().max());
        assert!((sqrt_pi - sqrt_pi_a).abs().max() < 1e-12);
        // two points: the stationary frequencies are the mean, the total rate the mean of r times the rate
        let (pi, _, flux) = posterior_means(&shared, &[a.clone(), b.clone()].concat(), dim);
        let (S, sqrt_pi) = flux_matched_rate_matrix(&pi, &flux);
        assert!((sqrt_pi.map(|x| x * x) - pi).abs().max() < 1e-14);
        assert!((S - S.transpose()).abs().max() == 0.0);
        let expected = 0.5 * [&a, &b].iter().map(|d| { let (S, p) = model_rate(d); model::substitution_rate(&S, &p) }).sum::<f64>();
        let rate = model::substitution_rate(&S, &sqrt_pi);
        assert!((rate - expected).abs() < 1e-12 * expected, "{rate} vs {expected}");
    }

    #[test]
    fn site_rate_multiplies_the_rate_scaling() {
        // Without the prior of the log rate, a site rate r is the rate scaling times r
        let log_rate = -0.4;
        let prior = SiteRatePrior { sd: 0.7 };
        let mut with_rate = test_logp_with_site_rates(RATE_SCALING, prior.sd);
        let mut position = test_point();
        position.push(log_rate);
        let mut grad = vec![0.0; NUM_COORDINATES + 1];
        let value = with_rate.logp(&position, &mut grad).unwrap() - prior.evaluate(log_rate).0;

        let mut scaled = test_logp();
        scaled.shared = Arc::new(test_shared(RATE_SCALING * f64::exp(log_rate)));
        let mut scaled_grad = vec![0.0; NUM_COORDINATES];
        let reference = scaled.logp(&test_point(), &mut scaled_grad).unwrap();
        assert!((value - reference).abs() < 1e-12 * reference.abs(), "{} vs {}", value, reference);
        for i in 0..NUM_COORDINATES {
            assert!((grad[i] - scaled_grad[i]).abs() < 1e-10 * (1.0 + scaled_grad[i].abs()), "component {}", i);
        }
    }

    #[test]
    fn site_rate_sd_fit_recovers_the_prior() {
        // The mean square of log rates from N(-sd^2/2, sd^2) is sd^2 + sd^4/4, which the fit maps back to sd
        for sd in [0.1, 0.5, 1.0, 2.0] {
            let mean = -0.5 * sd * sd;
            let fitted = SiteRatePrior::fit([mean - sd, mean + sd].into_iter());
            assert!((fitted.sd - sd).abs() < 1e-12, "{} vs {}", fitted.sd, sd);
            // and it maximizes the mean log density of the draws
            let objective = |s: f64| [mean - sd, mean + sd].iter().map(|&l| SiteRatePrior { sd: s }.evaluate(l).0).sum::<f64>();
            assert!(objective(sd) > objective(sd * 1.01) && objective(sd) > objective(sd * 0.99));
        }
    }

    #[test]
    fn site_rates_of_an_uninformative_column_follow_the_prior() {
        // An all-gap column has likelihood 1, so the sampled log rates are draws from the prior
        let sd = 0.6;
        let shared = Arc::new(
            test_shared(RATE_SCALING)
                .with_site_rate_prior(Some(SiteRatePrior { sd })),
        );
        let tree = Arc::new(test_tree());
        let alignment = [20u8; 5];
        let settings = HmcSettings {
            num_tune: 400,
            num_draws: 2000,
            target_ess: 1000,
            max_draws: 50000,
            num_output_samples: 1000,
            seed: 3,
            marginal: false,
            map_metric: false,
            ess_on_flux: false,
            continue_chains: false,
        };
        let init = vec![with_initial_log_rate(test_point(), Some(SiteRatePrior { sd }))];
        let samples = sample_sites(&shared, &tree, &alignment, 5, &init, &settings, Verbosity::Quiet, "prior");
        let log_rates: Vec<f64> = samples[0].thinned_draws.chunks_exact(NUM_COORDINATES + 1).map(|d| d[NUM_COORDINATES]).collect();
        let n = log_rates.len() as f64;
        let mean = log_rates.iter().sum::<f64>() / n;
        let std = (log_rates.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / n).sqrt();
        // About 1000 effective samples: standard errors 0.019 of the mean and 0.013 of the standard deviation
        assert!((mean + 0.5 * sd * sd).abs() < 0.08, "mean log rate {} instead of {}", mean, -0.5 * sd * sd);
        assert!((std - sd).abs() < 0.06, "sd of the log rates {} instead of {}", std, sd);
        assert!((samples[0].mean_site_rate - 1.0).abs() < 0.1, "mean rate {}", samples[0].mean_site_rate);
    }

    /// Rate-stratified tree draws: one draw per stratum of increasing site rate, importance weights P_j / L_j(b0)
    /// normalized per site, so that log sum_j w_j L_j(b0) = -log sum_j P_j / L_j(b0); equal weights in the equal mode
    #[test]
    fn tree_draws_are_rate_strata_with_importance_weights() {
        let sd = 0.6;
        let shared = Arc::new(test_shared(RATE_SCALING).with_site_rate_prior(Some(SiteRatePrior { sd })));
        let tree = Arc::new(test_tree());
        // two columns of the five leaves: a variable and a constant one
        let alignment = [0u8, 0, 3, 7, 12, 5, 5, 5, 5, 5];
        let settings = HmcSettings {
            num_tune: 200,
            num_draws: 300,
            target_ess: 50,
            max_draws: 2000,
            num_output_samples: 100,
            seed: 5,
            marginal: false,
            map_metric: false,
            ess_on_flux: false,
            continue_chains: false,
        };
        let init = vec![with_initial_log_rate(test_point(), Some(SiteRatePrior { sd })); 2];
        let samples = sample_sites(&shared, &tree, &alignment, 5, &init, &settings, Verbosity::Quiet, "test");
        let k = 8;
        let (S, sqrt_pi, weights, indices, log_liks) = tree_draw_models(&shared, &tree, &alignment, 5, &samples, k, true);
        assert_eq!((S.len(), sqrt_pi.len(), weights.len(), indices.len(), log_liks.len()), (2 * k, 2 * k, 2 * k, 2 * k, 2 * k));
        let dim = NUM_COORDINATES + 1;
        for site in 0..2 {
            let w = &weights[site * k..(site + 1) * k];
            let l = &log_liks[site * k..(site + 1) * k];
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let log_rates: Vec<f64> =
                indices[site * k..(site + 1) * k].iter().map(|&i| samples[site].thinned_draws[i * dim + NUM_COORDINATES]).collect();
            assert!(log_rates.windows(2).all(|p| p[0] <= p[1]), "strata not ordered by the site rate: {:?}", log_rates);
            // strata of 12 or 13 of the 100 draws
            let log_mix = log_sum_exp(w.iter().zip(l).map(|(w, l)| w.ln() + l));
            let masses: Vec<f64> = (0..k).map(|j| ((j + 1) * 100 / k - j * 100 / k) as f64 / 100.0).collect();
            let harmonic = -log_sum_exp(masses.iter().zip(l).map(|(m, l)| m.ln() - l));
            assert!((log_mix - harmonic).abs() < 1e-9, "{} vs {}", log_mix, harmonic);
            // the log likelihoods are those of the selected draws
            for (j, &i) in indices[site * k..(site + 1) * k].iter().enumerate() {
                let eval = shared.evaluate_position(&samples[site].thinned_draws[i * dim..(i + 1) * dim]);
                assert_eq!(S[site * k + j], eval.S);
                let mut logp = new_site_logp(&shared, &tree, &alignment, 5, site);
                let mut gradient = vec![0.0; dim];
                let log_post = logp.logp_x(&samples[site].thinned_draws[i * dim..(i + 1) * dim], &mut gradient).unwrap();
                assert!((log_post - eval.log_prior - l[j]).abs() < 1e-9);
            }
        }
        let (_, _, weights, indices, _) = tree_draw_models(&shared, &tree, &alignment, 5, &samples, k, false);
        assert!(weights.iter().all(|&w| (w - 1.0 / k as f64).abs() < 1e-15));
        assert_eq!(&indices[..k], &[11, 24, 36, 49, 61, 74, 86, 99]);
    }

    #[test]
    fn effective_sample_size() {
        use nuts_rs::rand::RngExt;
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut normal = || {
            let u1: f64 = rng.random::<f64>().max(1e-300);
            let u2: f64 = rng.random();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };
        let n = 20000;
        // Two dimensions: iid and AR(1) with phi = 0.9, which has ESS = n (1 - phi) / (1 + phi)
        let mut draws = Vec::with_capacity(2 * n);
        let mut ar = 0.0;
        for _ in 0..n {
            ar = 0.9 * ar + normal();
            draws.push(normal());
            draws.push(ar);
        }
        let iid: Vec<f64> = draws.iter().step_by(2).copied().collect();
        let iid_ess = min_effective_sample_size(&iid, 1);
        assert!((iid_ess / n as f64 - 1.0).abs() < 0.1, "iid ESS {}", iid_ess);

        let ar_ess = min_effective_sample_size(&draws, 2);
        let expected = n as f64 * 0.1 / 1.9;
        assert!((ar_ess / expected - 1.0).abs() < 0.2, "AR(1) ESS {} vs {}", ar_ess, expected);
    }

    /// Forward mode dual number for exact directional derivatives
    #[derive(Debug, Clone, Copy)]
    struct Dual {
        v: f64,
        d: f64,
    }

    impl Dual {
        fn constant(v: f64) -> Dual {
            Dual { v, d: 0.0 }
        }
        fn exp(self) -> Dual {
            let e = self.v.exp();
            Dual { v: e, d: e * self.d }
        }
        fn exp_m1(self) -> Dual {
            Dual { v: self.v.exp_m1(), d: self.v.exp() * self.d }
        }
        fn sqrt(self) -> Dual {
            let r = self.v.sqrt();
            Dual { v: r, d: self.d / (2.0 * r) }
        }
    }
    impl std::ops::Add for Dual {
        type Output = Dual;
        fn add(self, o: Dual) -> Dual {
            Dual { v: self.v + o.v, d: self.d + o.d }
        }
    }
    impl std::ops::Sub for Dual {
        type Output = Dual;
        fn sub(self, o: Dual) -> Dual {
            Dual { v: self.v - o.v, d: self.d - o.d }
        }
    }
    impl std::ops::Mul for Dual {
        type Output = Dual;
        fn mul(self, o: Dual) -> Dual {
            Dual { v: self.v * o.v, d: self.d * o.v + self.v * o.d }
        }
    }
    impl std::ops::Div for Dual {
        type Output = Dual;
        fn div(self, o: Dual) -> Dual {
            Dual { v: self.v / o.v, d: (self.d * o.v - self.v * o.d) / (o.v * o.v) }
        }
    }
    impl std::ops::Neg for Dual {
        type Output = Dual;
        fn neg(self) -> Dual {
            Dual { v: -self.v, d: -self.d }
        }
    }

    /// Independent reference of the per-site model: returns <G, S(x)> + <b, sqrt_pi(x)>
    fn reference_surrogate(
        model: &SharedModel,
        x: &[Dual],
        G: &SMatrix<f64, 20, 20>,
        b: &SVector<f64, 20>,
    ) -> Dual {
        let c = Dual::constant;
        let log_pi: Vec<Dual> = (0..20)
            .map(|a| (0..NUM_COORDINATES).fold(c(0.0), |acc, k| acc + c(model.basis[(k, a)]) * x[k]))
            .collect();
        let max = log_pi.iter().map(|l| l.v).fold(f64::NEG_INFINITY, f64::max);
        let unnormalized: Vec<Dual> = log_pi.iter().map(|&l| (l - c(max)).exp()).collect();
        let total = unnormalized.iter().fold(c(0.0), |acc, &u| acc + u);
        let sqrt_pi: Vec<Dual> = unnormalized.iter().map(|&u| (u / total).sqrt()).collect();
        let fitness: Vec<Dual> = (0..20).map(|a| log_pi[a] - c(LOG_M_EQUI[a])).collect();
        // g(d) = d / (1 - exp(-d)) = 1 + d/2 + (d/2) coth(d/2) - 1; the Taylor series is used for small |d|,
        // since the derivative of the closed form suffers from cancellation (relative error ~ eps / |d|)
        let g = |d: Dual| {
            if d.v.abs() < 1e-2 {
                let d2 = d * d;
                c(1.0) + d * c(0.5)
                    + d2 * (c(1.0 / 12.0)
                        - d2 * (c(1.0 / 720.0) - d2 * (c(1.0 / 30240.0) - d2 * c(1.0 / 1209600.0))))
            } else {
                d / -(-d).exp_m1()
            }
        };

        let mut value = c(0.0);
        for i in 0..20 {
            for j in (i + 1)..20 {
                let S_ij = sqrt_pi[i] / sqrt_pi[j] * c(model.scaled_Mu[(i, j)]) * g(fitness[j] - fitness[i]);
                value = value + c(G[(i, j)]) * S_ij;
            }
        }
        for a in 0..20 {
            value = value + c(b[a]) * sqrt_pi[a];
        }
        value
    }

    #[test]
    fn backpropagation_matches_forward_mode_derivatives() {
        let model = test_shared(RATE_SCALING);

        // Arbitrary upstream gradients
        let G = SMatrix::<f64, 20, 20>::from_fn(|i, j| ((i * 20 + j) as f64 * 0.37).sin());
        let b = SVector::<f64, 20>::from_fn(|a, _| ((a as f64) * 1.3).cos());

        // x with fitness differences exactly zero: log_pi equal to the mutation equilibrium
        let neutral = model.basis * LOG_M_EQUI;
        let direction: Vec<f64> = test_point();

        let mut points: Vec<Vec<f64>> = vec![];
        for scale in [0.0, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1.0] {
            points.push((0..NUM_COORDINATES).map(|k| neutral[k] + scale * direction[k]).collect());
        }
        for scale in [1e-6, 1e-2, 1.0, 3.0] {
            points.push(direction.iter().map(|d| d * scale / 0.3).collect());
        }

        for x in points {
            let x_vec = SVector::<f64, NUM_COORDINATES>::from_column_slice(&x);
            let eval = model.evaluate(&x_vec);
            // The prior is checked in prior.rs
            let grad = model.backpropagate(&eval, &G, &b) - eval.grad_log_prior;

            let mut max_rel_error = 0.0f64;
            let max_grad = grad.iter().map(|g| g.abs()).fold(0.0, f64::max);
            for k in 0..NUM_COORDINATES {
                let x_dual: Vec<Dual> = (0..NUM_COORDINATES)
                    .map(|m| Dual { v: x[m], d: if m == k { 1.0 } else { 0.0 } })
                    .collect();
                let reference = reference_surrogate(&model, &x_dual, &G, &b).d;
                max_rel_error = max_rel_error.max((grad[k] - reference).abs() / max_grad);
            }
            let min_abs_fitness_diff = (0..20)
                .flat_map(|i| ((i + 1)..20).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let fitness = eval.log_pi - LOG_M_EQUI;
                    (fitness[j] - fitness[i]).abs()
                })
                .fold(f64::INFINITY, f64::min);
            println!(
                "min |f_j - f_i| {:.1e}: max error relative to max |grad| {:.2e}",
                min_abs_fitness_diff, max_rel_error
            );
            assert!(max_rel_error < 1e-13, "relative error {:e}", max_rel_error);
        }
    }

    /// The bridge estimate of the marginal likelihood of a site against brute force Monte Carlo from a Gaussian prior
    #[test]
    fn site_log_marginal_matches_prior_monte_carlo() {
        check_site_log_marginal(None);
    }

    /// The same with a log-normal site rate, which adds a dimension to the posterior and the proposal
    #[test]
    fn site_log_marginal_with_site_rates_matches_prior_monte_carlo() {
        check_site_log_marginal(Some(SiteRatePrior { sd: 0.5 }));
    }

    fn check_site_log_marginal(site_rate_prior: Option<SiteRatePrior>) {
        let mean = SVector::<f64, NUM_COORDINATES>::from_column_slice(&test_point());
        let std = 0.7;
        let shared = Arc::new(gaussian_shared(mean, std).with_site_rate_prior(site_rate_prior));
        let logp = || {
            let mut logp = test_logp();
            logp.shared = Arc::clone(&shared);
            logp
        };
        let settings = HmcSettings {
            num_tune: 400,
            num_draws: 500,
            target_ess: 200,
            max_draws: 20000,
            num_output_samples: 100,
            seed: 3,
            marginal: true,
            map_metric: false,
            ess_on_flux: false,
            continue_chains: false,
        };
        let init = with_initial_log_rate(mean.as_slice().to_vec(), site_rate_prior);
        // A single estimate has a standard deviation of about 0.1, so the bias is checked with the average of several chains
        let num_chains = 8;
        let estimate = (0..num_chains)
            .map(|seed| {
                let samples = sample_site(logp(), &init, &HmcSettings { seed, ..settings }, 0);
                site_log_marginal(&mut logp(), &samples, seed)
            })
            .sum::<f64>()
            / num_chains as f64;

        // log E_prior[likelihood]
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let mut uniform = || ((nuts_rs::rand::Rng::next_u64(&mut rng) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let mut tree_logp = logp();
        let mut log_likelihoods = vec![];
        let mut gradient = vec![0.0; init.len()];
        for _ in 0..1 << 17 {
            let mut normal = || (-2.0 * uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform()).cos();
            let mut position: Vec<f64> = (0..NUM_COORDINATES).map(|i| mean[i] + std * normal()).collect();
            if let Some(prior) = site_rate_prior {
                position.push(prior.mean() + prior.sd * normal());
            }
            let log_prior = shared.evaluate_position(&position).log_prior;
            log_likelihoods.push(tree_logp.logp(&position, &mut gradient).unwrap() - log_prior);
        }
        let reference = log_sum_exp(log_likelihoods.iter().copied()) - (log_likelihoods.len() as f64).ln();
        println!("bridge {:.4}, prior Monte Carlo {:.4}", estimate, reference);
        assert!((estimate - reference).abs() < 0.06, "bridge {} vs Monte Carlo {}", estimate, reference);
    }

    #[test]
    fn bridge_fixed_point_recovers_normalization_of_a_gaussian() {
        // Target q = exp(c) * N(0, 1) in one dimension, proposal g = N(0.3, 1.2^2)
        let c = 2.5;
        let log_n = |x: f64, m: f64, s: f64| -0.5 * ((x - m) / s).powi(2) - s.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
        let quantiles = |n: usize, m: f64, s: f64| -> Vec<f64> {
            // Deterministic stratified "draws" through the inverse CDF of a logistic approximation
            (0..n).map(|i| m + s * 0.5513 * (((i as f64 + 0.5) / n as f64) / (1.0 - (i as f64 + 0.5) / n as f64)).ln()).collect()
        };
        let posterior = quantiles(2000, 0.0, 1.0);
        let proposal = quantiles(2000, 0.3, 1.2);
        let lr = |x: &f64| c + log_n(*x, 0.0, 1.0) - log_n(*x, 0.3, 1.2);
        let log_z = bridge_fixed_point(&posterior.iter().map(lr).collect::<Vec<_>>(), &proposal.iter().map(lr).collect::<Vec<_>>());
        assert!((log_z - c).abs() < 0.02, "{}", log_z);
    }

    #[test]
    fn em_stops_on_the_tree_length_change_over_the_window() {
        let em = EmSettings { tree_length_tolerance: 0.01, window: 3, ..EmSettings::from_env() };
        // Tree lengths of the 32066 convergence test, iterations 10 to 16: stops at the last one
        let tree_lengths = [6.8612, 6.9200, 6.8612, 6.7914, 6.7559, 6.7526, 6.7588];
        let first_stop = (1..=tree_lengths.len())
            .find(|&n| em.tree_length_change(&tree_lengths[..n]).is_some_and(|c| c < em.tree_length_tolerance));
        assert_eq!(first_stop, Some(7));
        assert_eq!(em.tree_length_change(&tree_lengths[..3]), None);
    }

    #[test]
    fn mstep_schedule_ramps_up_to_the_full_settings() {
        let em = EmSettings { num_samples: 8, max_mstep_iterations: 50, mstep_ramp: 3, ..EmSettings::from_env() };
        let schedule: Vec<_> = (0..5).map(|i| em.mstep_schedule(i)).collect();
        assert_eq!(schedule, vec![(2, 12), (4, 25), (6, 37), (8, 50), (8, 50)]);
        let em = EmSettings { mstep_ramp: 0, ..em };
        assert_eq!(em.mstep_schedule(0), (8, 50));
        let em = EmSettings { num_samples: 1, mstep_ramp: 3, ..em };
        assert_eq!(em.mstep_schedule(0).0, 1);
    }

    /// With an all-gap column the posterior is the Gaussian prior: the Laplace E-step finds its mean, the draws come in
    /// antithetic pairs around it, and the importance weights are 1. A column with data gets finite weights of mean 1.
    #[test]
    fn laplace_e_step_is_exact_for_a_gaussian_posterior() {
        let mean = SVector::<f64, NUM_COORDINATES>::from_fn(|i, _| 0.2 * ((i as f64) * 1.3).sin());
        let shared = Arc::new(gaussian_shared(mean, 0.4));
        let tree = Arc::new(test_tree());
        let alignment: Vec<u8> = [20u8, 20, 20, 20, 20].iter().chain(ALIGNMENT.iter()).copied().collect();
        let init = vec![vec![0.0; NUM_COORDINATES]; 2];
        let num_samples = 8;
        let result = laplace_e_step(&shared, &tree, &alignment, 5, &init, num_samples, 7, true, &[1.0, 1.0], Verbosity::Quiet, "test");
        for i in 0..NUM_COORDINATES {
            assert!((result.modes[0][i] - mean[i]).abs() < 1e-5, "mode {} vs mean {}", result.modes[0][i], mean[i]);
            let draw_mean = (0..num_samples).map(|k| result.samples[0].thinned_draws[k * NUM_COORDINATES + i]).sum::<f64>() / num_samples as f64;
            assert!((draw_mean - mean[i]).abs() < 1e-5);
        }
        let weights = result.weights.unwrap();
        for k in 0..num_samples {
            assert!((weights[k][0] - 1.0).abs() < 1e-3, "weight {}", weights[k][0]);
            assert!(weights[k][1].is_finite() && weights[k][1] >= 0.0);
        }
        let mean_weight = (0..num_samples).map(|k| weights[k][1]).sum::<f64>() / num_samples as f64;
        assert!((mean_weight - 1.0).abs() < 1e-12);
        // The draws are the same for the same seed
        let again = laplace_e_step(&shared, &tree, &alignment, 5, &init, num_samples, 7, false, &[1.0, 1.0], Verbosity::Quiet, "test");
        assert_eq!(again.samples[1].thinned_draws, result.samples[1].thinned_draws);
        assert!(again.weights.is_none());
    }

    #[test]
    fn tree_scale_step_moves_towards_the_best_scale_and_never_makes_the_estimate_worse() {
        use crate::batch::tests::{NUM_LEAVES, PARENTS, alignment, branch_lengths, log_pi, test_Mu};
        let alignment = alignment();
        let columns: Vec<&[u8]> = alignment.chunks_exact(NUM_LEAVES).collect();
        let Mu = test_Mu();
        let weights = vec![1.0; columns.len()];
        // one draw: the estimate is the log likelihood of that draw, relative to the old parameters
        let draws = vec![log_pi()];
        let ll = |factor: f64| {
            let b: Vec<f64> = branch_lengths().iter().map(|x| x * factor).collect();
            batch::site_log_likelihoods(&PARENTS, &columns, &Mu, &draws[0], &b, 1.0, None).iter().sum::<f64>()
        };
        // nothing changed: no gain at u = 0
        let same = tree_scale_step(&PARENTS, &columns, &Mu, 1.0, &branch_lengths(), &Mu, 1.0, &branch_lengths(), &draws, None, &weights);
        assert!(same.gain_mstep.abs() < 1e-9);
        assert!(same.gain_scaled >= same.gain_mstep);
        assert!((same.median_ess - 1.0).abs() < 1e-12);
        // the step goes in the direction in which the log likelihood rises and improves it
        let best = (1..400).map(|i| 0.2 + 0.01 * i as f64).max_by(|a, b| ll(*a).total_cmp(&ll(*b))).unwrap();
        for start in [0.5, 2.0] {
            let b: Vec<f64> = branch_lengths().iter().map(|x| x * start).collect();
            let step = tree_scale_step(&PARENTS, &columns, &Mu, 1.0, &branch_lengths(), &Mu, 1.0, &b, &draws, None, &weights);
            assert!(step.factor != 1.0, "start {start}: no step");
            assert_eq!(step.factor > 1.0, best > start, "start {start}, best {best}, factor {}", step.factor);
            assert!((step.gain_scaled - (ll(start * step.factor) - ll(1.0))).abs() < 1e-6);
            assert!(step.gain_scaled > step.gain_mstep);
        }
    }

    #[test]
    fn saem_window_is_short_in_the_warmup_then_grows_to_the_maximum() {
        let saem = SaemSettings {
            iterations: 100,
            draws: 10,
            warmup: 3,
            max_warmup: 100,
            trend_window: 5,
            warmup_window: 2,
            max_window: 5,
            mstep_iterations: 5,
            prior_iterations: 20,
            tree_length_tolerance: 0.005,
            tol_window: 10,
            newton_draws: 0,
            samples: 1,
        };
        let windows: Vec<usize> = (0..9).map(|i| saem.window(i, if i >= 3 { Some(3) } else { None })).collect();
        assert_eq!(windows, vec![1, 2, 2, 3, 4, 5, 5, 5, 5]);
        // the warm-up lasts while the tree length drifts and ends once it is flat (or after max_warmup)
        let rising: Vec<f64> = (0..10).map(|i| 10.0 + i as f64).collect();
        assert!(!saem.warmup_done(10, &rising));
        let flat: Vec<f64> = (0..10).map(|i| 10.0 + if i % 2 == 0 { 0.01 } else { -0.01 }).collect();
        assert!(saem.warmup_done(10, &flat));
        assert!(!saem.warmup_done(2, &flat), "at least `warmup` iterations");
        assert!(saem.warmup_done(100, &rising), "at the latest after max_warmup");
        let settings = HmcSettings::from_env();
        let em = EmSettings::from_env();
        let hmc = saem.hmc_settings(&settings, &em, 4);
        assert_eq!((hmc.num_draws, hmc.max_draws, hmc.num_output_samples, hmc.target_ess), (10, 10, 1, 0));
        assert_eq!(hmc.seed, settings.seed + 5);
    }

    /// Full gradient including phylo_grad against a fourth order central difference
    #[test]
    fn full_gradient_matches_fourth_order_finite_differences() {
        let mut logp = test_logp();
        let mut dummy = vec![0.0; NUM_COORDINATES];
        for x in [test_point(), test_point().iter().map(|v| v * 5.0).collect::<Vec<f64>>()] {
            let mut grad = vec![0.0; NUM_COORDINATES];
            logp.logp(&x, &mut grad).unwrap();
            let max_grad = grad.iter().map(|g| g.abs()).fold(0.0, f64::max);
            let h = 1e-3;
            let mut max_rel_error = 0.0f64;
            for k in 0..NUM_COORDINATES {
                let mut f = |offset: f64| {
                    let mut xs = x.clone();
                    xs[k] += offset;
                    logp.logp(&xs, &mut dummy).unwrap()
                };
                let fd = (-f(2.0 * h) + 8.0 * f(h) - 8.0 * f(-h) + f(-2.0 * h)) / (12.0 * h);
                max_rel_error = max_rel_error.max((fd - grad[k]).abs() / max_grad);
            }
            println!("full gradient vs 4th order FD: max error relative to max |grad| {:.2e}", max_rel_error);
            assert!(max_rel_error < 1e-9, "relative error {:e}", max_rel_error);
        }
    }

    #[test]
    fn logp_timing() {
        let mut logp = test_logp();
        let x = vec![0.1; NUM_COORDINATES];
        let mut grad = vec![0.0; NUM_COORDINATES];
        let n = 2000;
        let start = std::time::Instant::now();
        for _ in 0..n {
            logp.logp(&x, &mut grad).unwrap();
        }
        println!("logp+grad: {:.1} us", start.elapsed().as_secs_f64() * 1e6 / n as f64);
    }

    /// Timing of the parts of logp on a random binary tree with 100 leaves
    #[test]
    #[ignore]
    fn logp_timing_100_leaves() {
        let num_leaves = 100;
        let mut state = 1u64;
        let mut uniform = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        // Random topology by joining random pairs of the remaining subtrees
        let mut parents = vec![-1i32; 2 * num_leaves - 1];
        let mut open: Vec<usize> = (0..num_leaves).collect();
        let mut next = num_leaves;
        while open.len() > 1 {
            let a = open.swap_remove((uniform() * open.len() as f64) as usize);
            let b = open.swap_remove((uniform() * open.len() as f64) as usize);
            parents[a] = next as i32;
            parents[b] = next as i32;
            open.push(next);
            next += 1;
        }
        let branch_lengths: Vec<f64> = (0..parents.len()).map(|_| 0.01 + 0.29 * uniform()).collect();
        let alignment: Vec<u8> = (0..num_leaves).map(|i| [0u8, 3, 3, 7, 20][i % 5]).collect();
        let shared = Arc::new(test_shared(RATE_SCALING));
        let mut logp = new_site_logp(&shared, &Arc::new(Tree::new(&parents, &branch_lengths)), &alignment, num_leaves, 0);
        let x = SVector::<f64, NUM_COORDINATES>::from_column_slice(&test_point());
        let mut grad = vec![0.0; NUM_COORDINATES];
        let n = 5000;
        let time = |f: &mut dyn FnMut()| {
            let start = std::time::Instant::now();
            for _ in 0..n {
                f();
            }
            start.elapsed().as_secs_f64() * 1e6 / n as f64
        };
        let total = time(&mut || {
            logp.logp(x.as_slice(), &mut grad).unwrap();
        });
        let model = Arc::clone(&logp.shared);
        let eval = model.evaluate(&x);
        let evaluate = time(&mut || {
            std::hint::black_box(model.evaluate(&x));
        });
        let tree = Arc::clone(&logp.tree);
        let mut workspace = Workspace::new(tree.num_nodes(), num_leaves);
        let mut felsenstein = || {
            phylo_grad::calculate_gradients_single_column(
                &tree.parents,
                &alignment,
                &tree.branch_lengths,
                eval.S.as_view(),
                eval.sqrt_pi.as_view(),
                &mut workspace,
                None,
            )
        };
        let result = felsenstein();
        let felsenstein = time(&mut || {
            std::hint::black_box(felsenstein());
        });
        let backpropagate = time(&mut || {
            std::hint::black_box(model.backpropagate(&eval, &result.grad_s, &result.grad_sqrt_pi));
        });
        println!(
            "100 leaves: logp+grad {:.1} us = evaluate {:.1} + phylo_grad {:.1} + backpropagate {:.1}",
            total, evaluate, felsenstein, backpropagate
        );
    }

    #[test]
    fn persistent_chains_follow_a_changed_posterior() {
        // A narrow Gaussian prior dominates the posterior, so moving its mean moves the posterior by about as much
        let gaussian_prior = |shift: f64| {
            let mean = SVector::<f64, NUM_COORDINATES>::from_iterator(test_point().iter().map(|x| x + shift));
            Arc::new(gaussian_shared(mean, 0.3))
        };
        let tree = Arc::new(test_tree());
        let alignment: Vec<u8> = ALIGNMENT.iter().chain(ALIGNMENT.iter()).copied().collect();
        let init = vec![test_point(); 2];
        let settings = HmcSettings {
            num_tune: 200,
            num_draws: 400,
            target_ess: 100,
            max_draws: 20000,
            num_output_samples: 100,
            seed: 5,
            marginal: false,
            map_metric: false,
            ess_on_flux: false,
            continue_chains: false,
        };
        let mean_draw = |samples: &SiteSamples| {
            samples
                .thinned_draws
                .chunks_exact(NUM_COORDINATES)
                .map(SVector::<f64, NUM_COORDINATES>::from_column_slice)
                .sum::<SVector<f64, NUM_COORDINATES>>()
                / settings.num_output_samples as f64
        };

        let mut chains = Vec::new();
        let before = sample_sites_persistent(&mut chains, &gaussian_prior(0.0), &tree, &alignment, 5, &init, &settings, 20, Verbosity::Quiet, "before");
        let after = sample_sites_persistent(&mut chains, &gaussian_prior(1.0), &tree, &alignment, 5, &init, &settings, 20, Verbosity::Quiet, "after");
        let fresh = sample_sites(&gaussian_prior(1.0), &tree, &alignment, 5, &init, &settings, Verbosity::Quiet, "fresh");
        for site in 0..2 {
            let shift = (mean_draw(&after[site]) - mean_draw(&before[site])).mean();
            assert!((shift - 1.0).abs() < 0.2, "site {}: the posterior mean moved by {} instead of about 1", site, shift);
            // Each coordinate of a mean has a Monte Carlo error of about 0.03
            let difference = (mean_draw(&after[site]) - mean_draw(&fresh[site])).abs().max();
            assert!(difference < 0.15, "site {}: continued and fresh chains differ by {}", site, difference);
        }
    }

    /// The preconditioned log posterior is the log posterior at x = center + L y, its gradient the chain rule, and L
    /// is the Laplace covariance: L^T (-H) L = I at the mode
    #[test]
    fn preconditioner_is_the_laplace_covariance() {
        let mut logp = test_logp_with_site_rates(RATE_SCALING, 0.5);
        let mut init = test_point();
        init.push(0.3);
        let precond = logp.preconditioner(&init).unwrap();
        let dim = init.len();
        let y: Vec<f64> = (0..dim).map(|i| 0.4 * ((i as f64) * 0.9).cos()).collect();
        let x = precond.to_x(&y);
        assert!(precond.to_y(&x).iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-10));
        let mut grad_x = vec![0.0; dim];
        let value_x = logp.logp_x(&x, &mut grad_x).unwrap();
        let mut preconditioned = test_logp_with_site_rates(RATE_SCALING, 0.5).with_precond(Some(Arc::clone(&precond)));
        let mut grad_y = vec![0.0; dim];
        assert!((preconditioned.logp(&y, &mut grad_y).unwrap() - value_x).abs() < 1e-10);
        let eps = 1e-6;
        let mut dummy = vec![0.0; dim];
        for i in 0..dim {
            let (mut yp, mut ym) = (y.clone(), y.clone());
            yp[i] += eps;
            ym[i] -= eps;
            let fd = (preconditioned.logp(&yp, &mut dummy).unwrap() - preconditioned.logp(&ym, &mut dummy).unwrap()) / (2.0 * eps);
            assert!((fd - grad_y[i]).abs() < 1e-5 * (1.0 + fd.abs()), "component {}: {} vs {}", i, fd, grad_y[i]);
        }
        // At the mode the gradient vanishes and the Hessian in y is -I (all eigenvalues are above MIN_PRECISION here)
        let mode = vec![0.0; dim];
        let mut g0 = vec![0.0; dim];
        preconditioned.logp(&mode, &mut g0).unwrap();
        assert!(g0.iter().all(|g| g.abs() < 1e-3), "{:?}", g0);
        let h = 1e-4;
        for k in 0..dim {
            let (mut yp, mut ym) = (mode.clone(), mode.clone());
            yp[k] += h;
            ym[k] -= h;
            let (mut gp, mut gm) = (vec![0.0; dim], vec![0.0; dim]);
            preconditioned.logp(&yp, &mut gp).unwrap();
            preconditioned.logp(&ym, &mut gm).unwrap();
            for i in 0..dim {
                let expected = if i == k { -1.0 } else { 0.0 };
                assert!(((gp[i] - gm[i]) / (2.0 * h) - expected).abs() < 1e-3, "({}, {})", i, k);
            }
        }
    }

    /// The posterior means with the MAP metric agree with those of the diagonal metric
    #[test]
    fn map_metric_samples_the_same_posterior() {
        let num_sites = 6;
        let alignment: Vec<u8> = (0..num_sites * 5).map(|i| ((i * 7 + i / 5) % 21) as u8).collect();
        let shared = Arc::new(test_shared(RATE_SCALING));
        let tree = Arc::new(test_tree());
        let init = vec![test_point(); num_sites];
        let settings = HmcSettings {
            num_tune: 300,
            num_draws: 2000,
            target_ess: 1000,
            max_draws: 20000,
            num_output_samples: 5,
            seed: 3,
            marginal: false,
            map_metric: false,
            ess_on_flux: false,
            continue_chains: false,
        };
        let diag = sample_sites(&shared, &tree, &alignment, 5, &init, &settings, Verbosity::Quiet, "diag");
        let map = sample_sites(&shared, &tree, &alignment, 5, &init, &HmcSettings { map_metric: true, ..settings }, Verbosity::Quiet, "map");
        for (d, m) in diag.iter().zip(&map) {
            assert!((d.mean_pi - m.mean_pi).abs().max() < 0.02, "{} vs {}", d.mean_pi, m.mean_pi);
        }
    }

    /// draws_per_sample * samples E-step draws, at least 5 * draws_per_sample (10 gives the former max(10 * samples, 50))
    #[test]
    fn e_step_draws_per_sample() {
        let settings = HmcSettings::from_env();
        let draws = |num_samples: usize, draws_per_sample: usize| {
            EmSettings { num_samples, draws_per_sample, ..EmSettings::from_env() }.hmc_settings(&settings, 0).num_draws
        };
        assert_eq!(draws(8, 10), 80);
        assert_eq!(draws(2, 10), 50);
        assert_eq!(draws(8, 3), 24);
        assert_eq!(draws(2, 3), 15);
    }
}
