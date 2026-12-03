//! Simulation of alignments under a site-specific model in the classical parametrization, e.g. a fitted PMSF model
//! (IQ-TREE -ft / -fs, also CAT-PMSF), which AliSim cannot simulate:
//!
//!   Q_i = r_i R diag(pi_i) / mu_i,   mu_i = sum_a pi_ia sum_{b != a} R_ab pi_ib
//!
//! every site matrix normalized to one expected substitution per unit time (as IQ-TREE's modelfactory builds the PMSF
//! models), then multiplied by the site rate r_i.
//!
//!   --sitefreq FILE   pi_i: IQ-TREE's .sitefreq (per line the site, 1-based, and its 20 frequencies)
//!   site rates, one of
//!     --rates FILE                  IQ-TREE's .rate (--rate: per line the site and its rate, e.g. the posterior mean)
//!     --rate-categories r1:w1,...   e.g. the +G4 table of the .iqtree: every site of every replicate draws a category
//!                                   with the weights w
//!     --rate-categories r1:w1,... --siteprob FILE
//!                                   every site of every replicate draws its category from its posterior, IQ-TREE's
//!                                   .siteprob (-wspr); the weights w are then unused
//!   --model LG|Poisson (default LG) or --exchangeabilities FILE (a PAML matrix, its lower triangle: the first 190
//!   numbers): R
//!
//! See simulate_common.rs for the tree, the alignment and the output.

#![allow(non_snake_case)]

#[path = "simulate_common.rs"]
mod common;

use common::{SiteModels, SiteProcess, Tree, read_text};
use mutsel_rust::Result;
use phylo_grad::nalgebra::{SMatrix, SVector};
use rayon::prelude::*;

const USAGE: &str = "usage: simulate_site_specific_model --sitefreq <file> \
(--rates <file.rate> | --rate-categories r1:w1,... [--siteprob <file>]) [--model LG|Poisson | --exchangeabilities <PAML file>] \
--tree <newick> [--alignment <fasta>] --out <prefix> [--replicates 100] [--seed 1] [--no-gaps] [--threads N]";

/// LG exchangeabilities as in IQ-TREE (model/modelprotein.cpp), PAML lower triangle
const LG: &str = "
0.425093
0.276818 0.751878
0.395144 0.123954 5.076149
2.489084 0.534551 0.528768 0.062556
0.969894 2.807908 1.695752 0.523386 0.084808
1.038545 0.363970 0.541712 5.243870 0.003499 4.128591
2.066040 0.390192 1.437645 0.844926 0.569265 0.267959 0.348847
0.358858 2.426601 4.509238 0.927114 0.640543 4.813505 0.423881 0.311484
0.149830 0.126991 0.191503 0.010690 0.320627 0.072854 0.044265 0.008705 0.108882
0.395337 0.301848 0.068427 0.015076 0.594007 0.582457 0.069673 0.044261 0.366317 4.145067
0.536518 6.326067 2.145078 0.282959 0.013266 3.234294 1.807177 0.296636 0.697264 0.159069 0.137500
1.124035 0.484133 0.371004 0.025548 0.893680 1.672569 0.173735 0.139538 0.442472 4.273607 6.312358 0.656604
0.253701 0.052722 0.089525 0.017416 1.105251 0.035855 0.018811 0.089586 0.682139 1.112727 2.592692 0.023918 1.798853
1.177651 0.332533 0.161787 0.394456 0.075382 0.624294 0.419409 0.196961 0.508851 0.078281 0.249060 0.390322 0.099849 0.094464
4.727182 0.858151 4.008358 1.240275 2.784478 1.223828 0.611973 1.739990 0.990012 0.064105 0.182287 0.748683 0.346960 0.361819 1.338132
2.139501 0.578987 2.000679 0.425860 1.143480 1.080136 0.604545 0.129836 0.584262 1.033739 0.302936 1.136863 2.020366 0.165001 0.571468 6.472279
0.180717 0.593607 0.045376 0.029890 0.670128 0.236199 0.077852 0.268491 0.597054 0.111660 0.619632 0.049906 0.696175 2.457121 0.095131 0.248862 0.140825
0.218959 0.314440 0.612025 0.135107 1.165532 0.257336 0.120037 0.054679 5.306834 0.232523 0.299648 0.131932 0.481306 7.803902 0.089613 0.400547 0.245841 3.151815
2.547870 0.170887 0.083688 0.037967 1.959291 0.210332 0.245034 0.076701 0.119013 10.649107 1.702745 0.185202 1.898718 0.654683 0.296501 0.098369 2.188158 0.189510 0.249313";

/// Symmetric exchangeabilities from a PAML lower triangle (row-major over a > b), the first 190 numbers of the text
fn paml_exchangeabilities(text: &str) -> Result<SMatrix<f64, 20, 20>> {
    let numbers: Vec<f64> = text.split_whitespace().filter_map(|t| t.parse().ok()).take(190).collect();
    if numbers.len() < 190 || numbers.iter().any(|&x| !(x >= 0.0)) {
        return Err("a PAML matrix needs 190 non-negative exchangeabilities".into());
    }
    let mut R = SMatrix::zeros();
    let lower = (1..20).flat_map(|a| (0..a).map(move |b| (a, b)));
    for ((a, b), r) in lower.zip(numbers) {
        (R[(a, b)], R[(b, a)]) = (r, r);
    }
    Ok(R)
}

/// The numbers after the site of every line of an IQ-TREE per-site file whose first field is the site (1-based,
/// consecutive); every line must have at least `min_columns` of them
fn read_site_lines(path: &str, min_columns: usize) -> Result<Vec<Vec<f64>>> {
    let mut sites = vec![];
    for fields in read_text(path)?.lines().map(|l| l.split_whitespace().collect::<Vec<_>>()) {
        if fields.first().is_none_or(|s| s.parse::<usize>().is_err()) {
            continue;
        }
        if fields[0].parse::<usize>()? != sites.len() + 1 || fields.len() < min_columns + 1 {
            return Err(format!("{}: line of site {} is not site {} with {} numbers", path, fields[0], sites.len() + 1, min_columns).into());
        }
        sites.push(fields[1..].iter().map(|x| x.parse()).collect::<std::result::Result<Vec<f64>, _>>()?);
    }
    Ok(sites)
}

fn main() -> Result<()> {
    let mut a: [Option<String>; 5] = Default::default();
    let [sitefreq, rates, siteprob, model, exchangeabilities] = &mut a;
    let mut options = common::parse_args(USAGE, |arg, value| {
        let slot = match arg {
            "--sitefreq" => &mut *sitefreq,
            "--rates" => &mut *rates,
            "--siteprob" => &mut *siteprob,
            "--model" => &mut *model,
            "--exchangeabilities" => &mut *exchangeabilities,
            _ => return Ok(false),
        };
        *slot = Some(value()?);
        Ok(true)
    })?;
    let [sitefreq, rates, siteprob, model, exchangeabilities] = a;
    // Exactly one of --rates and --rate-categories, --siteprob only with --rate-categories
    let categories = options.rate_categories.is_some();
    let (Some(sitefreq), Some(tree), true) = (sitefreq, &options.tree, rates.is_some() != categories && (siteprob.is_none() || categories)) else {
        return Err(USAGE.into());
    };
    let tree = Tree::from_newick(tree)?;

    let (R, base) = match (exchangeabilities, model.unwrap_or("LG".into())) {
        (Some(path), _) => (paml_exchangeabilities(&read_text(&path)?).map_err(|e| format!("{}: {}", path, e))?, path),
        (None, model) => match model.to_ascii_uppercase().as_str() {
            "LG" => (paml_exchangeabilities(LG)?, model),
            "POISSON" | "JC" => (SMatrix::from_element(1.0), model),
            _ => return Err(format!("--model {}: LG or Poisson, else give --exchangeabilities", model).into()),
        },
    };
    let freqs: Vec<Vec<f64>> = read_site_lines(&sitefreq, 20)?.into_iter().map(|f| f[..20].to_vec()).collect();
    if freqs.iter().flatten().any(|&x| !(x >= 0.0)) {
        return Err(format!("{}: negative or invalid frequency", sitefreq).into());
    }
    // Every site matrix normalized to one expected substitution per unit time
    let processes: Vec<SiteProcess> = freqs
        .par_iter()
        .map(|f| {
            let pi = SVector::<f64, 20>::from_column_slice(f);
            let pi = pi / pi.sum();
            let mu = (0..20).map(|a| (0..20).filter(|&b| b != a).map(|b| pi[a] * R[(a, b)] * pi[b]).sum::<f64>()).sum::<f64>();
            SiteProcess::from_exchangeabilities(&R, &pi, 1.0 / mu)
        })
        .collect();

    let (models, source) = match (rates, siteprob) {
        (Some(path), _) => {
            let rates: Vec<f64> = read_site_lines(&path, 1)?.into_iter().map(|r| r[0]).collect();
            if rates.len() != processes.len() || rates.iter().any(|&r| !(r >= 0.0)) {
                return Err(format!("{}: {} non-negative rates needed, one per site of the .sitefreq", path, processes.len()).into());
            }
            let num_sites = rates.len();
            let make = move |site: usize, _: &mut _| processes[site].scaled(rates[site]);
            (SiteModels { num_sites, draws: 1, weights: None, make: Box::new(make) }, "site rates")
        }
        (None, Some(path)) => {
            // The category of every site drawn from its posterior, which includes the categories' weights
            let category_rates = options.rate_categories.take().unwrap().0;
            let draws = category_rates.len();
            let siteprob = read_site_lines(&path, draws)?;
            if siteprob.len() != processes.len() || siteprob.iter().any(|p| p.len() != draws || p.iter().any(|&x| !(x >= 0.0))) {
                return Err(format!("{}: {} sites with {} probabilities needed (+I is not supported)", path, processes.len(), draws).into());
            }
            let make = move |i: usize, _: &mut _| processes[i / draws].scaled(category_rates[i % draws]);
            let models = SiteModels { num_sites: siteprob.len(), draws, weights: Some(siteprob.concat()), make: Box::new(make) };
            (models, "rate category from its posterior")
        }
        // --sitefreq with --rate-categories: the category drawn by common::simulate with its weights
        (None, None) => {
            let num_sites = processes.len();
            let make = move |site: usize, _: &mut _| processes[site].scaled(1.0);
            (SiteModels { num_sites, draws: 1, weights: None, make: Box::new(make) }, "rate categories from their weights")
        }
    };
    let source = format!("site frequencies, {}, exchangeabilities {}", source, base);
    common::simulate("simulate_site_specific_model", &source, &tree, &models, &options)
}
