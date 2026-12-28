/*
    <one line to give the program's name and a brief idea of what it does.>
    Copyright (C) 2012  BUI Quang Minh <email>

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/


#include "modelset.h"

ModelSet::ModelSet(const char *model_name, PhyloTree *tree) : ModelMarkov(tree)
{
	name = full_name = model_name;
	name += "+SSF";
	full_name += "+site-specific state-frequency model (unpublished)";
}

void ModelSet::computeTransMatrix(double time, double* trans_matrix, int mixture, int selected_row)
{
    // TODO not working with vectorization
    ASSERT(0);
	for (iterator it = begin(); it != end(); it++) {
		(*it)->computeTransMatrix(time, trans_matrix, mixture, selected_row);
		trans_matrix += (num_states * num_states);
	}
}

void ModelSet::computeTransDerv(double time, double* trans_matrix, double* trans_derv1, double* trans_derv2, int mixture)
{
    // TODO not working with vectorization
    ASSERT(0);
	for (iterator it = begin(); it != end(); it++) {
		(*it)->computeTransDerv(time, trans_matrix, trans_derv1, trans_derv2, mixture);
		trans_matrix += (num_states * num_states);
		trans_derv1 += (num_states * num_states);
		trans_derv2 += (num_states * num_states);
	}
}

int ModelSet::getPtnModelID(int ptn)
{
    if (num_draws > 1) {
        // first posterior draw of the pattern
        int vsize = max((int)phylo_tree->vector_size, 1);
        ptn = (ptn - ptn % vsize) * num_draws + ptn % vsize;
    }
    ASSERT(ptn >= 0 && ptn < size());
    return ptn;
}


double ModelSet::computeTrans(double time, int model_id, int state1, int state2) {
    // compact symmetric form (see decomposeRateMatrix):
    // P(t)[s1][s2] = w[s1]/w[s2] * sum_k V[s1][k] V[s2][k] exp(lambda_k t)
    size_t vsize = max(phylo_tree->vector_size, (size_t)1);
    size_t lane = model_id % vsize;
    size_t start = model_id - lane;
    const double *V = &eigenvectors[start*num_states*num_states + lane];
    const double *w = &eigen_row_scale[start*num_states + lane];
    const double *eval = &eigenvalues[start*num_states + lane];
    const double *V1 = V + state1*num_states*vsize, *V2 = V + state2*num_states*vsize;
    double trans_prob = 0.0;
    for (size_t k = 0; k < num_states; k++) {
        trans_prob += V1[k*vsize] * V2[k*vsize] * exp(time * eval[k*vsize]);
    }
    return trans_prob * w[state1*vsize] / w[state2*vsize];
}

double ModelSet::computeTrans(double time, int model_id, int state1, int state2, double &derv1, double &derv2) {
    size_t vsize = max(phylo_tree->vector_size, (size_t)1);
    size_t lane = model_id % vsize;
    size_t start = model_id - lane;
    const double *V = &eigenvectors[start*num_states*num_states + lane];
    const double *w = &eigen_row_scale[start*num_states + lane];
    const double *eval = &eigenvalues[start*num_states + lane];
    const double *V1 = V + state1*num_states*vsize, *V2 = V + state2*num_states*vsize;
    double ratio = w[state1*vsize] / w[state2*vsize];
    double trans_prob = 0.0;
    derv1 = derv2 = 0.0;
    for (size_t k = 0; k < num_states; k++) {
        double val = eval[k*vsize];
        double trans = V1[k*vsize] * V2[k*vsize] * exp(time * val) * ratio;
        double trans2 = trans * val;
        trans_prob += trans;
        derv1 += trans2;
        derv2 += trans2 * val;
    }
    return trans_prob;
}

int ModelSet::getNDim()
{
	ASSERT(size());
    return front()->getNDim();
}

void ModelSet::writeInfo(ostream& out)
{
    if (empty()) {
        return;
    }
	if (verbose_mode >= VB_DEBUG) {
		int i = 1;
		for (iterator it = begin(); it != end(); it++, i++) {
			out << "Partition " << i << ":" << endl;
			(*it)->writeInfo(out);
		}
	} else {
		front()->writeInfo(out);
	}
}

void ModelSet::getStateFrequency(double *state_freq, int mixture) {
    ASSERT(mixture >= -1);
    if (mixture >= 0) {
        at(mixture)->getStateFrequency(state_freq);
        return;
    }
    // default: return the +F freqs across all patterns
    ModelMarkov::getStateFrequency(state_freq);
}

void ModelSet::decomposeRateMatrix()
{
    if (empty()) {
        return;
    }
    if (!eigen_row_scale) {
        joinEigenMemory();
    }
    // Every model is decomposed into a scratch buffer and stored in the compact symmetric form
    //   U = diag(w) V,  U^-1 = V^T diag(1/w),  V orthogonal, w_x = 1/sqrt(pi_x),
    // which is what both reversible decompositions (Eigen3 and eigensystem_sym) produce:
    // eigenvectors holds V, eigen_row_scale holds w, laid out like the eigenvalues, and the
    // inverse eigenvectors are not stored. w and V are read off the computed inverse, whose
    // column x is s_x V[x][.] with |V[x][.]| = 1, and checked against the computed eigenvectors.
    // The models of a block of vector_size patterns are interleaved: entry j of model m is at
    // (m - m % vsize) * len + j * vsize + m % vsize.
    size_t nmodels = size();
    size_t nmixtures = get_safe_upper_limit(nmodels);
    size_t vsize = max(phylo_tree->vector_size, (size_t)1);
    ASSERT(nmixtures % vsize == 0);
    size_t n = num_states, states2 = n*n;
    double *eval = aligned_alloc<double>(n);
    double *evec = aligned_alloc<double>(states2);
    double *inv_evec = aligned_alloc<double>(states2);
    double *inv_evec_t = aligned_alloc<double>(states2);
    double max_dev = 0.0;
    for (size_t m = 0; m < nmixtures; m++) {
        if (m < nmodels) {
            // padding models (m >= nmodels) repeat the last one, still in the scratch buffer
            ModelMarkov *model = at(m);
            model->eigenvalues = eval;
            model->eigenvectors = evec;
            model->inv_eigenvectors = inv_evec;
            model->inv_eigenvectors_transposed = inv_evec_t;
            model->decomposeRateMatrix();
            model->eigenvalues = model->eigenvectors = nullptr;
            model->inv_eigenvectors = model->inv_eigenvectors_transposed = nullptr;
        }
        size_t lane = m % vsize, start = m - lane;
        double *eval_out = &eigenvalues[start*n + lane];
        double *V_out = &eigenvectors[start*states2 + lane];
        double *w_out = &eigen_row_scale[start*n + lane];
        for (size_t k = 0; k < n; k++)
            eval_out[k*vsize] = eval[k];
        for (size_t x = 0; x < n; x++) {
            double s2 = 0.0, row_max = 0.0;
            for (size_t k = 0; k < n; k++) {
                s2 += inv_evec[k*n+x] * inv_evec[k*n+x];
                row_max = max(row_max, fabs(evec[x*n+k]));
            }
            double s = sqrt(s2);
            ASSERT(s > 0.0);
            w_out[x*vsize] = 1.0 / s;
            for (size_t k = 0; k < n; k++) {
                double v = inv_evec[k*n+x] / s;
                V_out[(x*n+k)*vsize] = v;
                max_dev = max(max_dev, fabs(v / s - evec[x*n+k]) / (1.0 + row_max));
            }
        }
    }
    aligned_free(inv_evec_t);
    aligned_free(inv_evec);
    aligned_free(evec);
    aligned_free(eval);
    if (max_dev > 1e-6) {
        outError("Site-specific model: eigenvectors are not in the symmetric form of a reversible model (deviation "
                 + convertDoubleToString(max_dev) + ")");
    }
}

bool ModelSet::getVariables(double* variables)
{
	ASSERT(size());
    bool changed = false;
	for (iterator it = begin(); it != end(); it++)
		changed |= (*it)->getVariables(variables);
    return changed;
}

void ModelSet::setVariables(double* variables)
{
	ASSERT(size());
	front()->setVariables(variables);
}

ModelSet::~ModelSet()
{
    for (reverse_iterator rit = rbegin(); rit != rend(); rit++) {
        (*rit)->eigenvalues = nullptr;
        (*rit)->eigenvectors = nullptr;
        (*rit)->inv_eigenvectors = nullptr;
        (*rit)->inv_eigenvectors_transposed = nullptr;
        delete (*rit);
    }
    aligned_free(eigen_row_scale);
}

void ModelSet::joinEigenMemory() {
    size_t nmixtures = get_safe_upper_limit(size());
    aligned_free(eigenvalues);
    aligned_free(eigenvectors);
    aligned_free(inv_eigenvectors);
    aligned_free(inv_eigenvectors_transposed);
    aligned_free(eigen_row_scale);

    // compact symmetric form, see decomposeRateMatrix: eigenvalues, V and w only
    eigenvalues = aligned_alloc<double>(num_states*nmixtures);
    eigenvectors = aligned_alloc<double>(num_states*num_states*nmixtures);
    eigen_row_scale = aligned_alloc<double>(num_states*nmixtures);

    // the per-pattern models keep no eigen arrays: decomposeRateMatrix decomposes them one by one
    // into a scratch buffer
    for (iterator it = begin(); it != end(); it++) {
        aligned_free((*it)->eigenvalues);
        aligned_free((*it)->eigenvectors);
        aligned_free((*it)->inv_eigenvectors);
        aligned_free((*it)->inv_eigenvectors_transposed);
    }
}
