/* Original-coordinate entrywise infinity norm, including signed low-rank sums.
 * Evaluate one column at a time: O(max block dimension) dense workspace.
 * Low-rank objectives require O(sum n_b^2 rank_b) arithmetic, once at setup.
 */
#pragma once
#include "sdp_types.h"
#include <math.h>
#include <stdlib.h>
static inline double cardal_objective_entrywise_inf(const compressed_sdp_problem_t *p) {
  double result = 0.0;
  const symmetric_low_rank_data_t *lr = p->low_rank_data;
  const sparse_vector_t *sp = p->objective_vector_sparse;
  for (int b = 0; b < p->n_blks; ++b) {
    int has_lr = 0;
    if (lr) for (int j = 0; j < lr->num_columns; ++j)
      if (lr->constraint_ind[j] < 0 && lr->cone_ind[j] == b) has_lr = 1;
    if (!has_lr) {
      if (sp) for (int k = 0; k < sp->len; ++k)
        if (sp->pos[k] >= p->blk_ptr[b] && sp->pos[k] < p->blk_ptr[b+1])
          result = fmax(result, fabs(sp->val[k]));
      continue;
    }
    int n = p->blk_dims[b];
    double *column = (double *)calloc((size_t)n, sizeof(double));
    if (!column) abort();
    for (int c = 0; c < n; ++c) {
      for (int r = 0; r < n; ++r) column[r] = 0.0;
      for (int j = 0; j < lr->num_columns; ++j) {
        if (lr->constraint_ind[j] >= 0 || lr->cone_ind[j] != b) continue;
        const double *u = lr->factor_values + lr->factor_ptr[j];
        for (int r = c; r < n; ++r) column[r] += lr->weights[j] * u[r] * u[c];
      }
      if (sp) for (int k = 0; k < sp->len; ++k) {
        long long offset = sp->pos[k] - p->blk_ptr[b];
        if (offset >= (long long)c*n && offset < (long long)(c+1)*n)
          column[offset % n] += sp->val[k];
      }
      for (int r = c; r < n; ++r) result = fmax(result, fabs(column[r]));
    }
    free(column);
  }
  for (int i = 0; i < p->lp_dim; ++i) result = fmax(result, fabs(p->lp_objective_vector[i]));
  for (int i = 0; i < p->free_dim; ++i) result = fmax(result, fabs(p->free_objective_vector[i]));
  return result;
}
