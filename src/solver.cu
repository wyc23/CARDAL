/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hongpei Li
 */

#include "preconditioner.h"
#include "objective_norm.h"
#include "sdp_op.h"
#include "sdp_types.h"
#include "solver.h"
#include "solver_state.h"
#include "utils.h"
#include <stdio.h>

#define ALM_INNER_SOLVER SOLVE_INNER_LBFGS

#include "outer_loop.cuh"
#ifndef USE_MPI
#include "face_lift.cuh"
#include "distance_metric.cuh"
#endif

static sdp_result_t *existing_solve(const compressed_sdp_problem_t *sdp_problem,
                       const cardal_parameters_t *params) {
  bool private_slacks=false,priced_slacks=false;
#ifndef USE_MPI
  auto solve_start=affine_projection::Clock::now(); int used=0;
  const double full_limit=params->termination_criteria.time_sec_limit;
  cardal_parameters_t remaining=*params;
  bool trace_tried=false;
  if(auto *result=trace_components::try_solve(sdp_problem,params,solve_start,used,trace_tried))return result;
  if (!trace_tried) if (auto *result = affine_projection::try_solve(sdp_problem, params,solve_start,used))
    return result;
  if(!used&&!trace_tried)if(auto *result=distance_metric::try_solve(sdp_problem,params,solve_start,private_slacks,priced_slacks))return result;
  if(used||trace_tried){
    double spent=std::chrono::duration<double>(affine_projection::Clock::now()-solve_start).count();
    auto &t=remaining.termination_criteria;
    if(t.time_sec_limit>0)t.time_sec_limit=fmax(.001,t.time_sec_limit-spent);
    if(t.iteration_limit>0)t.iteration_limit=std::max(1,t.iteration_limit-used);
    if(params->verbose>=1)printf("Affine phase %.6fs; ALM remaining %.6fs, %d outer iterations.\n",spent,t.time_sec_limit,t.iteration_limit);
    params=&remaining;
  }
#endif
  cardal_parameters_t sub_params = *params;
  g_log_verbose = params->verbose;

  print_cardal_banner();
  print_runtime_environment_section(2, /*is_distributed=*/0, 1, 1, 1, 1);
  if (params->instance_label != NULL) {
    print_subtitle("Input");
    print_kv_str("Source", params->instance_label);
  }
  print_parameters_section(&sub_params, 2);
  print_problem_statistics_section(sdp_problem, 2);
  print_subtitle("Optimization");

  rescale_info_t *rescale_info = rescale_problem(&sub_params, sdp_problem);
  const compressed_sdp_problem_t *solve_problem =
      rescale_info ? rescale_info->scaled_problem : sdp_problem;
  if (rescale_info && params->verbose > 2) {
    printf("  [rescale] tau_c (obj_rescale)  = %.6e\n",
           rescale_info->objective_vector_rescaling);
    printf("  [rescale] tau_b (rhs_rescale)  = %.6e\n",
           rescale_info->right_hand_side_rescaling);
    printf("  [rescale] ||C||_unscaled       = %.6e\n",
           rescale_info->unscaled_objective_vector_norm);
    printf("  [rescale] ||b||_unscaled       = %.6e\n",
           rescale_info->unscaled_right_hand_side_norm);
    printf("  [rescale] eps_machine          = %.3e\n", 2.220446e-16);
    printf("  [rescale] tau_c / eps_machine  = %.3e %s\n",
           rescale_info->objective_vector_rescaling / 2.220446e-16,
           (rescale_info->objective_vector_rescaling < 1e-12)
               ? "  <-- WARNING: near machine precision"
               : "");
  }

  int *max_rank_per_blk =
      (int *)safe_malloc(solve_problem->n_blks * sizeof(int));
  compute_per_block_max_rank(solve_problem, params->max_rank, max_rank_per_blk);
  if (params->initial_rank <= 0)
    sub_params.initial_rank =
        compute_initial_rank(solve_problem->num_constraints);
  if (params->initial_penalty_coef <= 0.0)
    sub_params.initial_penalty_coef = compute_initial_penalty_coef(solve_problem);

  cardal_sdp_solver_state_t *state = initialize_solver_state(
      solve_problem, &sub_params, max_rank_per_blk, rescale_info);

  clock_t start_time = clock();

  // Reporting uses original-coordinate, entrywise norms; adaptation retains
  // the legacy scaling fields. Never derive these norms from MPI partitions.
  double b_inf = 0.0;
  for (int i = 0; i < sdp_problem->num_constraints; ++i)
    b_inf = fmax(b_inf, fabs(sdp_problem->right_hand_side[i]));
  const double c_inf = cardal_objective_entrywise_inf(sdp_problem);
  run_alm_outer_loop(state, params, start_time, 1.0 + b_inf, 1.0 + c_inf,
                     sdp_problem, rescale_info,private_slacks,priced_slacks);

  clock_t end_time = clock();
  state->cumulative_time_sec = (double)(end_time - start_time) / CLOCKS_PER_SEC;

#ifndef USE_MPI
  if(used||trace_tried){state->cumulative_time_sec=std::chrono::duration<double>(affine_projection::Clock::now()-solve_start).count();
    if(full_limit>0 && state->cumulative_time_sec>=full_limit && state->termination_reason!=TERMINATION_REASON_USER_INTERRUPT)
      state->termination_reason=TERMINATION_REASON_TIME_LIMIT;}
#endif
  sdp_result_t *result = create_result_from_state(state, solve_problem);
  result->rescaling_time_sec =
      rescale_info ? rescale_info->rescaling_time_sec : 0.0;

  unscale_result(rescale_info, state, result);

  // ---------- Post-solve log ----------
  print_optimization_footer(result, params->summary_file_path, 1);

  free_solver_state(state);
  if (rescale_info)
    free_rescale_info(rescale_info);
  return result;
}
sdp_result_t *optimize(const compressed_sdp_problem_t *p,const cardal_parameters_t *params){
#ifndef USE_MPI
 using namespace integer_face;
 auto start=Clock::now();auto sec=[&](){return std::chrono::duration<double>(Clock::now()-start).count();};Reduced g;
 auto &t=params->termination_criteria;size_t avail=0,total=0;
 if(params->initial_rank<=0&&params->max_rank<=0&&p->n_blks==1&&cudaMemGetInfo(&avail,&total)==cudaSuccess&&
    avail>(512ULL<<20)+96ULL*p->blk_dims[0]*p->blk_dims[0]&&g.make(p)){
  if(params->verbose)printf("Certified zero-RHS face: %d -> %d, eliminated row %d. Accept only original metrics.\n",g.n,g.d,g.row+1);
  auto q=*params;q.verbose=0;q.summary_file_path=nullptr;if(t.time_sec_limit>0)q.termination_criteria.time_sec_limit=fmax(.001,t.time_sec_limit-sec());
  // F has an identity minor. Transport an absolute dual tolerance, not the
  // reduced relative tolerance; reserve half its budget for off-face coupling.
  double full_den=1,reduced_den=1;auto C=p->objective_vector_sparse;
  if(C)for(int k=0;k<C->len;k++)full_den=fmax(full_den,1+fabs(C->val[k]));
  for(double w:g.c)reduced_den=fmax(reduced_den,1+fabs(w));
  q.termination_criteria.eps_dual_relative=fmin(t.eps_dual_relative,.5*t.eps_dual_relative*full_den/reduced_den);
  Result r(existing_solve(&g.p,&q),dispose);g_log_verbose=params->verbose;
  if(!r)throw std::runtime_error("missing reduced checkpoint");
  Result z(lift(p,params,g,r.get(),start),dispose);
  bool pass=z->relative_primal_residual<=t.eps_primal_relative&&z->relative_dual_residual<=t.eps_dual_relative&&z->relative_objective_gap<=t.eps_optimal_relative;
  bool cancel=cardal_cancel_requested(),expired=t.time_sec_limit>0&&sec()>=t.time_sec_limit,cap=t.iteration_limit>0&&r->total_count>=t.iteration_limit;
  if(pass||cancel||expired||cap){z->termination_reason=cancel?TERMINATION_REASON_USER_INTERRUPT:(expired?TERMINATION_REASON_TIME_LIMIT:(pass?TERMINATION_REASON_OPTIMAL:TERMINATION_REASON_ITERATION_LIMIT));
   z->cumulative_time_sec=sec();if(params->verbose>=2)printf("%d 0 0 %.6f | %.12g %.12g | %.15e %.15e %.15e | original\n",z->total_count,z->cumulative_time_sec,z->primal_objective_value,z->dual_objective_value,z->relative_primal_residual,z->relative_dual_residual,z->relative_objective_gap);
   return z.release();}
  q=*params;if(t.time_sec_limit>0)q.termination_criteria.time_sec_limit=fmax(.001,t.time_sec_limit-sec());
  if(t.iteration_limit>0)q.termination_criteria.iteration_limit-=r->total_count;
  Result orig(existing_solve(p,&q),dispose);orig->total_count+=r->total_count;orig->cumulative_time_sec=sec();
  if(t.time_sec_limit>0&&sec()>=t.time_sec_limit&&orig->termination_reason!=TERMINATION_REASON_USER_INTERRUPT)orig->termination_reason=TERMINATION_REASON_TIME_LIMIT;
  return orig.release();}
#endif
 return existing_solve(p,params);
}
