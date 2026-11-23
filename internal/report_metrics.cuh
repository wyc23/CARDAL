/* SPDX-License-Identifier: Apache-2.0 */
#ifndef CARDAL_REPORT_METRICS_CUH
#define CARDAL_REPORT_METRICS_CUH
#include <cusolverDn.h>
#include <vector>
#include "report_primal_gpu.cuh"

// Read-only numerical audit: no eigenvectors, rank updates, or dual repair.
static __global__ void report_identity(double *a, const double *d, int n) {
  size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(k<(size_t)n*n) a[k]=(k%n==k/n)?(d?d[k%n]:1.0):0.0;
}
static __global__ void report_scale_rows(double *a,const double *d,int n) {
  size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(k<(size_t)n*n) a[k]*=d[k%n];
}
static inline bool report_min_eigenvalue(cardal_sdp_solver_state_t *s,int b,double *out) {
  auto *blk=s->block_low_rank_state[b];
  int n=blk->dim, work_size=0, info=-1;
  size_t count=(size_t)n*n, buffer_size=0;
  double *id=NULL,*a=NULL,*w=NULL,*work=NULL;
  int *dev_info=NULL;
  void *buffer=NULL;
  cusparseDnMatDescr_t mi=NULL,ma=NULL;
  cusolverDnHandle_t solver=NULL;
  double alpha=1.0,beta=0.0;
  bool ok=false;
  std::vector<double> eigenvalues(n);
#define REPORT_TRY(call) do { if((call)!=0) goto cleanup; } while(0)
  REPORT_TRY(cudaMalloc(&id,count*sizeof(double)));
  REPORT_TRY(cudaMalloc(&a,count*sizeof(double)));
  report_identity<<<(count+255)/256,256>>>(id,blk->psd_cone_rescaling,n);
  REPORT_TRY(cudaGetLastError());
  REPORT_TRY(cusparseCreateDnMat(&mi,n,n,n,id,CUDA_R_64F,CUSPARSE_ORDER_COL));
  REPORT_TRY(cusparseCreateDnMat(&ma,n,n,n,a,CUDA_R_64F,CUSPARSE_ORDER_COL));
  if(blk->matSpS) {
    REPORT_TRY(cusparseSpMM_bufferSize(s->sparse_handle,CUSPARSE_OPERATION_NON_TRANSPOSE,
      CUSPARSE_OPERATION_NON_TRANSPOSE,&alpha,blk->matSpS,mi,&beta,ma,
      CUDA_R_64F,CUSPARSE_SPMM_CSR_ALG3,&buffer_size));
    if(buffer_size) REPORT_TRY(cudaMalloc(&buffer,buffer_size));
    REPORT_TRY(cusparseSpMM(s->sparse_handle,CUSPARSE_OPERATION_NON_TRANSPOSE,
      CUSPARSE_OPERATION_NON_TRANSPOSE,&alpha,blk->matSpS,mi,&beta,ma,
      CUDA_R_64F,CUSPARSE_SPMM_CSR_ALG3,buffer));
  } else REPORT_TRY(cudaMemset(a,0,count*sizeof(double)));
  low_rank_add_operator_times_matrix(s,blk,s->q1,1,id,n,1.0,a);
  if(blk->psd_cone_rescaling)
    report_scale_rows<<<(count+255)/256,256>>>(a,blk->psd_cone_rescaling,n);
  REPORT_TRY(cudaGetLastError());
  REPORT_TRY(cusolverDnCreate(&solver));
  REPORT_TRY(cudaMalloc(&w,n*sizeof(double)));
  REPORT_TRY(cudaMalloc(&dev_info,sizeof(int)));
  REPORT_TRY(cusolverDnDsyevd_bufferSize(solver,CUSOLVER_EIG_MODE_NOVECTOR,
    CUBLAS_FILL_MODE_LOWER,n,a,n,w,&work_size));
  REPORT_TRY(cudaMalloc(&work,(size_t)work_size*sizeof(double)));
  REPORT_TRY(cusolverDnDsyevd(solver,CUSOLVER_EIG_MODE_NOVECTOR,
    CUBLAS_FILL_MODE_LOWER,n,a,n,w,work,work_size,dev_info));
  REPORT_TRY(cudaMemcpy(&info,dev_info,sizeof(int),cudaMemcpyDeviceToHost));
  if(info!=0) goto cleanup;
  REPORT_TRY(cudaMemcpy(eigenvalues.data(),w,n*sizeof(double),cudaMemcpyDeviceToHost));
  for(double v:eigenvalues) if(!isfinite(v)) goto cleanup;
  *out=eigenvalues[0]/(s->objective_vector_rescaling>0?s->objective_vector_rescaling:1.0);
  ok=isfinite(*out);
cleanup:
  if(mi) cusparseDestroyDnMat(mi);
  if(ma) cusparseDestroyDnMat(ma);
  if(solver) cusolverDnDestroy(solver);
  cudaFree(buffer); cudaFree(work); cudaFree(w); cudaFree(dev_info); cudaFree(a); cudaFree(id);
#undef REPORT_TRY
  return ok;
}
static inline bool report_vector_violation(const double *d,int n,bool free_variable,double *v) {
  std::vector<double> h(n);
  if(cudaMemcpy(h.data(),d,n*sizeof(double),cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
  for(double x:h) { if(!isfinite(x)) return false; *v=fmax(*v,free_variable?fabs(x):-x); }
  return true;
}
static inline void refresh_report_metrics(cardal_sdp_solver_state_t *s, double denom_b, double denom_c,
    const compressed_sdp_problem_t *original, const rescale_info_t *scale, cardal_report::Workspace &work) {
  cudaStream_t bs,ss;
  cublasPointerMode_t pm;
  CUDA_CHECK(cudaDeviceSynchronize());
  CUBLAS_CHECK(cublasGetStream(s->blas_handle,&bs));
  CUSPARSE_CHECK(cusparseGetStream(s->sparse_handle,&ss));
  CUBLAS_CHECK(cublasGetPointerMode(s->blas_handle,&pm));
  CUBLAS_CHECK(cublasSetStream(s->blas_handle,0));
  CUSPARSE_CHECK(cusparseSetStream(s->sparse_handle,0));
  CUBLAS_CHECK(cublasSetPointerMode(s->blas_handle,CUBLAS_POINTER_MODE_HOST));
  COMPUTE_PRIMAL_RESIDUAL(s);
  if (!work.norm) {
    work.norm=work.norm_storage.buf<double>(1);
    CUDA_CHECK(cudaMemset(work.norm,0,sizeof(double)));
  }
  CUBLAS_CHECK(cublasSetPointerMode(s->blas_handle,CUBLAS_POINTER_MODE_DEVICE));
  cardal_report::gpu_norm(work,work.norm,s,original,scale,denom_b);
  CUDA_CHECK(cudaMemcpy(&s->absolute_primal_residual,work.norm,sizeof(double),cudaMemcpyDeviceToHost));
  CUBLAS_CHECK(cublasSetPointerMode(s->blas_handle,CUBLAS_POINTER_MODE_HOST));
  s->relative_primal_residual=s->absolute_primal_residual/denom_b;
  // Objective evaluation uses the sparse slack workspace: rebuild S afterwards.
  COMPUTE_OBJECTIVE_GAP(s);
  update_dual_slack_S(s);
  CUDA_CHECK(cudaDeviceSynchronize());
  double violation=0.0;
  bool ok=isfinite(s->relative_primal_residual)&&isfinite(s->relative_objective_gap);
  for(int b=0;b<s->n_blks;b++) {
    double minimum = NAN;
    if(!report_min_eigenvalue(s,b,&minimum)) { ok=false; break; }
    violation=fmax(violation,-minimum);
  }
  if(s->lp_dim>0) {
    COMPUTE_LP_MIN_SLACK(s);
    ok=report_vector_violation(s->lp_slack_buffer,s->lp_dim,false,&violation)&&ok;
  }
  if(s->free_dim>0) {
    COMPUTE_FREE_STATIONARITY(s);
    ok=report_vector_violation(s->free_stationarity_buffer,s->free_dim,true,&violation)&&ok;
  }
  s->absolute_dual_residual=ok?violation:INFINITY;
  s->relative_dual_residual=s->absolute_dual_residual/denom_c;
  s->dual_residual_evaluated=ok&&isfinite(s->relative_dual_residual);
  if(!s->dual_residual_evaluated) s->relative_dual_residual=INFINITY;
  CUBLAS_CHECK(cublasSetPointerMode(s->blas_handle,pm));
  CUBLAS_CHECK(cublasSetStream(s->blas_handle,bs));
  CUSPARSE_CHECK(cusparseSetStream(s->sparse_handle,ss));
}
#endif
