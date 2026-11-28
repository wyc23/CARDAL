/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
// Single-cone Douglas--Rachford path. Decline if exact affine projection is unavailable.
// A disjoint, symmetric support gives diagonal A A*, hence an exact affine projection.
#include "solver.h"
#include "utils.h"
#include <cusolverDn.h>
#include <thrust/device_vector.h>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <thrust/transform_reduce.h>
#include <thrust/extrema.h>
#include <cstring>
extern "C" int cardal_cancel_requested(void);
namespace affine_projection {
using Clock=std::chrono::steady_clock; template<class T> using Vec=thrust::device_vector<T>;
template<class T>T* ptr(Vec<T>&v){return thrust::raw_pointer_cast(v.data());}
struct Layout {
 struct Group{int n,count,first,mat,eig;};
 int m,B,lp,P=0,E=0;std::vector<Group> groups;
 bool layout(const compressed_sdp_problem_t*p,int maxn,int maxentries){
  if(p->n_blks<1||p->free_dim||p->low_rank_data||p->blk_ptr[0]!=0)return false;
  m=p->num_constraints;B=p->n_blks;lp=p->lp_dim;
  for(int j=0;j<B;j++){int n=p->blk_dims[j];
   if(n<1||n>maxn||P+(long long)n*n+lp>maxentries)return false;
   if(groups.empty()||groups.back().n!=n)groups.push_back({n,0,j,P,E});
   groups.back().count++;P+=n*n;E+=n;}
  return m>0;
 }
};
struct Map:Layout{
 std::vector<int> owner,col;std::vector<double> weight,c,diag,x0;double sigma,denb=1,denc=1;
 bool make(const compressed_sdp_problem_t*p){
  if(!layout(p,1024,2000000))return false;
  if(m<1)return false;auto A=p->constraint_matrix;int N=P+lp;
  if(!A||A->num_nonzeros>N||m>A->num_nonzeros)return false;
  owner.assign(N,-1);weight.assign(N,0);diag.assign(m,0);col.resize(A->num_nonzeros);c.assign(N,0);x0.assign(N,0);
  for(int i=0;i<m;i++){
   for(int j=A->row_ptr[i];j<A->row_ptr[i+1];j++){
    long long k=p->col_mapping[A->col_ind[j]];if(k<0||k>=N||owner[k]!=-1)return false;
    owner[k]=i;col[j]=(int)k;weight[k]=A->val[j];diag[i]+=A->val[j]*A->val[j];
   }
   if(!(diag[i]>0)||!std::isfinite(diag[i])||!std::isfinite(p->right_hand_side[i]))return false;
   denb=std::max(denb,1+fabs(p->right_hand_side[i]));
  }
  if(auto C=p->objective_vector_sparse)for(int j=0;j<C->len;j++){
   long long k=C->pos[j];if(k<0||k>=N)return false;c[k]+=C->val[j];
  }
  for(int j=0;j<lp;j++)c[P+j]=p->lp_objective_vector[j];
  double xn=0,cn=0;
  int blk=0;for(int k=0;k<N;k++){
   while(blk<B&&k>=p->blk_ptr[blk+1])++blk;
   int t=k;if(blk<B){int n=p->blk_dims[blk],base=(int)p->blk_ptr[blk],j=k-base;t=base+(j%n)*n+j/n;}if(owner[k]!=owner[t]||weight[k]!=weight[t]||c[k]!=c[t])return false;
   if(owner[k]>=0)x0[k]=weight[k]*(p->right_hand_side[owner[k]]/diag[owner[k]]);
   xn+=x0[k]*x0[k];cn+=c[k]*c[k];denc=std::max(denc,1+fabs(c[k]));
  }
  if(!std::isfinite(xn)||!std::isfinite(cn))return false;
  sigma=xn>0&&cn>0?sqrt(xn)/sqrt(cn):1;return sigma>0&&std::isfinite(1/sigma);
 }
};
__global__ void factor(int N,int n,const double*w,double*u){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k<N)u[k]*=sqrt(fmax(0.,w[k/n]));
}
__global__ void reflect(int N,double sigma,const double*x,const double*z,const double*c,double*v){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k<N)v[k]=2*x[k]-z[k]-sigma*c[k];
}
// Compute b-A v, optionally divided by diag(A A*).
__global__ void affine_rows(const int*rp,const int*col,const double*val,const double*b,const double*diag,const double*v,double*out){
 int i=blockIdx.x,l=threadIdx.x;double sum=0;
 for(int j=rp[i]+l;j<rp[i+1];j+=blockDim.x)sum=fma(val[j],v[col[j]],sum);
 __shared__ double s[128];s[l]=sum;__syncthreads();
 for(int t=64;t;t/=2){if(l<t)s[l]+=s[l+t];__syncthreads();}
 if(!l)out[i]=(b[i]-s[0])/(diag?diag[i]:1.);
}
__global__ void update(int N,const int*o,const double*h,const double*a,const double*v,const double*x,double*z,const double*c,double sigma,double*slack){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k<N){double t=o[k]<0?0.:h[k]*a[o[k]];
 z[k]+=(v[k]+t)-x[k];if(slack)slack[k]=c[k]-t/sigma;}
}
void check_eig(cusolverStatus_t status){if(status!=CUSOLVER_STATUS_SUCCESS)throw std::runtime_error("cuSOLVER projection error");}
struct AuditMin {__host__ __device__ double operator()(double x) const{return isfinite(x)?x:-INFINITY;}};
__global__ void pospart(int n,const double*z,double*x){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]=isfinite(z[i])?fmax(0.,z[i]):NAN;}
struct Handles{
 cublasHandle_t b;cusolverDnHandle_t s;syevjInfo_t jac;
 Handles(){CUBLAS_CHECK(cublasCreate(&b));check_eig(cusolverDnCreate(&s));check_eig(cusolverDnCreateSyevjInfo(&jac));}
 ~Handles(){cusolverDnDestroySyevjInfo(jac);cusolverDnDestroy(s);cublasDestroy(b);}
};
struct Ops {
 const Layout &g;Handles h;Vec<int> info;Vec<double> work;std::vector<int> checks;std::vector<char> batched;
 template<class Mode> void apply(Mode mode,Vec<double>&mat,Vec<double>&ev,bool query,int &limit){
  int gi=0;for(auto h0:g.groups){int n=h0.n,B0=h0.count;double* M=ptr(mat)+h0.mat,*W=ptr(ev)+h0.eig;int *I=ptr(info)+h0.first,need=0;
   bool batch=batched[gi++];
   if(query){
    if(batch)check_eig(cusolverDnDsyevjBatched_bufferSize(h.s,mode,CUBLAS_FILL_MODE_LOWER,n,M,n,W,&need,h.jac,B0));
    else check_eig(cusolverDnDsyevd_bufferSize(h.s,mode,CUBLAS_FILL_MODE_LOWER,n,M,n,W,&need));limit=std::max(limit,need);
   }else if(batch)check_eig(cusolverDnDsyevjBatched(h.s,mode,CUBLAS_FILL_MODE_LOWER,n,M,n,W,ptr(work),work.size(),I,h.jac,B0));
   else for(int j=0;j<B0;j++)check_eig(cusolverDnDsyevd(h.s,mode,CUBLAS_FILL_MODE_LOWER,n,M+j*n*n,n,W+j*n,ptr(work),work.size(),I+j));
  }

 }
 Ops(const Layout&g,Vec<double>&mat,Vec<double>&ev):g(g),info(g.B),checks(g.B){
  // Query both native modes once: support for larger strided batches varies
  // between cuSOLVER runtimes. Retain the per-matrix path on unsupported sizes.
  for(auto b:g.groups){bool use=b.count>1&&b.n<=32;
   if(!use&&b.count>1&&b.n<=100){int sz=0;use=true;for(auto mode:{CUSOLVER_EIG_MODE_VECTOR,CUSOLVER_EIG_MODE_NOVECTOR})
    if(cusolverDnDsyevjBatched_bufferSize(h.s,mode,CUBLAS_FILL_MODE_LOWER,b.n,ptr(mat)+b.mat,b.n,ptr(ev)+b.eig,&sz,h.jac,b.count)!=CUSOLVER_STATUS_SUCCESS){use=false;break;}}
   batched.push_back(use);}
  int cap=0;apply(CUSOLVER_EIG_MODE_VECTOR,mat,ev,true,cap);apply(CUSOLVER_EIG_MODE_NOVECTOR,mat,ev,true,cap);work.resize(cap);}
 void eig(cusolverEigMode_t mode,Vec<double>&mat,Vec<double>&ev){int unused=0;apply(mode,mat,ev,false,unused);
  thrust::copy(info.begin(),info.end(),checks.begin());for(int e:checks)if(e)throw std::runtime_error("PSD projection failed");}
 void positive(Vec<double>&u,Vec<double>&w,Vec<double>&x){
  const double one=1,zero=0;eig(CUSOLVER_EIG_MODE_VECTOR,u,w);
  for(auto b:g.groups){int n=b.n,L=b.count*n*n;double *U=ptr(u)+b.mat;
   factor<<<(L+127)/128,128>>>(L,n,ptr(w)+b.eig,U);
   CUBLAS_CHECK(cublasDgemmStridedBatched(h.b,CUBLAS_OP_N,CUBLAS_OP_T,n,n,n,&one,U,n,n*n,U,n,n*n,&zero,ptr(x)+b.mat,n,n*n,b.count));}
  if(g.lp)pospart<<<(g.lp+127)/128,128>>>(g.lp,ptr(u)+g.P,ptr(x)+g.P);
 }
};
static sdp_result_t* export_shadow(sdp_result_t r,const compressed_sdp_problem_t*p,const Layout&g,Vec<double>&u,Vec<double>&w,Vec<double>&x,Vec<double>&dual,double dual_scale){
 int P=g.P,m=g.m,B=g.B;
   std::vector<double> ev(g.E),fac(P);thrust::copy(w.begin(),w.end(),ev.begin());thrust::copy(u.begin(),u.begin()+P,fac.begin());
   r.rank_list=(int*)safe_malloc(B*sizeof(int));
   for(int j=0,e=0;j<B;j++){int n=p->blk_dims[j];auto lo=ev.begin()+e;e+=n;int rank=std::max(1,(int)(lo+n-std::upper_bound(lo,lo+n,0.)));r.rank_list[j]=rank;r.rank+=rank;r.psd_factor_length+=n*rank;}
   r.lp_dim=g.lp;r.lp_solution_offset=r.psd_factor_length;r.low_rank_solution_length=r.free_solution_offset=r.psd_factor_length+g.lp;
   r.low_rank_primal_solution=(double*)safe_malloc(r.low_rank_solution_length*sizeof(double));int pos=0;
   for(int j=0;j<B;j++){int count=p->blk_dims[j]*r.rank_list[j];memcpy(r.low_rank_primal_solution+pos,fac.data()+p->blk_ptr[j+1]-count,count*sizeof(double));pos+=count;}
   if(g.lp)thrust::copy(x.begin()+P,x.end(),r.low_rank_primal_solution+pos);
   r.dual_solution=(double*)safe_malloc(m*sizeof(double));thrust::copy(dual.begin(),dual.end(),r.dual_solution);for(int i=0;i<m;i++)r.dual_solution[i]/=dual_scale;
   auto out=(sdp_result_t*)safe_malloc(sizeof(sdp_result_t));*out=r;return out;
}
sdp_result_t* solve(const compressed_sdp_problem_t*p,const cardal_parameters_t*q,const Map&g,Clock::time_point start,int &used,bool (*request_checkpoint)(const sdp_result_t&,const termination_criteria_t&,int)=nullptr){
 const auto&t=q->termination_criteria;int m=g.m,B=g.B,P=g.P,N=P+g.lp,gr=(N+127)/128;auto A=p->constraint_matrix;
 Vec<int> o=g.owner,col=g.col,rp(A->row_ptr,A->row_ptr+m+1);
 Vec<double> weight=g.weight,c=g.c,z=g.x0,diag=g.diag,b(p->right_hand_side,p->right_hand_side+m),
 val(A->val,A->val+A->num_nonzeros),a(m),res(m),u(N),x(N),v(N),s(N),w(g.E),ws(g.E);
 Ops op(g,u,w);auto &h=op.h;
 auto seconds=[&](){return std::chrono::duration<double>(Clock::now()-start).count();};
 double one=1,zero=0;
 sdp_result_t r{};r.n_cones=B;r.num_constraints=m;r.num_variables=p->n_active_vars;r.num_nonzeros=A->num_nonzeros;
 double best=INFINITY,last=INFINITY;long long next=10;unsigned slow=0;
 for(int k=1;;++k){
  u=z;op.positive(u,w,x);
  reflect<<<gr,128>>>(N,g.sigma,ptr(x),ptr(z),ptr(c),ptr(v));
  affine_rows<<<m,128>>>(ptr(rp),ptr(col),ptr(val),ptr(b),ptr(diag),ptr(v),ptr(a));
  bool limit=t.time_sec_limit>0&&seconds()>=t.time_sec_limit;bool cap=t.iteration_limit>0&&k>=t.iteration_limit;bool cancel=cardal_cancel_requested();
  bool report=k==1||k%10==0||limit||cap||cancel;
  update<<<gr,128>>>(N,ptr(o),ptr(weight),ptr(a),ptr(v),ptr(x),ptr(z),ptr(c),g.sigma,report?ptr(s):nullptr);CUDA_CHECK(cudaGetLastError());
  if(!report)continue;
  affine_rows<<<m,128>>>(ptr(rp),ptr(col),ptr(val),ptr(b),nullptr,ptr(x),ptr(res));
  CUBLAS_CHECK(cublasDnrm2(h.b,m,ptr(res),1,&r.absolute_primal_residual));op.eig(CUSOLVER_EIG_MODE_NOVECTOR,s,ws);
  double emin=thrust::transform_reduce(ws.begin(),ws.end(),AuditMin{},(double)INFINITY,thrust::minimum<double>());
  if(g.lp)emin=std::min(emin,thrust::transform_reduce(s.begin()+P,s.end(),AuditMin{},(double)INFINITY,thrust::minimum<double>()));if(!std::isfinite(emin))throw std::runtime_error("nonfinite slack spectrum");
  r.absolute_dual_residual=fmax(0.,-emin);r.relative_dual_residual=r.absolute_dual_residual/g.denc;r.relative_primal_residual=r.absolute_primal_residual/g.denb;
  CUBLAS_CHECK(cublasDdot(h.b,N,ptr(c),1,ptr(x),1,&r.primal_objective_value));CUBLAS_CHECK(cublasDdot(h.b,m,ptr(b),1,ptr(a),1,&r.dual_objective_value));r.dual_objective_value/=g.sigma;
  r.objective_gap=fabs(r.primal_objective_value-r.dual_objective_value);r.relative_objective_gap=r.objective_gap/(1+fabs(r.primal_objective_value)+fabs(r.dual_objective_value));
  r.total_count=k;r.cumulative_time_sec=seconds(); bool ok=r.relative_primal_residual<=t.eps_primal_relative&&r.relative_dual_residual<=t.eps_dual_relative&&r.relative_objective_gap<=t.eps_optimal_relative;
  if(q->verbose>=2)printf("%d 0 0 %.5f | %.12g %.12g | %.15e %.15e %.15e | affine\n",k,r.cumulative_time_sec,r.primal_objective_value,r.dual_objective_value,r.relative_primal_residual,r.relative_dual_residual,r.relative_objective_gap);
  if(!ok&&request_checkpoint&&request_checkpoint(r,t,B))cap=true; // Checkpoint only; never turns a reduced metric into OPTIMAL.
  // At dyadic work checkpoints, give the incumbent solver the remaining
  // budget after two consecutive failures to halve the best verified error.
  best=std::min(best,std::max({r.relative_primal_residual/t.eps_primal_relative,
          r.relative_dual_residual/t.eps_dual_relative,r.relative_objective_gap/t.eps_optimal_relative}));
  if(k==next){slow=best>last/2?slow+1:0;last=best;next*=2;}
  // Give a cheap projection a small share of a finite time budget before abandoning it.
  if((t.time_sec_limit<=0 || seconds()>=0.01*t.time_sec_limit) && slow>=2&&!ok&&!cap&&!cancel&&!(t.time_sec_limit>0&&seconds()>=t.time_sec_limit)){
    used=k;if(q->verbose>=1)printf("Affine projection: progress safeguard after %d iterations; switching to ALM.\n",k);
    return nullptr;}
  if(cancel||ok||cap||limit){
   r.termination_reason=cancel?TERMINATION_REASON_USER_INTERRUPT:((t.time_sec_limit>0&&r.cumulative_time_sec>=t.time_sec_limit)?TERMINATION_REASON_TIME_LIMIT:(ok?TERMINATION_REASON_OPTIMAL:TERMINATION_REASON_ITERATION_LIMIT));
   return export_shadow(r,p,g,u,w,x,a,-g.sigma);
  }
 }
}
static sdp_result_t* try_solve(const compressed_sdp_problem_t*p,const cardal_parameters_t*q,Clock::time_point start,int &used){
 Map g;
 if(q->initial_rank>0||q->max_rank>0||!g.make(p))return nullptr;
 if(q->verbose>=1)printf("Affine projection: disjoint symmetric rows, batched PSD and LP, original coordinates.\n");
 return solve(p,q,g,start,used);
}
} // namespace affine_projection
