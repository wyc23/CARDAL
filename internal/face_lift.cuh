/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include "integer_face.hpp"
#include "trace_components.cuh"
namespace integer_face {
using namespace affine_projection;
using trace_components::Result;
using trace_components::dispose;
static __global__ void axrow(int m,const int*rp,const int*ci,const double*a,const double*y,int exposed,double*sl){
 int r=blockIdx.x;if(r!=exposed)for(int k=rp[r]+threadIdx.x;k<rp[r+1];k+=blockDim.x)atomicAdd(sl+ci[k],a[k]*y[r]);}
static __global__ void shift(int count,int start,const int*col,const double*v,double t,double*M){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count){int j=start+i;M[col[j]]=fma(t,v[j],M[col[j]]);}}
static __global__ void objective(int k,const long long*ix,const double*c,const double*X,double*terms,double*S){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<k){terms[j]=c[j]*X[ix[j]];S[ix[j]]=c[j];}}
static sdp_result_t* lift(const compressed_sdp_problem_t*p,const cardal_parameters_t*q,Reduced&g,sdp_result_t*r,Clock::time_point start){
 const auto &tc=q->termination_criteria;auto sec=[&](){return std::chrono::duration<double>(Clock::now()-start).count();};
 auto A=p->constraint_matrix;auto C=p->objective_vector_sparse;int n=g.n,m=p->num_constraints,K=*r->rank_list;
 if(K<1||1LL*n*K>INT_MAX)throw std::runtime_error("invalid reduced factor shape");
 std::vector<double>U(n*K),y(m);for(int i=0;i<n;i++)for(auto [j,w]:g.F[i])for(int k=0;k<K;k++)U[i+n*k]=fma(w,r->low_rank_primal_solution[j+g.d*k],U[i+n*k]);
 for(int i=0,j=0;i<m;i++)if(i!=g.row)y[i]=r->dual_solution[j++];
 std::vector<int>cols(A->num_nonzeros);for(int k=0;k<A->num_nonzeros;k++)cols[k]=p->col_mapping[A->col_ind[k]];
 Vec<int> rp(A->row_ptr,A->row_ptr+m+1),ci=cols;Vec<double> V=U,Y=y,X(n*n),S(n*n,0.),Z(n*n),e(n),rr(m),a(A->val,A->val+A->num_nonzeros),b(p->right_hand_side,p->right_hand_side+m);
 Layout grid;grid.B=1;grid.P=n*n;grid.E=n;grid.groups.push_back({n,1,0,0,0});Ops op(grid,Z,e);
 double one=1,zero=0,pr,po=0,dot,db=1,dc=1;
 CUBLAS_CHECK(cublasDgemm(op.h.b,CUBLAS_OP_N,CUBLAS_OP_T,n,n,K,&one,ptr(V),n,ptr(V),n,&zero,ptr(X),n));
 affine_rows<<<m,128>>>(ptr(rp),ptr(ci),ptr(a),ptr(b),nullptr,ptr(X),ptr(rr));CUBLAS_CHECK(cublasDnrm2(op.h.b,m,ptr(rr),1,&pr));CUBLAS_CHECK(cublasDdot(op.h.b,m,ptr(b),1,ptr(Y),1,&dot));
 for(int i=0;i<m;i++)db=fmax(db,1+fabs(p->right_hand_side[i]));
 if(C&&C->len){Vec<long long>ix(C->pos,C->pos+C->len);Vec<double>v(C->val,C->val+C->len),terms(C->len);for(int i=0;i<C->len;i++)dc=fmax(dc,1+fabs(C->val[i]));
  objective<<<(C->len+127)/128,128>>>(C->len,ptr(ix),ptr(v),ptr(X),ptr(terms),ptr(S));po=thrust::reduce(terms.begin(),terms.end(),0.);}
 axrow<<<m,128>>>(m,ptr(rp),ptr(ci),ptr(a),ptr(Y),g.row,ptr(S));
 double dual=INFINITY,alpha=0,best=INFINITY,best_y=0;int k0=A->row_ptr[g.row],nz=A->row_ptr[g.row+1]-k0;
 // An arbitrarily large exposing multiplier amplifies eigensolver backward
 // error. Bound the added matrix norm relative to the original objective scale.
 std::vector<double>wrow(n,0.);for(int j=k0;j<k0+nz;j++)wrow[cols[j]%n]+=fabs(A->val[j]);
 double wn=*std::max_element(wrow.begin(),wrow.end());
 for(int j=0;j<36;j++){if(alpha*wn>dc/sqrt(2.2204460492503131e-16))break;Z=S;shift<<<(nz+127)/128,128>>>(nz,k0,ptr(ci),ptr(a),alpha*g.sign,ptr(Z));op.eig(CUSOLVER_EIG_MODE_NOVECTOR,Z,e);
  double mn=thrust::transform_reduce(e.begin(),e.end(),AuditMin{},(double)INFINITY,thrust::minimum<double>());
  if(!std::isfinite(mn))throw std::runtime_error("nonfinite face lift");dual=fmax(0.,-mn);if(dual<best){best=dual;best_y=alpha*g.sign;}
  if(dual/dc<=tc.eps_dual_relative||cardal_cancel_requested()||(tc.time_sec_limit>0&&sec()>=tc.time_sec_limit))break;
  alpha=alpha?alpha*2:1;}
 if(!std::isfinite(pr+po+dot+best))throw std::runtime_error("nonfinite original metric");
 y[g.row]=best_y;Result z((sdp_result_t*)safe_malloc(sizeof(sdp_result_t)),dispose);*z={};z->n_cones=1;z->rank=K;z->rank_list=(int*)safe_malloc(sizeof(int));*z->rank_list=K;
 z->num_constraints=m;z->num_variables=p->n_active_vars;z->num_nonzeros=A->num_nonzeros;z->psd_factor_length=z->low_rank_solution_length=z->lp_solution_offset=z->free_solution_offset=n*K;
 z->low_rank_primal_solution=(double*)safe_malloc(U.size()*sizeof(double));memcpy(z->low_rank_primal_solution,U.data(),U.size()*sizeof(double));z->dual_solution=(double*)safe_malloc(m*sizeof(double));memcpy(z->dual_solution,y.data(),m*sizeof(double));
 z->relative_primal_residual=(z->absolute_primal_residual=pr)/db;z->relative_dual_residual=(z->absolute_dual_residual=best)/dc;z->primal_objective_value=po;z->dual_objective_value=-dot;z->relative_objective_gap=(z->objective_gap=fabs(po+dot))/(1+fabs(po)+fabs(dot));
 z->cumulative_time_sec=sec();z->total_count=r->total_count;z->total_inner_count=r->total_inner_count;return z.release();}
}
