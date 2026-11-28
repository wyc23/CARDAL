/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include "affine_projection.cuh"
#include <numeric>
#include <memory>
namespace trace_components {
using namespace affine_projection;
struct Reduced {
 int n,m,tr=-1;std::vector<int> group,loc,size,er,ec,rows,cols;std::vector<long long> offset,map,obj;
 std::vector<double> val,rhs,c;compressed_sdp_problem_t p{};sparse_csr_matrix_t A{};sparse_vector_t C{};
 bool make(const compressed_sdp_problem_t*s){
  if(s->n_blks!=1||s->free_dim||s->lp_dim||s->low_rank_data)return false;
  n=s->blk_dims[0];m=s->num_constraints;auto O=s->objective_vector_sparse;auto F=s->constraint_matrix;
  if(!O||n<2||1LL*n*n!=O->len||!F||F->num_nonzeros!=n+2LL*(m-1))return false;
  size_t avail=0,total=0; if(cudaMemGetInfo(&avail,&total)!=cudaSuccess || avail < (512ULL<<20)+128ULL*n*n+48ULL*F->num_nonzeros)return false;
  std::vector<char> seen(O->len);for(int i=0;i<O->len;i++){auto j=O->pos[i];if(j<0||j>=O->len||seen[j]||O->val[i]!=-1)return false;seen[j]=1;}
  std::vector<int> par(n),trace(n);std::iota(par.begin(),par.end(),0);auto root=[&](int k){while(par[k]!=k){par[k]=par[par[k]];k=par[k];}return k;};
  er.resize(m);ec.resize(m);std::vector<double> w(m);
  for(int i=0;i<m;i++){int k=F->row_ptr[i],end=F->row_ptr[i+1];auto idx=[&](int t){return s->col_mapping[F->col_ind[t]];};
   if(s->right_hand_side[i]!=0){if(tr!=-1||s->right_hand_side[i]!=1||end-k!=n)return false;tr=i;
    for(;k<end;k++){auto j=idx(k);if(j<0||j>=O->len||j%n!=j/n||trace[j%n]++||F->val[k]!=1)return false;}continue;}
   if(end-k!=2)return false;auto a=idx(k),b=idx(k+1);if(a<0||a>=O->len||a/n==a%n||b!=(a%n)*n+a/n||!std::isfinite(F->val[k])||F->val[k]==0||F->val[k]!=F->val[k+1])return false;
   er[i]=a%n;ec[i]=a/n;w[i]=F->val[k];par[root(er[i])]=root(ec[i]);
  }
  if(tr<0)return false;group.resize(n);loc.resize(n);std::vector<int> id(n,-1);
  for(int i=0;i<n;i++){int &g=id[root(i)];if(g<0){g=size.size();size.push_back(0);}group[i]=g;loc[i]=size[g]++;}
  int L=size.size();if(L==1)return false;offset.push_back(0);for(int h:size)offset.push_back(offset.back()+1LL*h*h);
  if(*std::max_element(size.begin(),size.end())>1024||offset.back()>2000000)return false;
  rows.push_back(0);auto add=[&](int j,double v){cols.push_back(j);val.push_back(v);};
  for(int k=0;k<L;k++){for(int j=0;j<size[k];j++)add(offset[k]+j*(size[k]+1),1);rows.push_back(cols.size());rhs.push_back(1);}
  for(int i=0;i<m;i++)if(i!=tr){int k=group[er[i]],h=size[k],a=loc[er[i]],b=loc[ec[i]];add(offset[k]+a+b*h,w[i]);add(offset[k]+b+a*h,w[i]);rows.push_back(cols.size());rhs.push_back(0);}
  map.resize(offset.back());std::iota(map.begin(),map.end(),0LL);obj=map;c.assign(map.size(),-1);
  A={rows.data(),cols.data(),val.data(),(int)rhs.size(),(int)map.size(),(int)cols.size()};C={obj.data(),c.data(),(int)c.size()};
  p.num_constraints=rhs.size();p.n_blks=L;p.n_active_vars=p.total_n_orig=map.size();p.blk_ptr=offset.data();p.blk_dims=size.data();p.col_mapping=map.data();p.right_hand_side=rhs.data();p.constraint_matrix=&A;p.objective_vector_sparse=&C;return true;
 }
};
void dispose(sdp_result_t*r){if(r){free(r->low_rank_primal_solution);free(r->dual_solution);free(r->rank_list);free(r);}}
using Result=std::unique_ptr<sdp_result_t,decltype(&dispose)>;
sdp_result_t* lift_check(const compressed_sdp_problem_t*s,Reduced&g,const sdp_result_t*r){
 const int n=g.n,m=g.m,L=g.size.size(),K=*std::max_element(r->rank_list,r->rank_list+L);
 // Align coefficient-weighted factor sums so the dense cross-component objective is preserved.
 std::vector<double> U(n*K),a(L),t(L),y(m),sl(n*n,-1);const double *src=r->low_rank_primal_solution;
 std::vector<std::vector<int>> vertices(L);for(int i=0;i<n;i++)vertices[g.group[i]].push_back(i);
 for(int k=0;k<L;k++){int h=g.size[k],rank=r->rank_list[k];double mass=0;std::vector<double> q(rank);
  for(int j=0;j<rank;j++)for(int i=0;i<h;i++){double v=src[j*h+i];mass+=v*v;q[j]+=v;}
  double qn=sqrt(std::inner_product(q.begin(),q.end(),q.begin(),0.));if(!(mass>0&&std::isfinite(mass)))return nullptr;
  a[k]=qn*qn/mass;double sign=q[0]>=0?1.:-1.,den=1;
  if(qn>0){for(double &v:q)v/=qn;q[0]+=sign;den=std::inner_product(q.begin(),q.end(),q.begin(),0.);}
  for(int i=0;i<h;i++){double dot=0;for(int j=0;j<rank;j++)dot+=src[j*h+i]*q[j];
   for(int j=0;j<rank;j++)U[vertices[k][i]+j*n]=(src[j*h+i]-(qn>0?2*dot*q[j]/den:0))*(j==0&&qn>0?-sign:1.)/sqrt(mass);}
  src+=h*rank;t[k]=r->dual_solution[k]+r->absolute_dual_residual;if(!(t[k]>0&&std::isfinite(t[k])))return nullptr;
 }
 // Weighted Cauchy-Schwarz lifts local dual certificates to the full matrix; recheck it anyway.
 double asum=std::accumulate(a.begin(),a.end(),0.),T=std::accumulate(t.begin(),t.end(),0.);if(!(asum>0&&std::isfinite(asum)))return nullptr;
 for(int i=0;i<n;i++){double mul=sqrt(a[g.group[i]]/asum);for(int j=0;j<K;j++)U[i+n*j]*=mul;}
 auto F=s->constraint_matrix;y[g.tr]=T;for(int i=0,k=L;i<m;i++)if(i!=g.tr)y[i]=r->dual_solution[k++]*T/t[g.group[g.er[i]]];
 std::vector<int> ci(F->num_nonzeros);for(int i=0;i<m;i++)for(int j=F->row_ptr[i];j<F->row_ptr[i+1];j++){ci[j]=s->col_mapping[F->col_ind[j]];sl[ci[j]]+=y[i]*F->val[j];}
 Layout full;full.B=1;full.m=m;full.P=n*n;full.E=n;full.lp=0;full.groups.push_back({n,1,0,0,0});
 Vec<double> S=sl,e(n),V=U,X(n*n),rr(m),b(s->right_hand_side,s->right_hand_side+m),v(F->val,F->val+F->num_nonzeros),ones(n,1.),sum(K);
 Vec<int> rp(F->row_ptr,F->row_ptr+m+1),col=ci;Ops op(full,S,e);double one=1,zero=0,pr,po;
 CUBLAS_CHECK(cublasDgemm(op.h.b,CUBLAS_OP_N,CUBLAS_OP_T,n,n,K,&one,ptr(V),n,ptr(V),n,&zero,ptr(X),n));
 affine_rows<<<m,128>>>(ptr(rp),ptr(col),ptr(v),ptr(b),nullptr,ptr(X),ptr(rr));CUBLAS_CHECK(cublasDnrm2(op.h.b,m,ptr(rr),1,&pr));
 CUBLAS_CHECK(cublasDgemv(op.h.b,CUBLAS_OP_T,n,K,&one,ptr(V),n,ptr(ones),1,&zero,ptr(sum),1));CUBLAS_CHECK(cublasDdot(op.h.b,K,ptr(sum),1,ptr(sum),1,&po));
 op.eig(CUSOLVER_EIG_MODE_NOVECTOR,S,e);double emin=thrust::transform_reduce(e.begin(),e.end(),AuditMin{},(double)INFINITY,thrust::minimum<double>());
 if(!std::isfinite(pr+po+T+emin))return nullptr;
 Result z((sdp_result_t*)safe_malloc(sizeof(sdp_result_t)),dispose);*z={};z->n_cones=1;z->num_constraints=m;z->num_variables=s->n_active_vars;z->num_nonzeros=F->num_nonzeros;z->rank=K;
 z->rank_list=(int*)safe_malloc(sizeof(int));*z->rank_list=K;z->psd_factor_length=z->low_rank_solution_length=z->free_solution_offset=z->lp_solution_offset=n*K;
 z->low_rank_primal_solution=(double*)safe_malloc(U.size()*sizeof(double));memcpy(z->low_rank_primal_solution,U.data(),U.size()*sizeof(double));z->dual_solution=(double*)safe_malloc(m*sizeof(double));memcpy(z->dual_solution,y.data(),m*sizeof(double));
 z->relative_primal_residual=(z->absolute_primal_residual=pr)/2;z->relative_dual_residual=(z->absolute_dual_residual=fmax(0.,-emin))/2;z->primal_objective_value=-po;z->dual_objective_value=-T;z->relative_objective_gap=(z->objective_gap=fabs(po-T))/(1+po+fabs(T));z->total_count=r->total_count;return z.release();
}
static bool request(const sdp_result_t&r,const termination_criteria_t&t,int blocks){
 double e=r.absolute_primal_residual,p=-r.primal_objective_value,d=-r.dual_objective_value;
 if(!(p>0&&d>0&&e<1&&r.relative_primal_residual/(1-e)<t.eps_primal_relative))return false;
 double lo=p/(1+e),hi=p/(1-e),dh=d+blocks*r.absolute_dual_residual;
 return std::max(fabs(lo-dh)/(1+lo+dh),fabs(hi-d)/(1+hi+d))<t.eps_optimal_relative;
}
static sdp_result_t* try_solve(const compressed_sdp_problem_t*s,const cardal_parameters_t*q,Clock::time_point start,int&used,bool&attempted){
 if(q->initial_rank>0||q->max_rank>0)return nullptr;
 Reduced g;if(!g.make(s))return nullptr;Map M;if(!M.make(&g.p))return nullptr;
 attempted=true;auto &t=q->termination_criteria;auto elapsed=[&](){return std::chrono::duration<double>(Clock::now()-start).count();};
 if(q->verbose)printf("Trace components: original order %d, %zu components. Checking only original final metrics.\n",g.n,g.size.size());
 auto rq=*q;rq.verbose=0;Result r(solve(&g.p,&rq,M,start,used,request),dispose);
 Result z(nullptr,dispose);if(r){used=r->total_count;z.reset(lift_check(s,g,r.get()));}
 bool stop=cardal_cancel_requested(),expired=t.time_sec_limit>0&&elapsed()>=t.time_sec_limit,cap=t.iteration_limit>0&&used>=t.iteration_limit;
 if(!z&&(stop||expired||cap)){
  // No valid checkpoint: export a known original zero iterate and its actual (failing) residuals.
  z.reset((sdp_result_t*)safe_malloc(sizeof(sdp_result_t)));*z={};z->num_constraints=g.m;z->num_variables=s->n_active_vars;z->num_nonzeros=s->constraint_matrix->num_nonzeros;z->rank=z->n_cones=1;
  z->rank_list=(int*)safe_malloc(sizeof(int));*z->rank_list=1;z->psd_factor_length=z->lp_solution_offset=z->free_solution_offset=z->low_rank_solution_length=g.n;
  z->low_rank_primal_solution=(double*)calloc(g.n,sizeof(double));z->dual_solution=(double*)calloc(g.m,sizeof(double));if(!z->low_rank_primal_solution||!z->dual_solution)throw std::bad_alloc();
  z->absolute_primal_residual=1;z->relative_primal_residual=.5;z->absolute_dual_residual=g.n;z->relative_dual_residual=.5*g.n;
 }
 if(z){z->total_count=used;z->cumulative_time_sec=elapsed();expired=t.time_sec_limit>0&&z->cumulative_time_sec>=t.time_sec_limit;
  bool pass=z->relative_primal_residual<=t.eps_primal_relative&&z->relative_dual_residual<=t.eps_dual_relative&&z->relative_objective_gap<=t.eps_optimal_relative;
  if(stop||expired||pass||cap){z->termination_reason=stop?TERMINATION_REASON_USER_INTERRUPT:(expired?TERMINATION_REASON_TIME_LIMIT:(pass?TERMINATION_REASON_OPTIMAL:TERMINATION_REASON_ITERATION_LIMIT));
   if(q->verbose>=2)printf("%d 0 0 %.6f | %.12g %.12g | %.15e %.15e %.15e | original\n",used,z->cumulative_time_sec,z->primal_objective_value,z->dual_objective_value,z->relative_primal_residual,z->relative_dual_residual,z->relative_objective_gap);
   return z.release();}
 }
 return nullptr;
}
} // namespace trace_components
