/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
// Original-coordinate product-cone PDHG with infrequent distance balancing.
#include "affine_projection.cuh"
#include <numeric>
namespace distance_metric {
using namespace affine_projection;
__global__ void slack_csr(int n,const int*rp,const int*ci,const double*av,const double*y,const double*c,double*s){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<n){double v=c[j];for(int k=rp[j];k<rp[j+1];k++)v=fma(-av[k],y[ci[k]],v);s[j]=v;}}
__global__ void grad(int n,const double*x,const double*tau,const double*s,double*u){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<n)u[j]=fma(-tau[j],s[j],x[j]);}
__global__ void ascent(int m,const double*rr,const double*prev,const double*sigma,double*y){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<m)y[j]+=sigma[j]*(2*rr[j]-prev[j]);}
// Measure distances from the common zero initialization in the fixed underlying metric.
__global__ void scaled_norm_vec(int n,const double*x,const double*step,double*z,const double*origin=nullptr){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)z[i]=(origin?x[i]-origin[i]:x[i])/sqrt(step[i]);}
static sdp_result_t* try_solve(const compressed_sdp_problem_t*p,const cardal_parameters_t*q,Clock::time_point start,bool &private_slacks,bool &priced_slacks){
 Layout g;if(q->initial_rank>0||q->max_rank>0||!p->lp_dim||!p->constraint_matrix||!g.layout(p,1024,2000000))return nullptr;
 auto T=p->constraint_matrix;bool coupled=false;for(int i=0;i<g.m&&!coupled;i++){bool psd=false,lp=false;for(int k=T->row_ptr[i];k<T->row_ptr[i+1];k++){psd|=T->col_ind[k]<p->lp_start_idx;lp|=T->col_ind[k]>=p->lp_start_idx;}coupled=psd&&lp;}
 size_t avail=0,total=0;if(!coupled||cudaMemGetInfo(&avail,&total)!=cudaSuccess||avail<(512ULL<<20)+160ULL*(g.P+g.lp)+48ULL*T->num_nonzeros)return nullptr;
 auto A=p->constraint_matrix;int B=g.B,m=g.m,P=g.P,N=P+g.lp,gr=(N+127)/128;const auto&t=q->termination_criteria;
 const double*b0=p->right_hand_side;std::vector<double> ch(N),dc(N),dr(m),atv(A->num_nonzeros);std::vector<int> col(A->num_nonzeros),tp(N+1),ti(col.size());
 if(auto C=p->objective_vector_sparse)for(int i=0;i<C->len;i++)ch.at(C->pos[i])+=C->val[i];for(int i=0;i<g.lp;i++)ch[P+i]=p->lp_objective_vector[i];
 for(int i=0;i<m;i++)for(int k=A->row_ptr[i];k<A->row_ptr[i+1];k++){long long j=p->col_mapping[A->col_ind[k]];if(j<0||j>=N)throw std::runtime_error("bad column");
  col[k]=j;tp[j+1]++;dr[i]+=fabs(A->val[k]);dc[j]+=fabs(A->val[k]);}
 // Cost-free, private LP slacks just encode one-sided rows. If the remaining
 // equalities have disjoint support from the objective, they cannot shift its
 // coefficients. Prefer the incumbent low-rank ALM over a lifted PSD/LP iteration.
 bool inequalities=true, has_price=false;std::vector<unsigned char> owned(g.lp,0);
 for(int i=0;i<m&&inequalities;i++){
  int nslack=0;bool touches=false;
  for(int k=A->row_ptr[i];k<A->row_ptr[i+1];k++){int j=col[k];if(A->val[k]==0)continue;
   if(j<P)touches|=ch[j]!=0.;else {has_price|=ch[j]!=0.;if(owned[j-P]++||++nslack>1){inequalities=false;break;}}}
  if(!nslack&&touches)inequalities=false;
 }
 if(inequalities&&std::all_of(owned.begin(),owned.end(),[](unsigned char v){return v==1;})){
  // A private nonzero-cost slack is still a one-sided row. Use ordinary
  // ALM: the zero-cost coordinate minimizer is not valid in this case.
  if(has_price){priced_slacks=true;if(q->verbose)printf("Priced private inequality slacks; native low-rank ALM.\n");return nullptr;}
  private_slacks=true;if(q->verbose)printf("Private zero-cost inequality slacks; using native low-rank ALM.\n");return nullptr;}
 std::partial_sum(tp.begin(),tp.end(),tp.begin());auto cur=tp;
 for(int i=0;i<m;i++)for(int k=A->row_ptr[i];k<A->row_ptr[i+1];k++){int t=cur[col[k]]++;ti[t]=i;atv[t]=A->val[k];}
 // Project the objective off successive equality normals to choose a dual origin.
 // The shift is used only when it removes more squared norm than it leaves.
 std::vector<double> origin(m,0.),cost=ch;
 for(int i=0;i<m;i++){
  double dot=0.,norm=0.;for(int k=A->row_ptr[i];k<A->row_ptr[i+1];k++){double v=A->val[k];dot=fma(v,cost[col[k]],dot);norm=fma(v,v,norm);}
  if(!(norm>0))continue;origin[i]=dot/norm;
  for(int k=A->row_ptr[i];k<A->row_ptr[i+1];k++)cost[col[k]]=fma(-origin[i],A->val[k],cost[col[k]]);
 }
 double old2=std::inner_product(ch.begin(),ch.end(),ch.begin(),0.),new2=std::inner_product(cost.begin(),cost.end(),cost.begin(),0.);
 bool use=std::isfinite(old2)&&std::isfinite(new2)&&2*new2<old2&&std::all_of(origin.begin(),origin.end(),[](double v){return std::isfinite(v);});
 if(!use){std::fill(origin.begin(),origin.end(),0.);cost=ch;}
 if(q->verbose>=1)printf("Row dual origin: %s; measured fraction %.9g; checking original problem.\n",use?"applied":"none",old2>0?sqrt(new2/old2):1.);
 // Use one positive step within each PSD cone so standard Euclidean PSD projection is exact.
 for(int j=0;j<B;j++){auto lo=dc.begin()+p->blk_ptr[j],hi=dc.begin()+p->blk_ptr[j+1];std::fill(lo,hi,*std::max_element(lo,hi));}
 double bn=0,cn=0,denb=1,denc=1;for(int i=0;i<m;i++){dr[i]=dr[i]>0?1/dr[i]:1;bn+=dr[i]*b0[i]*b0[i];denb=fmax(denb,1+fabs(b0[i]));}
 for(int j=0;j<N;j++){dc[j]=dc[j]>0?1/dc[j]:1;cn+=dc[j]*cost[j]*cost[j];denc=fmax(denc,1+fabs(ch[j]));}
 double beta=(bn>0&&cn>0)?sqrt(cn/bn):1;for(auto&v:dc)v/=beta;for(auto&v:dr)v*=.99*beta;
 Vec<double>x(N,0.),u(N),w(g.E),ws(g.E),c=ch,b(b0,b0+m),s(N),prev=b,rr(m),y=origin,y0=origin,tau=dc,sigma=dr,val(A->val,A->val+A->num_nonzeros),tv=atv;
 Vec<int> rp(A->row_ptr,A->row_ptr+m+1),ci=col,tr=tp,tc=ti;Ops op(g,u,w);auto h=op.h.b;
 sdp_result_t r{};r.n_cones=B;r.num_constraints=m;r.num_variables=p->n_active_vars;r.num_nonzeros=A->num_nonzeros;
 auto sec=[&](){return std::chrono::duration<double>(Clock::now()-start).count();};
 auto slack=[&](){slack_csr<<<gr,128>>>(N,ptr(tr),ptr(tc),ptr(tv),ptr(y),ptr(c),ptr(s));};
 Vec<double> z(std::max(N,m));long long next_balance=40;bool certificate_tried=false;
 if(q->verbose>=1)printf("Original-distance metric PDHG; norm bound by absolute row/col sums; balance %.10g\n",beta);
 slack();
 for(int k=1;;k++){
  grad<<<gr,128>>>(N,ptr(x),ptr(tau),ptr(s),ptr(u));op.positive(u,w,x);
  affine_rows<<<m,128>>>(ptr(rp),ptr(ci),ptr(val),ptr(b),nullptr,ptr(x),ptr(rr));
  ascent<<<(m+127)/128,128>>>(m,ptr(rr),ptr(prev),ptr(sigma),ptr(y));prev.swap(rr);slack();
  bool limit=t.time_sec_limit>0&&sec()>=t.time_sec_limit,cap=t.iteration_limit>0&&k>=t.iteration_limit,cancel=cardal_cancel_requested();
  if(k!=1&&k%40!=0&&!limit&&!cap&&!cancel)continue;
  CUBLAS_CHECK(cublasDnrm2(h,m,ptr(prev),1,&r.absolute_primal_residual));CUBLAS_CHECK(cublasDdot(h,N,ptr(c),1,ptr(x),1,&r.primal_objective_value));
  auto audit_dual=[&](){
  CUBLAS_CHECK(cublasDdot(h,m,ptr(b),1,ptr(y),1,&r.dual_objective_value));op.eig(CUSOLVER_EIG_MODE_NOVECTOR,s,ws);
  double emin=thrust::transform_reduce(ws.begin(),ws.end(),AuditMin{},(double)INFINITY,thrust::minimum<double>());
  if(g.lp)emin=std::min(emin,thrust::transform_reduce(s.begin()+P,s.end(),AuditMin{},(double)INFINITY,thrust::minimum<double>()));
  if(!std::isfinite(emin))throw std::runtime_error("nonfinite slack");
  r.absolute_dual_residual=fmax(0.,-emin);r.relative_dual_residual=r.absolute_dual_residual/denc;r.relative_primal_residual=r.absolute_primal_residual/denb;
  r.objective_gap=fabs(r.primal_objective_value-r.dual_objective_value);r.relative_objective_gap=r.objective_gap/(1+fabs(r.primal_objective_value)+fabs(r.dual_objective_value));
  };
  audit_dual();
  // At the first gap-only stall try the existing ALM certificate once, holding X fixed.
  // Do not feed a rejected multiplier back into PDHG. Audit any accepted proposal
  // with this solver's original slack, dot products and unchanged stopping criteria.
  if(!certificate_tried&&!limit&&!cancel&&!cap&&r.relative_primal_residual<=t.eps_primal_relative&&
     r.relative_dual_residual<=t.eps_dual_relative&&r.relative_objective_gap>t.eps_optimal_relative){
   certificate_tried=true;size_t free=0,total=0;double credit=.25*sec();
   if(t.time_sec_limit>0)credit=std::min(credit,t.time_sec_limit-sec());
   if(credit>0&&cudaMemGetInfo(&free,&total)==cudaSuccess&&
      free>(512ULL<<20)+128ULL*N+48ULL*A->num_nonzeros){
    smooth_cert::V trial(m);thrust::copy(y.begin(),y.end(),trial.begin());
    auto end=Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(credit));
    int ev=0;bool accepted=smooth_cert::search(p,r.primal_objective_value,t,denc,g,trial,end,ev);
    if(accepted){Vec<double> previous=y;thrust::copy(trial.begin(),trial.end(),y.begin());slack();audit_dual();
     accepted=r.relative_dual_residual<=t.eps_dual_relative&&r.relative_objective_gap<=t.eps_optimal_relative;
     if(!accepted){y.swap(previous);slack();audit_dual();}}
    if(q->verbose)printf("Fixed-primal PDHG certificate: %d evaluations, %s.\n",ev,accepted?"accepted":"not accepted");
   }
   limit=t.time_sec_limit>0&&sec()>=t.time_sec_limit;cancel=cardal_cancel_requested();
  }
  r.cumulative_time_sec=sec();r.total_count=k;bool ok=r.relative_primal_residual<=t.eps_primal_relative&&r.relative_dual_residual<=t.eps_dual_relative&&r.relative_objective_gap<=t.eps_optimal_relative;
  if(q->verbose>=2)printf("%5d 0 0 %.4f | %+.9e %+.9e | %.12e %.12e %.12e | pdhg\n",k,r.cumulative_time_sec,r.primal_objective_value,r.dual_objective_value,r.relative_primal_residual,r.relative_dual_residual,r.relative_objective_gap);
  if(limit||cap||ok||cancel){
   r.termination_reason=cancel?TERMINATION_REASON_USER_INTERRUPT:((t.time_sec_limit>0&&sec()>=t.time_sec_limit)?TERMINATION_REASON_TIME_LIMIT:(ok?TERMINATION_REASON_OPTIMAL:TERMINATION_REASON_ITERATION_LIMIT));
   return export_shadow(r,p,g,u,w,x,y,-1.);
  }
  // In a fixed base metric the distance bound has form w*||x||^2 + ||y||^2/w.
  // Estimate its minimizer from the current projected pair. Check at geometrically
  // spaced epochs, not every few steps; never balance from nearly zero increments.
  if(k==next_balance){next_balance*=2;
   scaled_norm_vec<<<gr,128>>>(N,ptr(x),ptr(tau),ptr(z));double nx,ny;
   CUBLAS_CHECK(cublasDnrm2(h,N,ptr(z),1,&nx));
   scaled_norm_vec<<<(m+127)/128,128>>>(m,ptr(y),ptr(sigma),ptr(z),ptr(y0));
   CUBLAS_CHECK(cublasDnrm2(h,m,ptr(z),1,&ny));
   if(nx>0&&ny>0){double ratio=sqrt(sqrt(.99)*ny/nx);
    if(isfinite(ratio)&&ratio>0&&isfinite(beta*ratio)&&beta*ratio>0){
     double inv=1./ratio;CUBLAS_CHECK(cublasDscal(h,N,&inv,ptr(tau),1));
     CUBLAS_CHECK(cublasDscal(h,m,&ratio,ptr(sigma),1));beta*=ratio;}}
   if(q->verbose>=3)printf("ORIGIN_METRIC k=%d weight=%.12g norms=%.10g,%.10g\n",k,beta,nx,ny);
  }
  slack(); // eigensolver overwrites the matrix; use the original gradient next iteration.
 }
}

} // namespace distance_metric
