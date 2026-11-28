#pragma once
#include "affine_projection.cuh"
#include <numeric>
#include <climits>
// Fixed-primal certificate: minimize 1/2 ||(A*y-C)_+||_F^2 subject to b'y=<C,X>.
// Positive part is the same product-cone projection used by the affine solver.
namespace smooth_cert {
using namespace affine_projection;using V=std::vector<double>;
static double dot(const V&a,const V&b){return std::inner_product(a.begin(),a.end(),b.begin(),0.);}
__global__ void slack(int vars,const int*pos,const int*rp,const int*ci,const double*a,const double*y,double*dst){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<vars){double v=0;for(int k=rp[j];k<rp[j+1];k++)v=fma(a[k],y[ci[k]],v);dst[pos[j]]+=v;}}
static bool search(const compressed_sdp_problem_t*p,double pr,const termination_criteria_t&t,double den,
 const Layout&g,V&y,Clock::time_point end,int&ev){
 int m=g.m,N=g.P+g.lp,ac=p->n_active_vars;auto A=p->constraint_matrix;
 if(!A)return false;
 // Parsed original constraint_matrix_t is optional; build the original-coordinate adjoint,
 // not the solver-state transpose (which operates on rescaled coefficients).
 std::vector<int> hp(ac+1,0),hi(A->num_nonzeros);V hv(A->num_nonzeros);
 for(int j=0;j<A->num_nonzeros;j++)hp[A->col_ind[j]+1]++;
 std::partial_sum(hp.begin(),hp.end(),hp.begin());auto cursor=hp;
 for(int i=0;i<m;i++)for(int k=A->row_ptr[i];k<A->row_ptr[i+1];k++){int j=cursor[A->col_ind[k]]++;hi[j]=i;hv[j]=A->val[k];}
 std::vector<int> pos(ac),cols(A->num_nonzeros);V c(N),scale(m),b(m),off(m);
 for(int j=0;j<ac;j++){auto ix=p->col_mapping[j];if(ix<0||ix>=N)return false;pos[j]=ix;}
 if(auto C=p->objective_vector_sparse)for(int j=0;j<C->len;j++){auto k=C->pos[j];if(k<0||k>=N)return false;c[k]-=C->val[j];}
 for(int j=0;j<g.lp;j++)c[g.P+j]=-p->lp_objective_vector[j];
 for(int i=0;i<m;i++){double sum=0;for(int k=A->row_ptr[i];k<A->row_ptr[i+1];k++){cols[k]=pos[A->col_ind[k]];sum=fma(A->val[k],A->val[k],sum);}
  scale[i]=sum>0?sqrt(sum):1;b[i]=p->right_hand_side[i]/scale[i];off[i]=y[i]*scale[i];}
 double bb=dot(b,b),d=pr-dot(b,off);if(!bb&&d)return false;
 auto tangent=[&](V&v){if(bb){double r=dot(b,v)/bb;for(int i=0;i<m;i++)v[i]-=b[i]*r;}};
 if(bb)for(int i=0;i<m;i++)off[i]+=b[i]*(d/bb);
 Vec<int> map=pos,col=cols,rp(A->row_ptr,A->row_ptr+m+1),tp=hp,ti=hi;
 Vec<double> av(A->val,A->val+A->num_nonzeros),tv=hv,dev_y(m),zero(m,0.),dev_grad(m),c0=c,u(N),x(N),w(g.E);
 Ops op(g,u,w);double loss_scale=0;bool accepted=false;
 auto fg=[&](const V&z,V&grad){
  V v=z;tangent(v);for(int i=0;i<m;i++)y[i]=(off[i]+v[i])/scale[i];
  thrust::copy(y.begin(),y.end(),dev_y.begin());u=c0;slack<<<(ac+127)/128,128>>>(ac,ptr(map),ptr(tp),ptr(ti),ptr(tv),ptr(dev_y),ptr(u));op.positive(u,w,x);
  double neg=*thrust::max_element(w.begin(),w.end());if(g.lp)neg=std::max(neg,(double)*thrust::max_element(x.begin()+g.P,x.end()));
  double dual=std::inner_product(y.begin(),y.end(),p->right_hand_side,0.);
  double f=0;CUBLAS_CHECK(cublasDdot(op.h.b,N,ptr(x),1,ptr(x),1,&f));ev++;
  if(!std::isfinite(f)||!std::isfinite(neg))return (double)INFINITY;
  accepted=std::max(0.,neg)/den<t.eps_dual_relative&&fabs(pr-dual)/(1+fabs(pr)+fabs(dual))<t.eps_optimal_relative;
  if(!loss_scale)loss_scale=1./std::max(f,1e-30);
  if(!accepted){
   affine_rows<<<m,128>>>(ptr(rp),ptr(col),ptr(av),ptr(zero),nullptr,ptr(x),ptr(dev_grad));thrust::copy(dev_grad.begin(),dev_grad.end(),grad.begin());
   for(int i=0;i<m;i++)grad[i]*=-loss_scale/scale[i];tangent(grad);}
  return .5*f*loss_scale;};
 V z(m),grad(m);double f=fg(z,grad);std::vector<V> sh,yh;
 // The caller already budgets wall time. A fixed count can discard a
 // feasible original-coordinate certificate before it reaches tolerance.
 while(!accepted&&Clock::now()<end&&!cardal_cancel_requested()&&std::isfinite(f)){
  V h=grad;int k=sh.size();V alpha(k),rho(k);for(int j=k-1;j>=0;j--){rho[j]=1/dot(sh[j],yh[j]);alpha[j]=rho[j]*dot(sh[j],h);for(int i=0;i<m;i++)h[i]-=alpha[j]*yh[j][i];}
  if(k){double gamma=dot(sh.back(),yh.back())/dot(yh.back(),yh.back());for(double&v:h)v*=gamma;}
  for(int j=0;j<k;j++){double c=alpha[j]-rho[j]*dot(yh[j],h);for(int i=0;i<m;i++)h[i]+=c*sh[j][i];}
  double descent=dot(grad,h);if(!(descent>0))return false;double step=k?1.:1./std::max(1e-30,sqrt(dot(h,h)));V trial(m),ng(m);
  bool moved=false;for(int bt=0;bt<24&&Clock::now()<end&&!cardal_cancel_requested();bt++,step*=.5){
   for(int i=0;i<m;i++)trial[i]=z[i]-step*h[i];double f1=fg(trial,ng);if(accepted)return true;
   if(f1<=f-1e-4*step*descent){
    V ds(m),dg(m);for(int i=0;i<m;i++){ds[i]=trial[i]-z[i];dg[i]=ng[i]-grad[i];}
    if(dot(ds,dg)>1e-12*sqrt(dot(ds,ds)*dot(dg,dg))){if(k==8){sh.erase(sh.begin());yh.erase(yh.begin());}sh.push_back(std::move(ds));yh.push_back(std::move(dg));}
    f=f1;z.swap(trial);grad.swap(ng);moved=true;break;}}
  if(!moved)break;
 }return accepted;
}
}
static inline void try_certificate_step(cardal_sdp_solver_state_t*s,const cardal_parameters_t*params,double db,double dc,
 const compressed_sdp_problem_t*p,const rescale_info_t*sc,cardal_report::Workspace&work,unsigned&eligible,clock_t start,double&spent){
 using namespace smooth_cert;const auto&t=params->termination_criteria;
 if(!(s->dual_residual_evaluated&&s->relative_primal_residual<t.eps_primal_relative&&
     (s->relative_dual_residual>=t.eps_dual_relative||s->relative_objective_gap>=t.eps_optimal_relative)))return;
 if(!p->constraint_matrix)return;
 double elapsed=(double)(clock()-start)/CLOCKS_PER_SEC,credit=.25*std::max(0.,elapsed-spent)-spent;
 if(t.time_sec_limit>0)credit=std::min(credit,t.time_sec_limit-elapsed);
 if(credit<.05)return;
 ++eligible;if(eligible&(eligible-1))return;
 size_t free,total;if(cudaMemGetInfo(&free,&total)!=cudaSuccess)return;
 const size_t reserve=512ULL*1024*1024+48ULL*p->constraint_matrix->num_nonzeros;
 // Keep all dense arrays within a conservative workspace budget and 32-bit index range.
 Layout g;if(free<=reserve||!g.layout(p,46340,(int)std::min((size_t)INT_MAX/2,(free-reserve)/128)))return;
 V old(g.m),y(g.m);size_t bytes=g.m*sizeof(double);CUDA_CHECK(cudaMemcpy(old.data(),s->dual_solution,bytes,cudaMemcpyDeviceToHost));
 auto scale=[&](int i){double a=sc&&sc->constraint_rescaling?sc->constraint_rescaling[i]:1,b=sc?sc->objective_vector_rescaling:1;return (a>0?a:1)*(b>0?b:1);};
 for(int i=0;i<g.m;i++)y[i]=-old[i]/scale(i);
 auto begin=Clock::now();auto end=begin+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(credit));int ev=0;
 bool ok=search(p,s->primal_objective,t,dc,g,y,end,ev);
 if(ok){for(int i=0;i<g.m;i++)y[i]*=-scale(i);
  CUDA_CHECK(cudaMemcpy(s->dual_solution,y.data(),bytes,cudaMemcpyHostToDevice));refresh_report_metrics(s,db,dc,p,sc,work);
  ok=s->dual_residual_evaluated&&s->relative_primal_residual<t.eps_primal_relative&&s->relative_dual_residual<t.eps_dual_relative&&s->relative_objective_gap<t.eps_optimal_relative;
  if(!ok){CUDA_CHECK(cudaMemcpy(s->dual_solution,old.data(),bytes,cudaMemcpyHostToDevice));refresh_report_metrics(s,db,dc,p,sc,work);}}
 double sec=std::chrono::duration<double>(Clock::now()-begin).count();spent+=sec;
 if(s->verbose>=2)printf("  [smooth certificate] attempt %u evals %d %.3fs %s\n",eligible,ev,sec,ok?"accepted":"not accepted");
}
