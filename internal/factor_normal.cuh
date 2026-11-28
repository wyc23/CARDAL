#pragma once
#include "affine_projection.cuh"
#include <climits>
namespace factor_normal {
using namespace affine_projection;
// A row stores both symmetric entries. J_i = 2 A_i R, R stays in the PSD cone.
// All indices and coefficients are from the *original* problem (never GPU-scaled state).
__global__ void rows(int m,const int*rp,const int*ci,const double*a,const int4*map,const double*b,
                     const double*R,double*r,double*J) {
 int i=blockIdx.x,t=threadIdx.x;double s=0;
 for(int k=rp[i]+t;k<rp[i+1];k+=blockDim.x){auto h=map[ci[k]];double u=0;
  for(int j=0;j<h.w;j++){int x=h.x+j*h.z,y=h.y+j*h.z;u=fma(R[x],R[y],u);
   if(J)atomicAdd(J+(size_t)x*m+i,2*a[k]*R[y]);}
  s=fma(a[k],u,s);}
 __shared__ double part[128];part[t]=s;__syncthreads();
 for(int j=64;j;j>>=1){if(t<j)part[t]+=part[t+j];__syncthreads();}
 if(t==0)r[i]=part[0]-b[i];
}
__global__ void shift(int m,double*K,double mu){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<m)K[(size_t)i*(m+1)]+=mu;}
static bool correct(const compressed_sdp_problem_t*p,const int*rank,std::vector<double>&factor,
                    double eps,Clock::time_point end,int&steps,int&builds) {
 const int m=p->num_constraints;auto A=p->constraint_matrix;size_t avail,total;int N=0;
 if(!A||!m||!p->n_blks||p->lp_dim||p->free_dim||p->low_rank_data||cudaMemGetInfo(&avail,&total)!=cudaSuccess)return false;
 std::vector<int> off(p->n_blks);for(int b=0;b<p->n_blks;b++){
  if(rank[b]<=0||p->blk_dims[b]<1||N+1LL*p->blk_dims[b]*rank[b]>INT_MAX)return false;
  off[b]=N;N+=p->blk_dims[b]*rank[b];}
 if(N!=factor.size() || (8.0*m*N+40.0*m*m+64.*N+40.*A->num_nonzeros)>avail/2.)return false;
 std::vector<int4> map(p->n_active_vars);
 for(int k=0;k<p->n_active_vars;k++){
  auto pos=p->col_mapping[k];int b=std::upper_bound(p->blk_ptr,p->blk_ptr+p->n_blks+1,pos)-p->blk_ptr-1;
  if(b<0||b>=p->n_blks)return false;int n=p->blk_dims[b];pos-=p->blk_ptr[b];
  map[k]=make_int4(off[b]+pos%n,off[b]+pos/n,n,rank[b]);}
 Vec<int4> mp=map;Vec<int> rp(A->row_ptr,A->row_ptr+m+1),ci(A->col_ind,A->col_ind+A->num_nonzeros),info(1);
 Vec<double>a(A->val,A->val+A->num_nonzeros),b(p->right_hand_side,p->right_hand_side+m),u=factor,v(N),du(N),r(m),tmp(m),pred(m),z(m),J((size_t)m*N),G((size_t)m*m),K(G.size()),diag(m);
 Handles h;int cap=0;check_eig(cusolverDnDpotrf_bufferSize(h.s,CUBLAS_FILL_MODE_LOWER,m,ptr(K),m,&cap));Vec<double> work(cap);
 double den=1,mu=-1,highest=0,one=1,zero=0,neg=-1;for(int i=0;i<m;i++)den=std::max(den,1+fabs(p->right_hand_side[i]));
 auto eval=[&](Vec<double>&f,Vec<double>&out,bool fresh){if(fresh)thrust::fill(J.begin(),J.end(),0.);
  rows<<<m,128>>>(m,ptr(rp),ptr(ci),ptr(a),ptr(mp),ptr(b),ptr(f),ptr(out),fresh?ptr(J):nullptr);CUDA_CHECK(cudaGetLastError());};
 auto norm=[&](Vec<double>&x){double n;CUBLAS_CHECK(cublasDnrm2(h.b,m,ptr(x),1,&n));return n/den;};
 bool fresh=true;while(Clock::now()<end && !cardal_cancel_requested()){
  eval(u,r,fresh);double before=norm(r);if(!std::isfinite(before))return false;
  if(before<=eps){thrust::copy(u.begin(),u.end(),factor.begin());return true;}
  if(fresh){++builds;CUBLAS_CHECK(cublasDsyrk(h.b,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,m,N,&one,ptr(J),m,&zero,ptr(G),m));
   CUBLAS_CHECK(cublasDcopy(h.b,m,ptr(G),m+1,ptr(diag),1));std::vector<double>d(m);thrust::copy(diag.begin(),diag.end(),d.begin());
   d.erase(std::remove(d.begin(),d.end(),0.),d.end());if(d.empty())return false;highest=*std::max_element(d.begin(),d.end());
   if(mu<0){size_t j=d.size()/2;std::nth_element(d.begin(),d.begin()+j,d.end());double med=d[j];if(!(d.size()%2))med=.5*(med+*std::max_element(d.begin(),d.begin()+j));mu=med*std::min(1.,before);}}
  bool moved=false;for(int trial=0;trial<18 && Clock::now()<end;trial++){K=G;shift<<<(m+127)/128,128>>>(m,ptr(K),mu);
   check_eig(cusolverDnDpotrf(h.s,CUBLAS_FILL_MODE_LOWER,m,ptr(K),m,ptr(work),cap,ptr(info)));int ic=info[0];
   if(ic<0)return false;if(ic>0){mu*=4;continue;}z=r;
   check_eig(cusolverDnDpotrs(h.s,CUBLAS_FILL_MODE_LOWER,m,1,ptr(K),m,ptr(z),m,ptr(info)));if(info[0])return false;
   CUBLAS_CHECK(cublasDgemv(h.b,CUBLAS_OP_T,m,N,&neg,ptr(J),m,ptr(z),1,&zero,ptr(du),1));
   v=u;CUBLAS_CHECK(cublasDaxpy(h.b,N,&one,ptr(du),1,ptr(v),1));eval(v,tmp,false);double after=norm(tmp);pred=r;
   CUBLAS_CHECK(cublasDgemv(h.b,CUBLAS_OP_N,m,N,&one,ptr(J),m,ptr(du),1,&one,ptr(pred),1));double lin=norm(pred),gain=before*before-lin*lin;
   double ratio=gain>0?(before*before-after*after)/gain:0;
   if(std::isfinite(after)&&ratio>.1){u.swap(v);steps++;moved=true;fresh=ratio<.75;if(ratio>.75)mu=std::max(highest*2.220446049250313e-16,mu*.25);break;}
   if(!fresh)break;mu*=4;}
  if(!moved){if(fresh)return false;fresh=true;}
 }return false;
}
}
// One near-deadline trial. Commit nothing unless original primal, dual and gap all pass.
// Refuse incompatible layouts or costly dense work, and leave ordinary ALM in control.
static void try_normal_finish(cardal_sdp_solver_state_t*s,const cardal_parameters_t*params,double db,double dc,
 const compressed_sdp_problem_t*p,const rescale_info_t*sc,cardal_report::Workspace&work,
 affine_projection::Clock::time_point start,double&next_p) {
 using namespace smooth_cert;const auto&t=params->termination_criteria;double limit=t.time_sec_limit;
 auto now=Clock::now();double elapsed=std::chrono::duration<double>(now-start).count(),pres=s->relative_primal_residual;
 if(limit<=0||elapsed<.75*limit||elapsed>.98*limit||p->lp_dim||p->free_dim||p->low_rank_data||!p->constraint_matrix||
    !(pres>t.eps_primal_relative && pres<std::min(next_p,sqrt(t.eps_primal_relative)) && fabs(s->relative_objective_gap)<sqrt(t.eps_optimal_relative)))return;
 Layout g;size_t bytes,tot;if(cudaMemGetInfo(&bytes,&tot)!=cudaSuccess||!g.layout(p,46340,(int)std::min((size_t)INT_MAX/2,bytes/256)))return;
 auto end=start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(.98*limit));
 next_p=.5*pres;V old(s->length_low_rank_solution),savedY(g.m),trial;
 CUDA_CHECK(cudaMemcpy(old.data(),s->low_rank_solution,old.size()*sizeof(double),cudaMemcpyDeviceToHost));trial=old;
 auto units=[&](bool original){int row=0,off=0;for(int b=0;b<g.B;b++){int n=p->blk_dims[b],rk=s->rank_list[b];
  for(int i=0;i<n;i++){double d=sc&&sc->psd_cone_rescaling?sc->psd_cone_rescaling[row+i]:1;
   double mult=d*(sc?sqrt(sc->right_hand_side_rescaling):1);for(int j=0;j<rk;j++)trial[off+j*n+i]*=original?1./mult:mult;}
  off+=rk*n;row+=n;}};units(true);int steps=0,models=0,ev=0;bool applied=false,ok=false;
 CUDA_CHECK(cudaMemcpy(savedY.data(),s->dual_solution,g.m*sizeof(double),cudaMemcpyDeviceToHost));
 try{
  if(factor_normal::correct(p,s->rank_list,trial,t.eps_primal_relative,now+(end-now)/2,steps,models)){
   units(false);CUDA_CHECK(cudaMemcpy(s->low_rank_solution,trial.data(),trial.size()*sizeof(double),cudaMemcpyHostToDevice));applied=true;
   refresh_report_metrics(s,db,dc,p,sc,work);
   auto scaleY=[&](int i){return (sc && sc->constraint_rescaling?sc->constraint_rescaling[i]:1.)*(sc?sc->objective_vector_rescaling:1.);};
   V y=savedY;for(int i=0;i<g.m;i++)y[i]=-y[i]/scaleY(i);
   if(s->relative_primal_residual<t.eps_primal_relative && Clock::now()<end && search(p,s->primal_objective,t,dc,g,y,end,ev)){
    for(int i=0;i<g.m;i++)y[i]*=-scaleY(i);CUDA_CHECK(cudaMemcpy(s->dual_solution,y.data(),g.m*sizeof(double),cudaMemcpyHostToDevice));refresh_report_metrics(s,db,dc,p,sc,work);
    ok=s->dual_residual_evaluated && s->relative_primal_residual<t.eps_primal_relative && s->relative_dual_residual<t.eps_dual_relative && fabs(s->relative_objective_gap)<t.eps_optimal_relative && Clock::now()<end;}}
 }catch(const std::exception&){ok=false;}
 if(applied&&!ok){CUDA_CHECK(cudaMemcpy(s->low_rank_solution,old.data(),old.size()*sizeof(double),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(s->dual_solution,savedY.data(),g.m*sizeof(double),cudaMemcpyHostToDevice));refresh_report_metrics(s,db,dc,p,sc,work);}
 if(s->verbose)printf("  [normal finish] p=%.9g models=%d steps=%d cert=%d %.6gs %s\n",pres,models,steps,ev,std::chrono::duration<double>(Clock::now()-now).count(),ok?"accepted":"declined");
}
