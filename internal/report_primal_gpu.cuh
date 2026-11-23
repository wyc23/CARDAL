/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
// Single-GPU reporting only. Indices are immutable; rank-dependent factors
// are refreshed on every report. The outer loop owns the device workspace.
#include <algorithm>
#include <vector>
#include <cfloat>
namespace cardal_report {
struct PairSum { double h,l; };
__device__ __forceinline__ void add(PairSum &s,double x) {
 double t=__dadd_rn(s.h,x), z=__dsub_rn(t,s.h);
 s.l+=__dadd_rn(__dsub_rn(s.h,__dsub_rn(t,z)),__dsub_rn(x,z)); s.h=t;
}
struct Buffers {
 Buffers()=default; Buffers(const Buffers&)=delete; Buffers& operator=(const Buffers&)=delete;
 std::vector<void*> owned;
 template<class T>T* buf(size_t n){T*p=nullptr;if(n){CUDA_CHECK(cudaMalloc(&p,n*sizeof(T)));owned.push_back(p);}return p;}
 template<class T>T* put(const std::vector<T>&v){auto p=buf<T>(v.size());if(p)CUDA_CHECK(cudaMemcpy(p,v.data(),sizeof(T)*v.size(),cudaMemcpyHostToDevice));return p;}
 void clear(){for(auto p:owned)cudaFree(p);owned.clear();}
 ~Buffers(){clear();}
};
struct RowMeta {int base,n,k;};
struct Tile {int row,lo,hi;};
struct SparseWorkspace : Buffers {
 ~SparseWorkspace(){cudaFree(rr);}
 const compressed_sdp_problem_t *key=nullptr;
 int nr,nt; RowMeta *meta;int2 *entry;Tile *tile;int *start,*flag;
 double *a,*b,*factor,*norm,*mass,*out,*rr=nullptr;PairSum *part;size_t capacity=0;
 void setup(const compressed_sdp_problem_t *p,const rescale_info_t *sc){
 key=p;auto A=p->constraint_matrix;std::vector<int2> e(A->num_nonzeros);std::vector<int> first(p->num_constraints+1),base(p->n_blks+1);
 std::vector<Tile> tiles;for(int j=0;j<p->n_blks;j++)base[j+1]=base[j]+p->blk_dims[j];nr=base.back();
 std::vector<int2> map(p->n_active_vars);int k=0;
 for(int c=0;c<p->n_active_vars;c++){auto pos=p->col_mapping[c];while(pos>=p->blk_ptr[k+1])++k;pos-=p->blk_ptr[k];map[c]=make_int2(base[k]+pos%p->blk_dims[k],base[k]+pos/p->blk_dims[k]);}
 for(int i=0;i<p->num_constraints;i++){first[i]=tiles.size();for(int j=A->row_ptr[i];j<A->row_ptr[i+1];j+=256)tiles.push_back({i,j,std::min(j+256,A->row_ptr[i+1])});}first.back()=tiles.size();nt=tiles.size();
 for(int j=0;j<A->num_nonzeros;j++)e[j]=map[A->col_ind[j]];
 std::vector<double> mul(nr,1);if(sc)for(int i=0;i<nr;i++)mul[i]=(1/sqrt(sc->right_hand_side_rescaling))/sc->psd_cone_rescaling[i];
 entry=put(e);tile=put(tiles);start=put(first);factor=put(mul);meta=buf<RowMeta>(nr);norm=buf<double>(nr);mass=buf<double>(nt);part=buf<PairSum>(nt);flag=buf<int>(p->num_constraints);out=buf<double>(p->num_constraints);
 a=put(std::vector<double>(A->val,A->val+A->num_nonzeros));b=put(std::vector<double>(p->right_hand_side,p->right_hand_side+p->num_constraints));}
};
__global__ void getR(int nr,const RowMeta*m,const double*sc,const double*r,double*rr,double*norm){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nr)return;auto t=m[i];double n=0;
 for(int j=0;j<t.k;j++){size_t q=t.base+(size_t)j*t.n;double x=r[q]*sc[i];rr[q]=x;n=fma(x,x,n);}norm[i]=sqrt(n);
}
__global__ void scores(const Tile*ts,const int2*entries,const double*a,const double*n,double*mass){
 auto t=ts[blockIdx.x];int j=t.lo+threadIdx.x;__shared__ double s[256];double v=0;if(j<t.hi){auto e=entries[j];v=fabs(a[j])*n[e.x]*n[e.y];}s[threadIdx.x]=v;__syncthreads();
 for(int k=128;k;k/=2){if(threadIdx.x<k)s[threadIdx.x]+=s[threadIdx.x+k];__syncthreads();}if(threadIdx.x==0)mass[blockIdx.x]=s[0];
}
__global__ void choose(int m,int k,const int*start,const Tile*ts,const double*mass,const double*b,int*f,double budget){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=m)return;double mag=fabs(b[i]);int count=0;
 for(int j=start[i];j<start[i+1];j++){mag+=mass[j];count+=ts[j].hi-ts[j].lo;}
 f[i]=!(DBL_EPSILON*(64.+k+count)*mag<=budget);
}
__global__ void recompute(const Tile*ts,const int*f,const int2*entries,const RowMeta*m,const double*a,const double*rr,PairSum*parts){
 auto t=ts[blockIdx.x];if(!f[t.row])return;int lane=threadIdx.x,j=t.lo+lane;PairSum z={0,0};
 if(j<t.hi){auto e=entries[j];auto x=m[e.x],y=m[e.y];PairSum dot={0,0};for(int h=0;h<x.k;h++){double u=rr[x.base+(size_t)h*x.n],v=rr[y.base+(size_t)h*x.n];double uv=__dmul_rn(u,v);add(dot,uv);dot.l+=fma(u,v,-uv);}z.h=__dmul_rn(a[j],dot.h);z.l=fma(a[j],dot.h,-z.h)+a[j]*dot.l;}
 __shared__ PairSum sh[256];sh[lane]=z;__syncthreads();for(int k=128;k;k/=2){if(lane<k){add(sh[lane],sh[lane+k].h);add(sh[lane],sh[lane+k].l);}__syncthreads();}if(!lane)parts[blockIdx.x]=sh[0];
}
__global__ void combine(int m,const int*f,const int*start,const PairSum*parts,const double*b,const double*q,const double*cs,double tau,double*out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=m)return;if(!f[i]){out[i]=cs?q[i]*cs[i]/tau:q[i];return;}PairSum z={-b[i],0};for(int j=start[i];j<start[i+1];j++){add(z,parts[j].h);add(z,parts[j].l);}out[i]=z.h+z.l;
}
// Mixed cones: evaluate every row on device, including signed low-rank terms.
// Host prepares indices/scales from immutable input; never reads device iterates.
struct Entry {int a,b,stride,rank;}; // rank=0: exported LP or free scalar
struct LR {int base,dim,rank;long long u;double w;};
__device__ void product(PairSum& z,double a,double b){
 double t=__dmul_rn(a,b);add(z,t);add(z,fma(a,b,-t));
}
__global__ void original_x(int n,int lp,int lpend,const double *scale,const double *sol,double*x){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;double v=sol[i];if(i>=lp&&i<lpend)v=__dmul_rn(v,v);x[i]=v*scale[i];
}
__global__ void mixed_rows(const int*row,const int*col,const double*val,const Entry*map,const double*x,const int*lrp,const LR*lr,const double*u,const double*b,double*out){
 int i=blockIdx.x,l=threadIdx.x;PairSum z={0,0};
 for(int j=row[i]+l;j<row[i+1];j+=blockDim.x){auto e=map[col[j]];
  if(!e.rank){product(z,val[j],x[e.a]);continue;}
  PairSum q={0,0};for(int h=0;h<e.rank;h++)product(q,x[e.a+(size_t)h*e.stride],x[e.b+(size_t)h*e.stride]);product(z,val[j],q.h);product(z,val[j],q.l);}
 for(int j=lrp[i];j<lrp[i+1];j++){auto t=lr[j];for(int h=l;h<t.rank;h+=blockDim.x){PairSum q={0,0};for(int k=0;k<t.dim;k++)product(q,x[t.base+(size_t)h*t.dim+k],u[t.u+k]);
  PairSum sq={0,0};product(sq,q.h,q.h);product(sq,2*q.h,q.l);product(sq,q.l,q.l);product(z,t.w,sq.h);product(z,t.w,sq.l);}}
 __shared__ PairSum sh[256];sh[l]=z;__syncthreads();for(int k=128;k;k/=2){if(l<k){add(sh[l],sh[l+k].h);add(sh[l],sh[l+k].l);}__syncthreads();}
 if(l==0){add(sh[0],-b[i]);out[i]=sh[0].h+sh[0].l;}
}
struct MixedWorkspace : Buffers {
 std::vector<int> ranks; bool ready=false;
 double *x,*out,*scale,*val,*u,*rhs; int *rows,*cols,*ptr; Entry*map; LR*lr;
 void setup(cardal_sdp_solver_state_t*s,const compressed_sdp_problem_t*p,const rescale_info_t*sc) {
 clear(); ready=true; ranks.assign(s->rank_list,s->rank_list+s->n_blks);
 int m=p->num_constraints,n=s->length_low_rank_solution;auto A=p->constraint_matrix;std::vector<int> off(p->n_blks+1);
 std::vector<double>scale(n,1);int di=0;double inv=sc?1/sc->right_hand_side_rescaling:1;
 for(int b=0;b<p->n_blks;b++){int dim=p->blk_dims[b],k=s->rank_list[b];off[b+1]=off[b]+dim*k;if(sc)for(int i=0;i<dim;i++)for(int h=0;h<k;h++)scale[off[b]+h*dim+i]=(1/sqrt(sc->right_hand_side_rescaling))/sc->psd_cone_rescaling[di+i];di+=dim;}
 if(sc){for(int j=0;j<p->lp_dim;j++)scale[s->lp_solution_offset+j]=inv/sc->lp_variable_rescaling[j];for(int j=0;j<p->free_dim;j++)scale[s->free_solution_offset+j]=inv/sc->free_variable_rescaling[j];}
 std::vector<Entry> map(p->n_active_vars);int b=0;for(int j=0;j<p->n_active_vars;j++){
 if(j>=p->free_start_idx)map[j]={s->free_solution_offset+j-p->free_start_idx,0,0,0};
 else if(j>=p->lp_start_idx)map[j]={s->lp_solution_offset+j-p->lp_start_idx,0,0,0};
 else {auto k=p->col_mapping[j];while(k>=p->blk_ptr[b+1])b++;k-=p->blk_ptr[b];int dim=p->blk_dims[b];map[j]={off[b]+int(k%dim),off[b]+int(k/dim),dim,s->rank_list[b]};}}
 auto L=p->low_rank_data;std::vector<std::vector<LR>> buckets(m);std::vector<double>u;std::vector<LR>lr;std::vector<int> ptr(m+1);
 if(L)for(int j=0;j<L->num_columns;j++){int i=L->constraint_ind[j];if(i<0)continue;int b=L->cone_ind[j],dim=p->blk_dims[b];buckets[i].push_back({off[b],dim,s->rank_list[b],(long long)u.size(),L->weights[j]});const double*f=L->factor_values+L->factor_ptr[j];u.insert(u.end(),f,f+dim);}
 for(int i=0;i<m;i++){ptr[i]=lr.size();lr.insert(lr.end(),buckets[i].begin(),buckets[i].end());}ptr[m]=lr.size();
 this->x=buf<double>(n); this->out=buf<double>(m); this->scale=put(scale);
 this->rows=put(std::vector<int>(A->row_ptr,A->row_ptr+m+1));
 this->cols=nullptr; this->val=nullptr;
 if(A->num_nonzeros){this->cols=put(std::vector<int>(A->col_ind,A->col_ind+A->num_nonzeros));this->val=put(std::vector<double>(A->val,A->val+A->num_nonzeros));}
 this->map=put(map);this->ptr=put(ptr);this->lr=put(lr);this->u=put(u);
 rhs=put(std::vector<double>(p->right_hand_side,p->right_hand_side+m));
 }
};
struct Workspace { SparseWorkspace sparse; MixedWorkspace mixed; Buffers norm_storage; double *norm=nullptr; };
static void mixed_gpu_norm(MixedWorkspace &w,cardal_sdp_solver_state_t*s,const compressed_sdp_problem_t*p,const rescale_info_t*sc,double*result) {
 if(!w.ready || !std::equal(w.ranks.begin(),w.ranks.end(),s->rank_list))w.setup(s,p,sc);
 int n=s->length_low_rank_solution,m=p->num_constraints;
 if(n)original_x<<<(n+127)/128,128>>>(n,s->lp_solution_offset,s->lp_solution_offset+p->lp_dim,w.scale,s->low_rank_solution,w.x);
 mixed_rows<<<m,256>>>(w.rows,w.cols,w.val,w.map,w.x,w.ptr,w.lr,w.u,w.rhs,w.out);
 CUDA_CHECK(cudaGetLastError());
 CUBLAS_CHECK(cublasDnrm2(s->blas_handle,m,w.out,1,result));
}

static void gpu_norm(Workspace &workspace, double *result, cardal_sdp_solver_state_t*s,const compressed_sdp_problem_t*p,const rescale_info_t*sc,double denom){
 if(!p->num_constraints)return;
 auto &w=workspace.sparse;if(p->lp_dim||p->free_dim||p->low_rank_data||!p->constraint_matrix->num_nonzeros)return mixed_gpu_norm(workspace.mixed,s,p,sc,result);
 if(!w.key)w.setup(p,sc);std::vector<RowMeta> h;int off=0,kmax=0;
 for(int b=0;b<p->n_blks;b++){int n=p->blk_dims[b],k=s->rank_list[b];kmax=std::max(k,kmax);for(int i=0;i<n;i++)h.push_back({off+i,n,k});off+=n*k;}
 if(w.capacity<(size_t)off){if(w.rr)CUDA_CHECK(cudaFree(w.rr));CUDA_CHECK(cudaMalloc(&w.rr,(size_t)off*sizeof(double)));w.capacity=off;}
 CUDA_CHECK(cudaMemcpy(w.meta,h.data(),h.size()*sizeof(RowMeta),cudaMemcpyHostToDevice));
 int m=p->num_constraints;
 getR<<<(w.nr+127)/128,128>>>(w.nr,w.meta,w.factor,s->low_rank_solution,w.rr,w.norm);
 scores<<<w.nt,256>>>(w.tile,w.entry,w.a,w.norm,w.mass);
 choose<<<(m+127)/128,128>>>(m,kmax,w.start,w.tile,w.mass,w.b,w.flag,1e-8*denom/sqrt((double)m));
 recompute<<<w.nt,256>>>(w.tile,w.flag,w.entry,w.meta,w.a,w.rr,w.part);
 combine<<<(m+127)/128,128>>>(m,w.flag,w.start,w.part,w.b,s->q0,s->constraint_rescaling,s->right_hand_side_rescaling,w.out);CUDA_CHECK(cudaGetLastError());
 CUBLAS_CHECK(cublasDnrm2(s->blas_handle,m,w.out,1,result));
}
} // namespace cardal_report
