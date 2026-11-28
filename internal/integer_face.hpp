/* SPDX-License-Identifier: Apache-2.0 */
// Exact sparse integer square completion on a homogeneous constraint. Decline when
// a Schur entry, kernel coefficient or local fill exceeds the supported envelope.
#pragma once
#include <map>
#include <set>
#include <queue>
#include <vector>
#include <algorithm>
#include <cmath>
#include <climits>
namespace integer_face {
using Row=std::map<int,int>;using Basis=std::vector<Row>;
struct Face {
 int row=-1,sign=1,n=0,d=0; Basis F;
 bool factor(const compressed_sdp_problem_t*p,int r){
  int n=p->blk_dims[0];auto A=p->constraint_matrix;int lo=A->row_ptr[r],hi=A->row_ptr[r+1];
  if(hi==lo)return false; int sg=0;std::map<int,Row>M;
  for(int k=lo;k<hi;k++){auto g=p->col_mapping[A->col_ind[k]];int i=g%n,j=g/n;double v=A->val[k];
   if(g<0||g>=1LL*n*n||!std::isfinite(v)||fabs(v)>1048576||trunc(v)!=v)return false;
   if(v){if(M[i].count(j))return false;M[i][j]=(int)v;if(i==j){int t=v>0?1:-1;if(sg&&t!=sg)return false;sg=t;}}}
  if(!sg)return false;
  for(auto &[i,a]:M){if(!a.count(i))return false;for(auto [j,v]:a){auto w=M.find(j);if(w==M.end()||!w->second.count(i)||w->second.at(i)!=v)return false;}}
  using Key=std::pair<int,int>;std::priority_queue<Key,std::vector<Key>,std::greater<Key>> queue;
  for(auto &[i,a]:M){if(sg<0)for(auto &[j,v]:a)v=-v;queue.emplace(a.size(),i);}
  std::vector<std::pair<int,Row>> piv;
  while(!queue.empty()){auto [deg,i]=queue.top();queue.pop();auto it=M.find(i);
   if(it==M.end()||it->second.empty()||deg!=(int)it->second.size())continue;
   if(deg>17)return false;Row a=std::move(it->second);M.erase(it);int q=a[i];a.erase(i);if(q<=0)return false;Row rel;
   for(auto [j,v]:a){if(v%q)return false;rel[j]=-v/q;M[j].erase(i);}
   for(auto [j,v]:a)for(auto [k,w]:a){auto &z=M[j];long long x=(long long)z[k]-(long long)(v/q)*w;
    if(std::abs(x)>1048576)return false;if(x)z[k]=int(x);else z.erase(k);}
   for(auto [j,v]:a)queue.emplace(M[j].size(),j);piv.emplace_back(i,std::move(rel));}
  if(piv.empty()||piv.size()==(size_t)n||(row>=0&&n-(int)piv.size()>=d))return false;
  Basis basis(n);std::vector<char> drop(n);for(auto &a:piv)drop[a.first]=1;int h=0;for(int i=0;i<n;i++)if(!drop[i])basis[i][h++]=1;
  for(auto t=piv.rbegin();t!=piv.rend();t++){auto &dest=basis[t->first];for(auto [j,v]:t->second)for(auto [k,w]:basis[j]){
   long long z=dest[k]+(long long)v*w;if(std::abs(z)>1048576)return false;if(z)dest[k]=(int)z;else dest.erase(k);}
   if(dest.size()>16)return false;}
  F.swap(basis);row=r;sign=sg;this->n=n;d=h;return true;
 }
 bool find(const compressed_sdp_problem_t*p){if(p->n_blks!=1||p->lp_dim||p->free_dim||p->low_rank_data||!p->constraint_matrix||p->blk_dims[0]<2||1LL*p->blk_dims[0]*p->blk_dims[0]>INT_MAX)return false;
  for(int i=0;i<p->num_constraints;i++)if(p->right_hand_side[i]==0)factor(p,i);
  return row>=0;}
};
struct Reduced:Face{
 std::vector<int>rp{0},ci;std::vector<long long>map,obj;long long offset[2]={0,0};std::vector<double>rhs,a,c;
 compressed_sdp_problem_t p{};sparse_csr_matrix_t A{};sparse_vector_t C{};
 bool make(const compressed_sdp_problem_t*s){
  if(!find(s))return false;auto T=s->constraint_matrix;auto O=s->objective_vector_sparse;
  std::vector<long long> col;for(int r=-1;r<s->num_constraints;r++){if(r==row)continue;std::map<long long,double> v;
   int first=r<0?0:T->row_ptr[r],end=r<0?(O?O->len:0):T->row_ptr[r+1];
   for(int k=first;k<end;k++){long long g=r<0?O->pos[k]:s->col_mapping[T->col_ind[k]];if(g<0||g>=1LL*n*n)return false;
    double w=r<0?O->val[k]:T->val[k];for(auto [i,x]:F[g%n])for(auto [j,y]:F[g/n])v[i+1LL*d*j]+=w*x*y;}
   for(auto [k,w]:v){if(!std::isfinite(w))return false;if(w){if(r<0){obj.push_back(k);c.push_back(w);}else{col.push_back(k);a.push_back(w);}}}
   if(r>=0){rhs.push_back(s->right_hand_side[r]);if(col.size()>INT_MAX)return false;rp.push_back(col.size());}}
  map=col;std::sort(map.begin(),map.end());map.erase(std::unique(map.begin(),map.end()),map.end());for(auto g:col)ci.push_back(std::lower_bound(map.begin(),map.end(),g)-map.begin());
  if(rhs.empty()||map.empty())return false;offset[1]=1LL*d*d;p.n_blks=1;p.blk_dims=&d;p.blk_ptr=offset;p.num_constraints=rhs.size();p.total_n_orig=offset[1];
  p.n_active_vars=p.lp_start_idx=p.free_start_idx=map.size();p.col_mapping=map.data();p.right_hand_side=rhs.data();
  A={rp.data(),ci.data(),a.data(),(int)rhs.size(),(int)map.size(),(int)a.size()};C={obj.data(),c.data(),(int)c.size()};p.constraint_matrix=&A;p.objective_vector_sparse=&C;return true;}
};
}
