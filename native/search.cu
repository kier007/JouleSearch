#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/functional.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess) throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(e)); } while(0)
#define BL(x) do { if((x)!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS call failed: " #x); } while(0)

template<class T> struct Buffer {
    T* p=nullptr; size_t count=0;
    ~Buffer(){ if(p) cudaFree(p); }
    void resize(size_t n){ if(n==count) return; if(p) CK(cudaFree(p)); p=nullptr; count=0; if(n){CK(cudaMalloc((void**)&p,n*sizeof(T)));count=n;} }
    void upload(const T* src,size_t n){resize(n);if(n)CK(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));}
    size_t bytes()const{return count*sizeof(T);}
};

__device__ float warp_sum(float x){for(int d=16;d;d/=2)x+=__shfl_down_sync(0xffffffff,x,d);return x;}
__device__ int code4(const unsigned char* data,int row,int col,int d){unsigned char x=data[(size_t)row*(d/2)+col/2];return int((col&1)?x>>4:x&15)-8;}
__device__ bool better(float a,int ai,float b,int bi){return a>b || (a==b && ai<bi);}

// One warp per vector; the packed representations are decoded in registers only.
__global__ void scores_kernel(const unsigned char* base,const unsigned char* residual,const signed char* q8,
 const float* scale,const float* rscale,const float* norms,const float* queries,float* scores,
 int n,int d,int kind,bool cosine,bool full){
    int lane=threadIdx.x&31, row=(blockIdx.x*blockDim.x+threadIdx.x)/32, qi=blockIdx.y;
    if(row>=n)return;
    const float* q=queries+(size_t)qi*d;
    float dot=0,qn=0;
    for(int j=lane;j<d;j+=32){
        float v=kind==8?float(q8[(size_t)row*d+j])*scale[row]:float(code4(base,row,j,d))*scale[row];
        if(full)v+=float(code4(residual,row,j,d))*rscale[row];
        dot+=q[j]*v;qn+=q[j]*q[j];
    }
    dot=warp_sum(dot);qn=warp_sum(qn);
    if(lane==0)scores[(size_t)qi*n+row]=cosine?dot:2*dot-norms[row]-qn;
}

__global__ void convert_exact(float* scores,const float* norms,const float* queries,int n,int d,bool cosine){
    int i=blockIdx.x*blockDim.x+threadIdx.x,qi=blockIdx.y;
    if(i>=n||cosine)return;
    float qn=0;for(int j=0;j<d;j++)qn+=queries[(size_t)qi*d+j]*queries[(size_t)qi*d+j];
    scores[(size_t)qi*n+i]=2*scores[(size_t)qi*n+i]-norms[i]-qn;
}

__global__ void local_topk(const float* scores,const int* sourceids,float* vals,int* ids,int n,int k,int tiles){
    int t=threadIdx.x,row=blockIdx.x*256+t,qi=blockIdx.y;
    float my=row<n?scores[(size_t)qi*n+row]:-INFINITY;
    int myid=row<n?(sourceids?sourceids[(size_t)qi*n+row]:row):INT_MAX;
    __shared__ float v[8];__shared__ int ix[8];__shared__ int selected;
    int lane=t&31,warp=t>>5;
    for(int rank=0;rank<k;rank++){
        float best=my;int bestid=myid;
        for(int offset=16;offset;offset/=2){
            float other=__shfl_down_sync(0xffffffff,best,offset);int otherid=__shfl_down_sync(0xffffffff,bestid,offset);
            if(lane+offset<32&&better(other,otherid,best,bestid)){best=other;bestid=otherid;}
        }
        if(lane==0){v[warp]=best;ix[warp]=bestid;}__syncthreads();
        if(warp==0){
            best=lane<8?v[lane]:-INFINITY;bestid=lane<8?ix[lane]:INT_MAX;
            for(int offset=16;offset;offset/=2){
                float other=__shfl_down_sync(0xffffffff,best,offset);int otherid=__shfl_down_sync(0xffffffff,bestid,offset);
                if(lane+offset<32&&better(other,otherid,best,bestid)){best=other;bestid=otherid;}
            }
            if(lane==0){selected=bestid;size_t pos=((size_t)qi*tiles+blockIdx.x)*k+rank;vals[pos]=best;ids[pos]=bestid;}
        }
        __syncthreads();
        if(myid==selected){my=-INFINITY;myid=INT_MAX;}
    }
}

__global__ void merge_topk(const float* vals,const int* ids,float* out,int* outids,int candidates,int k){
    int t=threadIdx.x,qi=blockIdx.x;
    __shared__ float v[256];__shared__ int ix[256];
    for(int rank=0;rank<k;rank++){
        float best=-INFINITY;int bestid=INT_MAX;
        for(int j=t;j<candidates;j+=256){
            int id=ids[(size_t)qi*candidates+j];bool used=false;
            for(int old=0;old<rank;old++)if(outids[qi*k+old]==id)used=true;
            float val=vals[(size_t)qi*candidates+j];
            if(!used&&better(val,id,best,bestid)){best=val;bestid=id;}
        }
        v[t]=best;ix[t]=bestid;__syncthreads();
        for(int stride=128;stride;stride/=2){
            if(t<stride&&better(v[t+stride],ix[t+stride],v[t],ix[t])){v[t]=v[t+stride];ix[t]=ix[t+stride];}
            __syncthreads();
        }
        if(t==0){out[qi*k+rank]=v[0];outids[qi*k+rank]=ix[0];}
        __syncthreads();
    }
}

__global__ void tile_risk(const float* scores,const float* error,const float* querynorms,const float* top,
 float* priority,int* counts,int n,int d,int k,int tiles,bool cosine,bool energy,float intercept,float slope){
    int t=threadIdx.x,i=blockIdx.x*256+t,qi=blockIdx.y;
    __shared__ float risks[256];__shared__ int active[256];
    float qn=querynorms[qi];
    float risk=0;
    if(i<n){float radius=(cosine?1.f:2.f)*sqrtf(qn)*error[i];risk=fmaxf(0,radius-fabsf(scores[(size_t)qi*n+i]-top[qi*k+k-1]));}
    risks[t]=risk;active[t]=risk>0;__syncthreads();
    for(int s=128;s;s/=2){if(t<s){risks[t]+=risks[t+s];active[t]+=active[t+s];}__syncthreads();}
    if(t==0){size_t pos=(size_t)qi*tiles+blockIdx.x;counts[pos]=active[0];priority[pos]=energy?risks[0]/(intercept+slope*active[0]):risks[0];}
}

__global__ void mark_tiles(const float* sorted,const int* order,const int* counts,unsigned char* chosen,
 unsigned long long* counters,int tiles,int take){
    int rank=blockIdx.x*blockDim.x+threadIdx.x,qi=blockIdx.y;
    if(rank>=take)return;
    if(sorted[(size_t)qi*tiles+rank]<=0)return;
    int tile=order[(size_t)qi*tiles+rank];chosen[(size_t)qi*tiles+tile]=1;
    atomicAdd(counters,(unsigned long long)counts[(size_t)qi*tiles+tile]);
    atomicAdd(counters+1,1ULL);
}

__global__ void refine_kernel(const unsigned char* residual,const float* rscale,const float* error,
 const float* queries,float* scores,const float* top,const unsigned char* chosen,int n,int d,int k,int tiles,bool cosine){
    int lane=threadIdx.x&31,row=(blockIdx.x*blockDim.x+threadIdx.x)/32,qi=blockIdx.y;
    if(row>=n||!chosen[(size_t)qi*tiles+row/256])return;
    const float* q=queries+(size_t)qi*d;
    float qn=0;for(int j=lane;j<d;j+=32)qn+=q[j]*q[j];qn=warp_sum(qn);qn=__shfl_sync(0xffffffff,qn,0);
    float radius=(cosine?1.f:2.f)*sqrtf(qn)*error[row];
    if(radius<=fabsf(scores[(size_t)qi*n+row]-top[qi*k+k-1]))return;
    float dot=0;for(int j=lane;j<d;j+=32)dot+=q[j]*float(code4(residual,row,j,d))*rscale[row];dot=warp_sum(dot);
    if(lane==0)scores[(size_t)qi*n+row]+=(cosine?1.f:2.f)*dot;
}

#include "optimized.cuh"

struct StageTimer {
    bool enabled; std::vector<cudaEvent_t> events; std::vector<std::string> labels;
    explicit StageTimer(bool value):enabled(value){}
    void mark(const char* label){if(!enabled)return; cudaEvent_t event;CK(cudaEventCreate(&event));CK(cudaEventRecord(event));events.push_back(event);labels.emplace_back(label);}
    py::dict result(){py::dict out;for(size_t i=1;i<events.size();i++){float ms;CK(cudaEventElapsedTime(&ms,events[i-1],events[i]));out[labels[i].c_str()]=ms;}return out;}
    ~StageTimer(){for(auto event:events)cudaEventDestroy(event);}
};

class NativeIndex {
    Buffer<unsigned char> base,residual,chosen;
    Buffer<signed char> q8;
    Buffer<float> fp32,scale,rscale,error,norms,queries,querynorms,scores,localvals,mergevals,outvals,priority;
    Buffer<int> localids,mergeids,outids,order,counts;
    Buffer<unsigned long long> counters;
    Buffer<float> sortkeys,candidatevals;
    Buffer<int> sequence,sortids,candidateids;
    Buffer<unsigned char> sorttemp;
    Buffer<unsigned> selectprefix,histogram;
    Buffer<int> selectrank,selectcount,tiecounts,tieprefix;
    cublasHandle_t handle=nullptr;
    int n,d,tiles;bool cosine;std::string kind;
    void topk(int b,int k){
        local_topk<<<dim3(tiles,b),256>>>(scores.p,nullptr,localvals.p,localids.p,n,k,tiles);
        int candidates=tiles*k;
        float* inputv=localvals.p;int* inputi=localids.p;
        float* outputv=mergevals.p;int* outputi=mergeids.p;
        while(candidates>256){
            int groups=(candidates+255)/256;
            local_topk<<<dim3(groups,b),256>>>(inputv,inputi,outputv,outputi,candidates,k,groups);
            candidates=groups*k;std::swap(inputv,outputv);std::swap(inputi,outputi);
        }
        merge_topk<<<b,256>>>(inputv,inputi,outvals.p,outids.p,candidates,k);
        CK(cudaGetLastError());
    }
public:
    NativeIndex(py::array_t<unsigned char,py::array::c_style> b,py::array_t<unsigned char,py::array::c_style> r,
      py::array_t<signed char,py::array::c_style> i8,py::array_t<float,py::array::c_style> f32,
      py::array_t<float,py::array::c_style> s,py::array_t<float,py::array::c_style> rs,
      py::array_t<float,py::array::c_style> e,py::array_t<float,py::array::c_style> ns,int dim,bool cos,std::string type)
      :n((int)ns.size()),d(dim),tiles((n+255)/256),cosine(cos),kind(type){
        if(n<1||d<1||d%2)throw std::invalid_argument("invalid native index dimensions");
        py::gil_scoped_release release;
        base.upload(b.data(),b.size());residual.upload(r.data(),r.size());q8.upload(i8.data(),i8.size());
        fp32.upload(f32.data(),f32.size());scale.upload(s.data(),s.size());rscale.upload(rs.data(),rs.size());
        error.upload(e.data(),e.size());norms.upload(ns.data(),ns.size());
        BL(cublasCreate(&handle));BL(cublasSetMathMode(handle,CUBLAS_DEFAULT_MATH));
    }
    ~NativeIndex(){if(handle)cublasDestroy(handle);}
    size_t index_bytes()const{return base.bytes()+residual.bytes()+q8.bytes()+fp32.bytes()+scale.bytes()+rscale.bytes()+error.bytes()+norms.bytes();}
    size_t bytes()const{return index_bytes()+chosen.bytes()+queries.bytes()+querynorms.bytes()+scores.bytes()+localvals.bytes()+mergevals.bytes()+outvals.bytes()+priority.bytes()+localids.bytes()+mergeids.bytes()+outids.bytes()+order.bytes()+counts.bytes()+counters.bytes()+sortkeys.bytes()+candidatevals.bytes()+sequence.bytes()+sortids.bytes()+candidateids.bytes()+sorttemp.bytes()+selectprefix.bytes()+histogram.bytes()+selectrank.bytes()+selectcount.bytes()+tiecounts.bytes()+tieprefix.bytes();}
    py::tuple search(py::array_t<float,py::array::c_style> q,int k,std::string mode,float budget,float intercept,float slope,bool profile=false,int shortlist=256,bool tiled=false){
        StageTimer timer(profile);
        if(q.ndim()!=2||q.shape(1)!=d||q.shape(0)<1||k<1||k>100||k>n)throw std::invalid_argument("invalid native search shape");
        int b=(int)q.shape(0);
        shortlist=std::min(shortlist,n);
        if(mode=="shortlist"&&(kind!="progressive"||shortlist<k))throw std::invalid_argument("invalid shortlist search");
        py::array_t<int> result_ids({b,k});py::array_t<float> result_vals({b,k});
        unsigned long long hostcounts[2]={0,0};size_t allocated=0;
        {
            py::gil_scoped_release release;
            timer.mark("start");
            queries.upload(q.data(),q.size());scores.resize((size_t)b*n);
            std::vector<float> qnorm(b,0.f);for(int i=0;i<b;i++)for(int j=0;j<d;j++)qnorm[i]+=q.data()[i*d+j]*q.data()[i*d+j];
            querynorms.upload(qnorm.data(),b);
            localvals.resize((size_t)b*tiles*k);localids.resize((size_t)b*tiles*k);
            mergevals.resize((size_t)b*tiles*k);mergeids.resize((size_t)b*tiles*k);
            outvals.resize(b*k);outids.resize(b*k);
            timer.mark("preparation_and_upload");
            if(kind=="fp32"){
                float one=1,zero=0;
                BL(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,b,d,&one,fp32.p,d,queries.p,d,&zero,scores.p,n));
                if(tiled){if(!cosine)convert_exact_fast<<<dim3((n+255)/256,b),256>>>(scores.p,norms.p,querynorms.p,n);}
                else convert_exact<<<dim3((n+255)/256,b),256>>>(scores.p,norms.p,queries.p,n,d,cosine);
            } else if(tiled){
                if(b>=8)scores_tiled<<<dim3((n+31)/32,(b+7)/8),256>>>(base.p,residual.p,q8.p,scale.p,rscale.p,norms.p,queries.p,querynorms.p,scores.p,n,d,b,kind=="int8"?8:4,cosine,kind=="progressive"&&mode=="full");
                else scores_small<<<dim3((n+31)/32,b),256>>>(base.p,residual.p,q8.p,scale.p,rscale.p,norms.p,queries.p,querynorms.p,scores.p,n,d,kind=="int8"?8:4,cosine,kind=="progressive"&&mode=="full");
            } else {
                scores_kernel<<<dim3((n+7)/8,b),256>>>(base.p,residual.p,q8.p,scale.p,rscale.p,norms.p,queries.p,scores.p,n,d,kind=="int8"?8:4,cosine,kind=="progressive"&&mode=="full");
            }
            CK(cudaGetLastError());timer.mark("score");
            if(mode=="shortlist"){
                candidateids.resize((size_t)b*shortlist);candidatevals.resize((size_t)b*shortlist);
                selectprefix.resize(b);selectrank.resize(b);selectcount.resize(b);histogram.resize((size_t)b*256);
                tiecounts.resize((size_t)b*tiles);tieprefix.resize((size_t)b*tiles);
                initialize_select<<<(b+255)/256,256>>>(selectprefix.p,selectrank.p,selectcount.p,b,shortlist);
                for(int shift=24;shift>=0;shift-=8){
                    CK(cudaMemsetAsync(histogram.p,0,histogram.bytes()));
                    radix_histogram<<<dim3(128,b),256>>>(scores.p,selectprefix.p,histogram.p,n,shift);
                    advance_radix<<<b,1>>>(histogram.p,selectprefix.p,selectrank.p,shift);
                }
                count_boundary_ties<<<dim3(tiles,b),256>>>(scores.p,selectprefix.p,tiecounts.p,n,tiles);
                size_t tempbytes=0;
                CK(cub::DeviceScan::ExclusiveSum(nullptr,tempbytes,tiecounts.p,tieprefix.p,tiles));
                sorttemp.resize(tempbytes);
                for(int qi=0;qi<b;qi++)CK(cub::DeviceScan::ExclusiveSum(sorttemp.p,tempbytes,tiecounts.p+(size_t)qi*tiles,tieprefix.p+(size_t)qi*tiles,tiles));
                compact_candidates<<<dim3(tiles,b),256>>>(scores.p,selectprefix.p,selectrank.p,tieprefix.p,selectcount.p,candidateids.p,n,tiles,shortlist);
                timer.mark("shortlist_selection");
                refine_candidates<<<dim3((shortlist+7)/8,b),256>>>(residual.p,rscale.p,queries.p,scores.p,candidateids.p,candidatevals.p,n,d,shortlist,cosine);
                timer.mark("candidate_refine");
                merge_topk<<<b,256>>>(candidatevals.p,candidateids.p,outvals.p,outids.p,shortlist,k);
                timer.mark("candidate_topk");
                hostcounts[0]=(unsigned long long)b*shortlist;
            } else {topk(b,k);timer.mark("coarse_topk");}
            if(mode!="shortlist"&&kind=="progressive"&&mode!="base"&&mode!="full"&&budget>0){
                priority.resize((size_t)b*tiles);counts.resize((size_t)b*tiles);order.resize((size_t)b*tiles);chosen.resize((size_t)b*tiles);counters.resize(2);
                CK(cudaMemset(chosen.p,0,chosen.bytes()));CK(cudaMemset(counters.p,0,counters.bytes()));
                tile_risk<<<dim3(tiles,b),256>>>(scores.p,error.p,querynorms.p,outvals.p,priority.p,counts.p,n,d,k,tiles,cosine,mode=="energy",intercept,slope);
                timer.mark("uncertainty");
                for(int i=0;i<b;i++){
                    auto keys=thrust::device_pointer_cast(priority.p+(size_t)i*tiles);
                    auto vals=thrust::device_pointer_cast(order.p+(size_t)i*tiles);
                    thrust::sequence(vals,vals+tiles);
                    thrust::stable_sort_by_key(keys,keys+tiles,vals,thrust::greater<float>());
                }
                timer.mark("tile_sort");
                int take=(int)ceilf(tiles*budget);
                mark_tiles<<<dim3((take+255)/256,b),256>>>(priority.p,order.p,counts.p,chosen.p,counters.p,tiles,take);
                timer.mark("tile_mark");
                refine_kernel<<<dim3((n+7)/8,b),256>>>(residual.p,rscale.p,error.p,queries.p,scores.p,outvals.p,chosen.p,n,d,k,tiles,cosine);
                CK(cudaGetLastError());timer.mark("refine");topk(b,k);timer.mark("final_topk");
                CK(cudaMemcpy(hostcounts,counters.p,sizeof(hostcounts),cudaMemcpyDeviceToHost));
            } else if(kind=="progressive"&&mode=="full") {hostcounts[0]=(unsigned long long)n*b;hostcounts[1]=(unsigned long long)tiles*b;}
            CK(cudaMemcpy(result_ids.mutable_data(),outids.p,b*k*sizeof(int),cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(result_vals.mutable_data(),outvals.p,b*k*sizeof(float),cudaMemcpyDeviceToHost));
            timer.mark("download");
            CK(cudaDeviceSynchronize());allocated=bytes();
        }
        py::dict stats;
        if(profile)stats["stages_ms"]=timer.result();
        stats["refined_vectors"]=hostcounts[0];stats["selected_tiles"]=hostcounts[1];
        stats["residual_payload_bytes"]=hostcounts[0]*(d/2+sizeof(float));
        stats["refinement_fraction"]=double(hostcounts[0])/(double(n)*b);
        stats["tracked_peak_gpu_bytes"]=allocated;
        stats["scorer"]=tiled?"tiled":"legacy";
        if(mode=="shortlist")stats["shortlist_size"]=shortlist;
        return py::make_tuple(result_ids,result_vals,stats);
    }
};

PYBIND11_MODULE(_cuda,m){
    py::class_<NativeIndex>(m,"NativeIndex")
      .def(py::init<py::array_t<unsigned char,py::array::c_style>,py::array_t<unsigned char,py::array::c_style>,
       py::array_t<signed char,py::array::c_style>,py::array_t<float,py::array::c_style>,py::array_t<float,py::array::c_style>,
       py::array_t<float,py::array::c_style>,py::array_t<float,py::array::c_style>,py::array_t<float,py::array::c_style>,int,bool,std::string>())
      .def("search",&NativeIndex::search,py::arg("q"),py::arg("k"),py::arg("mode"),py::arg("budget"),py::arg("intercept"),py::arg("slope"),py::arg("profile")=false,py::arg("shortlist")=256,py::arg("tiled")=false).def_property_readonly("index_bytes",&NativeIndex::index_bytes);
    m.def("device_info",[](){cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,0));py::dict d;d["name"]=p.name;d["compute_capability"]=std::to_string(p.major)+"."+std::to_string(p.minor);d["total_memory_bytes"]=p.totalGlobalMem;return d;});
}
