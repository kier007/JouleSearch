// Compact refinement and query reuse; all codes remain packed in global memory.
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

__device__ unsigned score_key(float value){
    unsigned bits=__float_as_uint(value==0.f?0.f:value);
    return bits^((bits>>31)?0xffffffffu:0x80000000u);
}
__global__ void initialize_select(unsigned* prefix,int* rank,int* output_count,int batch,int take){
    int q=threadIdx.x+blockIdx.x*blockDim.x;
    if(q<batch){prefix[q]=0;rank[q]=take;output_count[q]=0;}
}
__global__ void radix_histogram(const float* scores,const unsigned* prefix,unsigned* histogram,int n,int shift){
    __shared__ unsigned bins[256];int t=threadIdx.x,qi=blockIdx.y;
    bins[t]=0;__syncthreads();
    unsigned mask=shift==24?0u:(0xffffffffu<<(shift+8));
    for(int i=blockIdx.x*256+t;i<n;i+=gridDim.x*256){
        unsigned key=score_key(scores[(size_t)qi*n+i]);
        if((key&mask)==prefix[qi])atomicAdd(bins+((key>>shift)&255),1u);
    }
    __syncthreads();
    if(bins[t])atomicAdd(histogram+(size_t)qi*256+t,bins[t]);
}
__global__ void advance_radix(const unsigned* hist,unsigned* prefix,int* rank,int shift){
    int qi=blockIdx.x;if(threadIdx.x)return;
    int remaining=rank[qi];
    for(int bin=255;bin>=0;bin--){
        int count=(int)hist[(size_t)qi*256+bin];
        if(remaining<=count){prefix[qi]|=(unsigned)bin<<shift;rank[qi]=remaining;return;}
        remaining-=count;
    }
}
__global__ void count_boundary_ties(const float* scores,const unsigned* threshold,int* counts,int n,int tiles){
    int t=threadIdx.x,i=blockIdx.x*256+t,qi=blockIdx.y;
    bool equal=i<n&&score_key(scores[(size_t)qi*n+i])==threshold[qi];
    unsigned ballot=__ballot_sync(0xffffffff,equal);
    __shared__ int warpcounts[8];
    if((t&31)==0)warpcounts[t>>5]=__popc(ballot);
    __syncthreads();
    if(t==0){int count=0;for(int w=0;w<8;w++)count+=warpcounts[w];counts[(size_t)qi*tiles+blockIdx.x]=count;}
}
__global__ void compact_candidates(const float* scores,const unsigned* threshold,const int* rank,
 const int* tieprefix,int* output_count,int* ids,int n,int tiles,int take){
    int t=threadIdx.x,i=blockIdx.x*256+t,qi=blockIdx.y,lane=t&31,warp=t>>5;
    unsigned key=i<n?score_key(scores[(size_t)qi*n+i]):0;
    bool equal=i<n&&key==threshold[qi];
    unsigned ballot=__ballot_sync(0xffffffff,equal);
    __shared__ int warpcounts[8];
    if(lane==0)warpcounts[warp]=__popc(ballot);
    __syncthreads();
    int before=tieprefix[(size_t)qi*tiles+blockIdx.x]+__popc(ballot&((1u<<lane)-1));
    for(int w=0;w<warp;w++)before+=warpcounts[w];
    if(i<n&&(key>threshold[qi]||(equal&&before<rank[qi]))){
        int pos=atomicAdd(output_count+qi,1);
        if(pos<take)ids[(size_t)qi*take+pos]=i;
    }
}

__global__ void convert_exact_fast(float* scores,const float* norms,const float* querynorms,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x,qi=blockIdx.y;
    if(i<n)scores[(size_t)qi*n+i]=2*scores[(size_t)qi*n+i]-norms[i]-querynorms[qi];
}

__global__ void sequence_ids(int* ids,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)ids[i]=i;}

// Eight lanes cooperate per vector for small query batches.
__global__ void scores_small(const unsigned char* base,const unsigned char* residual,const signed char* q8,
 const float* scale,const float* rscale,const float* norms,const float* queries,const float* qnorm,
 float* scores,int n,int d,int kind,bool cosine,bool full){
    int lane=threadIdx.x&7,row=(blockIdx.x*blockDim.x+threadIdx.x)/8,qi=blockIdx.y;
    if(row>=n)return;
    float dot=0;const float* q=queries+(size_t)qi*d;
    for(int j=lane;j<d;j+=8){
        float value=kind==8?float(q8[(size_t)row*d+j])*scale[row]:float(code4(base,row,j,d))*scale[row];
        if(full)value+=float(code4(residual,row,j,d))*rscale[row];
        dot+=q[j]*value;
    }
    for(int offset=4;offset;offset/=2)dot+=__shfl_down_sync(0xffffffff,dot,offset,8);
    if(lane==0)scores[(size_t)qi*n+row]=cosine?dot:2*dot-norms[row]-qnorm[qi];
}

// A block scores 32 vectors against eight queries. Only a 32-coordinate tile
// is decoded into shared memory, reused by the eight queries, then discarded.
__global__ void scores_tiled(const unsigned char* base,const unsigned char* residual,const signed char* q8,
 const float* scale,const float* rscale,const float* norms,const float* queries,const float* qnorm,
 float* scores,int n,int d,int batch,int kind,bool cosine,bool full){
    int t=threadIdx.x,vr=t&31,qr=t>>5;
    int row=blockIdx.x*32+vr,qi=blockIdx.y*8+qr;
    __shared__ float vectors[32][33];
    __shared__ float qs[8][32];
    float dot=0;
    for(int start=0;start<d;start+=32){
        for(int p=t;p<1024;p+=256){
            int localrow=p/32,col=start+p%32,globalrow=blockIdx.x*32+localrow;
            float value=0;
            if(globalrow<n&&col<d){
                value=kind==8?float(q8[(size_t)globalrow*d+col])*scale[globalrow]:float(code4(base,globalrow,col,d))*scale[globalrow];
                if(full)value+=float(code4(residual,globalrow,col,d))*rscale[globalrow];
            }
            vectors[localrow][p%32]=value;
        }
        int col=start+vr;
        qs[qr][vr]=(qi<batch&&col<d)?queries[(size_t)qi*d+col]:0;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<32;j++)dot+=vectors[vr][j]*qs[qr][j];
        __syncthreads();
    }
    if(row<n&&qi<batch)scores[(size_t)qi*n+row]=cosine?dot:2*dot-norms[row]-qnorm[qi];
}

__global__ void refine_candidates(const unsigned char* residual,const float* rscale,
 const float* queries,const float* base_scores,const int* candidate_ids,float* candidate_scores,
 int n,int d,int shortlist,bool cosine){
    int lane=threadIdx.x&31,pos=(blockIdx.x*blockDim.x+threadIdx.x)/32,qi=blockIdx.y;
    if(pos>=shortlist)return;
    int row=candidate_ids[(size_t)qi*shortlist+pos];
    float dot=0;const float* q=queries+(size_t)qi*d;
    for(int j=lane;j<d;j+=32)dot+=q[j]*float(code4(residual,row,j,d))*rscale[row];
    dot=warp_sum(dot);
    if(lane==0)candidate_scores[(size_t)qi*shortlist+pos]=base_scores[(size_t)qi*n+row]+(cosine?1.f:2.f)*dot;
}
