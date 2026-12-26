// Reuse NumPy's already-loaded ILP64 OpenBLAS where present. RTLD_NOLOAD
// prevents importing a second BLAS with its own thread pool or CPU policy.
#ifdef NEXDE_GLIBC_VEC
namespace native {
struct LinuxMath {
    void* gemv64;
    void* gemv32;
    void* gemm64;
    void* gemm32;
    void* tanh64;
    void* tanh32;
};

inline const LinuxMath& linux_math() {
    static const auto symbols=[] {
        LinuxMath lib{};
        dl_iterate_phdr([](dl_phdr_info* info, std::size_t, void* context) {
            auto* ops=static_cast<LinuxMath*>(context);
            const char* file=info->dlpi_name;
            if (!file || file[0]!='/') return 0;
            const char* base=std::strrchr(file,'/')+1;
            if (std::strncmp(base,"libscipy_openblas64_",20)!=0) return 0;
            void* h=dlopen(file,RTLD_LOCAL|RTLD_LAZY|RTLD_NOLOAD);
            if (!h) return 0;
            ops->gemv64=dlsym(h,"scipy_cblas_dgemv64_");
            ops->gemv32=dlsym(h,"scipy_cblas_sgemv64_");
            ops->gemm64=dlsym(h,"scipy_cblas_dgemm64_");
            ops->gemm32=dlsym(h,"scipy_cblas_sgemm64_");
            return 1;
        },&lib);
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            auto* m=dlopen("libmvec.so.1",RTLD_NOW|RTLD_LOCAL);
            if (m) {
                lib.tanh64=dlsym(m,"_ZGVdN4v_tanh");
                lib.tanh32=dlsym(m,"_ZGVdN8v_tanhf");
            }
        }
        return lib;
    }();
    return symbols;
}

template<class T>
bool linux_gemm(bool a,bool b,int m,int n,int k,const T* x,const T* y,T* out,bool add) {
    using I=std::int64_t;
    using Gemm=void(*)(int,int,int,I,I,I,T,const T*,I,const T*,I,T,T*,I);
    auto f=reinterpret_cast<Gemm>(sizeof(T)==8 ? linux_math().gemm64 : linux_math().gemm32);
    if (!f) return false;
    constexpr int row_major=101,normal=111,transpose=112;
    // Match NumPy matmul for column vectors, especially the scalar readout
    // gradient. GEMM and GEMV can accumulate the same dot in different orders.
    if (n==1) {
        using Gemv=void(*)(int,int,I,I,T,const T*,I,const T*,I,T,T*,I);
        auto gemv=reinterpret_cast<Gemv>(sizeof(T)==8 ? linux_math().gemv64 : linux_math().gemv32);
        if (gemv) {
            gemv(row_major,a ? transpose : normal,a?k:m,a?m:k,T(1),x,a?m:k,y,1,T(add),out,1);
            return true;
        }
    }
    f(row_major,a ? transpose : normal,b ? transpose : normal,m,n,k,T(1),x,a?m:k,y,b?k:n,T(add),out,n);
    return true;
}

template<class T>
__attribute__((target("avx2,fma")))
void linux_tanh(T* dst,const T* src,int n,void* symbol) {
    using Vec8f=float __attribute__((vector_size(32)));
    using Vec=std::conditional_t<sizeof(T)==8,Vec4d,Vec8f>;
    const auto fn=reinterpret_cast<Vec(*)(Vec)>(symbol);
    constexpr int lanes=32/sizeof(T);
    int i=0;
    for (;i<=n-lanes;i+=lanes) {
        Vec v;
        std::memcpy(&v,src+i,sizeof(v));
        v=fn(v);
        std::memcpy(dst+i,&v,sizeof(v));
    }
    for (;i<n;++i) dst[i]=std::tanh(src[i]);
}
}  // namespace native
#endif
