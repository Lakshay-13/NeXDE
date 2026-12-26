// CPU L-BFGS two-loop recursion. History stays in the trainer, including
// after checkpoint load. Matrix-free products have no history-sized scratch.
namespace native {

template<class T>
T dot(const T* a, const T* b, int count) {
    // Balanced reduction in the same order as the contiguous NumPy sum.
    if (count>128) {
        const int left=(count/2)&~7;
        return dot(a,b,left)+dot(a+left,b ? b+left : nullptr,count-left);
    }
    int i=0;
    T sum=0;
    if (count>=8) {
        T lanes[8]={};
        for (;i<=count-8;i+=8)
            for (int j=0;j<8;++j) lanes[j]+=b ? a[i+j]*b[i+j] : a[i+j];
        sum=((lanes[0]+lanes[1])+(lanes[2]+lanes[3]))+((lanes[4]+lanes[5])+(lanes[6]+lanes[7]));
    }
    for (;i<count;++i) sum+=b ? a[i]*b[i] : a[i];
    return sum;
}

template<class T>
PyObject* direction(Buffer& dst,PyObject* history,int block) {
    const int length=count(history,1,65536);
    const char dtype=sizeof(T)==8 ? 'd' : 'f';
    require(dst.has_type(dtype,sizeof(T),alignof(T)) && dst.view.ndim==1
            && dst.view.shape[0]>0 && dst.view.shape[0]<=std::numeric_limits<int>::max());
    const int n=int(dst.view.shape[0]);
    struct Pair { Buffer s,y; T rho,alpha; };
    std::deque<Pair> pairs(length);
    for (int k=0;k<length;++k) {
        auto& pair=pairs[k];
        PyObject *s,*y;
        double rho;
        require(PyArg_ParseTuple(PyTuple_GET_ITEM(history,k),"OOd",&s,&y,&rho));
        require(pair.s.get(s) && pair.y.get(y));
        for (auto* b : {&pair.s,&pair.y})
            require(b->has_type(dtype,sizeof(T),alignof(T)) && b->has_shape(dst) && !b->overlaps(dst));
        pair.rho=T(rho);
    }
    auto* d=dst.data<T>();
    // NumPy before 2.3 reduces chunks of getbufsize() elements independently.
    // Keep its inter-block rounding when the line search needs a long vector.
    const auto product = [n,block](const T* x,const T* y) {
        if (block>=n) return dot(x,y,n);
        T result=0;
        for (int i=0;i<n;) {
            const int size=std::min(block,n-i);
            result+=dot(x+i,y+i,size);
            i+=size;
        }
        return result;
    };
    Py_BEGIN_ALLOW_THREADS
    for (int k=length-1;k>=0;--k) {
        auto& pair=pairs[k];
        pair.alpha=product(pair.s.template data<T>(),d)*pair.rho;
        const T* y=pair.y.template data<T>();
        for (int i=0;i<n;++i) d[i]-=pair.alpha*y[i];
    }
    const T* last=pairs.back().y.template data<T>();
    const T scale=pairs.back().rho*product(last,last);
    for (int i=0;i<n;++i) d[i]/=scale;
    for (auto& pair:pairs) {
        const T adjustment=pair.alpha-pair.rho*product(pair.y.template data<T>(),d);
        const T* s=pair.s.template data<T>();
        for (int i=0;i<n;++i) d[i]+=s[i]*adjustment;
    }
    for (int i=0;i<n;++i) d[i]=-d[i];
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

PyObject* direction_python(PyObject*, PyObject* args) {
    PyObject *out,*history;
    int block=std::numeric_limits<int>::max();
    if (!PyArg_ParseTuple(args,"OO|i",&out,&history,&block)) return nullptr;
    if (block<1) {
        PyErr_SetString(PyExc_ValueError,"L-BFGS reduction block must be positive");
        return nullptr;
    }
    Buffer dst;
    if (!dst.get(out,true)) return nullptr;
    try {
        return dst.view.itemsize==8 ? direction<double>(dst,history,block) : direction<float>(dst,history,block);
    } catch (Invalid&) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,"incompatible native L-BFGS history");
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
    return nullptr;
}

}  // namespace native
