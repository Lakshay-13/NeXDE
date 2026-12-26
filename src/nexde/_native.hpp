// Included in _cpu_jets.cpp so graph execution shares the checked buffers,
// SIMD derivative stencils and platform kernels used by the array backend.
namespace native {

template<class T> T dot(const T*,const T*,int);

enum Op { Fixed, Field, Coefficient, Add, Sub, Mul, Div, Neg, Pow, Sin, Cos, Exp, Log, Tanh };

struct Instruction {
    int op, left, right;
    double exponent;
};

struct Invalid {};
inline void require(bool condition) {
    if (!condition) throw Invalid{};
}

inline int integer(PyObject* obj, int low, int high) {
    require(PyLong_Check(obj));
    const long n = PyLong_AsLong(obj);
    require(!PyErr_Occurred() && n >= low && n <= high);
    return int(n);
}

inline int count(PyObject* seq, int low, int high) {
    require(PyTuple_Check(seq));
    const auto n = PyTuple_GET_SIZE(seq);
    require(n >= low && n <= high);
    return int(n);
}

template<class T>
T* matrix(Buffer& b, PyObject* array, int columns, bool write=false) {
    require(b.get(array, write));
    require(b.has_type(sizeof(T)==8 ? 'd' : 'f', sizeof(T), alignof(T)));
    require(b.view.ndim == 2 && b.view.shape[1] == columns && b.view.shape[0] >= 0
            && b.view.shape[0] <= std::numeric_limits<int>::max()/columns
            && b.view.len == b.view.shape[0]*columns*Py_ssize_t(sizeof(T)));
    return b.data<T>();
}

template<class T>
struct Objective {
    int start, end, weight_row;
    T weight;
    Buffer storage;
    const T* data;
    std::vector<Instruction> code;

    void bind(PyObject* spec, int rows, int fields, int coefficients, const Buffer& state) {
        PyObject *nodes, *array;
        double scale;
        int weighted;
        require(PyArg_ParseTuple(spec, "iidpOO", &start, &end, &scale, &weighted, &nodes, &array));
        require(start >= 0 && end > start && end <= rows);
        weight = T(scale);
        data = matrix<T>(storage, array, end-start);
        require(!storage.overlaps(state));
        const int constants = int(storage.view.shape[0]) - weighted;
        require(constants >= 0);
        weight_row = weighted ? constants : -1;
        const int length = count(nodes, 1, 512);
        for (int i=0; i<length; ++i) {
            Instruction a{};
            require(PyArg_ParseTuple(PyTuple_GET_ITEM(nodes,i), "iiid", &a.op, &a.left, &a.right, &a.exponent));
            require(a.op >= Fixed && a.op <= Tanh);
            const int bound = a.op==Fixed ? constants : a.op==Field ? fields :
                              a.op==Coefficient ? coefficients : i;
            require(a.left >= 0 && a.left < bound);
            if (a.op>=Add && a.op<=Div) require(a.right >= 0 && a.right < i);
            else a.right = 0;
            code.push_back(a);
        }
    }

    // Evaluate a whole vector for each instruction. Common subexpressions share
    // one value slot, so their adjoints have to accumulate before propagation.
    T evaluate(int base, int rows, int width, const T* jet, T* adjoint,
               const T* coeff, T* coeff_bar, T* values, T* bars) const {
        const int begin = std::max(start,base);
        const int n = std::min(end,base+rows)-begin;
        if (n<=0) return 0;
        const auto column = [&](int slot) {
            return ((slot/width)*rows+begin-base)*width + slot%width;
        };
        const auto constant = [&](int index) { return data + index*(end-start)+(begin-start); };
        const int size = int(code.size());
        std::fill_n(bars, n*size, T(0));
        for (int k=0;k<size;k++) {
            const auto& op=code[k];
            T* z=values+k*n;
            if (op.op==Fixed) {
                std::copy_n(constant(op.left),n,z);
            } else if (op.op==Field) {
                const T* src=jet+column(op.left);
                for (int i=0;i<n;++i) z[i]=src[i*width];
            } else if (op.op==Coefficient) {
                std::fill_n(z,n,coeff[op.left]);
            } else {
                const T *x=values+op.left*n, *y=values+op.right*n;
                switch (op.op) {
                case Add: for (int i=0;i<n;++i) z[i]=x[i]+y[i]; break;
                case Sub: for (int i=0;i<n;++i) z[i]=x[i]-y[i]; break;
                case Mul: for (int i=0;i<n;++i) z[i]=x[i]*y[i]; break;
                case Div: for (int i=0;i<n;++i) z[i]=x[i]/y[i]; break;
                case Neg: for (int i=0;i<n;++i) z[i]=-x[i]; break;
                case Pow: for (int i=0;i<n;++i) z[i]=std::pow(x[i],T(op.exponent)); break;
                case Sin: for (int i=0;i<n;++i) z[i]=std::sin(x[i]); break;
                case Cos: for (int i=0;i<n;++i) z[i]=std::cos(x[i]); break;
                case Exp: for (int i=0;i<n;++i) z[i]=std::exp(x[i]); break;
                case Log: for (int i=0;i<n;++i) z[i]=std::log(x[i]); break;
                case Tanh:for (int i=0;i<n;++i) z[i]=std::tanh(x[i]); break;
                }
            }
        }
        const T* r=values+(size-1)*n;
        T* seed=bars+(size-1)*n;
        const T* weights=weight_row<0 ? nullptr : constant(weight_row);
        T loss=0;
        if (weights) {
            for (int i=0;i<n;++i) {
                loss+=weight*weights[i]*(r[i]*r[i]);
                seed[i]=T(2)*weight*weights[i]*r[i];
            }
        } else {
            loss=weight*(dot(r,r,n)/T(end-start));
            const T factor=T(2)*weight/T(end-start);
            for (int i=0;i<n;++i) seed[i]=r[i]*factor;
        }
        for (int k=size-1;k>=0;--k) {
            const auto& op=code[k];
            const T *dz=bars+k*n, *z=values+k*n;
            if (op.op==Field) {
                T* out=adjoint+column(op.left);
                for (int i=0;i<n;++i) out[i*width]+=dz[i];
            } else if (op.op==Coefficient) {
                for (int i=0;i<n;++i) coeff_bar[op.left]+=dz[i];
            } else if (op.op!=Fixed) {
                const T *x=values+op.left*n, *y=values+op.right*n;
                T *dx=bars+op.left*n, *dy=bars+op.right*n;
                const T power=T(op.exponent);
                switch (op.op) {
                case Add: for (int i=0;i<n;++i) {dx[i]+=dz[i];dy[i]+=dz[i];} break;
                case Sub: for (int i=0;i<n;++i) {dx[i]+=dz[i];dy[i]-=dz[i];} break;
                case Mul: for (int i=0;i<n;++i) {dx[i]+=dz[i]*y[i];dy[i]+=dz[i]*x[i];} break;
                case Div: for (int i=0;i<n;++i) {dx[i]+=dz[i]*(T(1)/y[i]);dy[i]-=dz[i]*(z[i]/y[i]);} break;
                case Neg: for (int i=0;i<n;++i) dx[i]-=dz[i];break;
                case Pow: if (power!=0) for (int i=0;i<n;++i) dx[i]+=dz[i]*power*std::pow(x[i],power-1);break;
                case Sin: for (int i=0;i<n;++i) dx[i]+=dz[i]*std::cos(x[i]);break;
                case Cos: for (int i=0;i<n;++i) dx[i]-=dz[i]*std::sin(x[i]);break;
                case Exp: for (int i=0;i<n;++i) dx[i]+=dz[i]*z[i];break;
                case Log: for (int i=0;i<n;++i) dx[i]+=dz[i]/x[i];break;
                case Tanh:for (int i=0;i<n;++i) dx[i]+=dz[i]*(1-z[i]*z[i]);break;
                }
            }
        }
        return loss;
    }
};

// Row-major (m x k) @ (k x n). The same layout is used by the reverse
// products, with no packed/transposed copies of the trainable matrices.
template<bool A, bool B, class T>
void product(int m,int n,int k,const T* __restrict x,const T* __restrict y,
             T* __restrict result,bool accumulate=false) {
#ifdef NEXDE_APPLE_GEMM
    if (__builtin_available(macOS 13.3, *)) {
        constexpr auto a=A ? CblasTrans : CblasNoTrans;
        constexpr auto b=B ? CblasTrans : CblasNoTrans;
        if constexpr (std::is_same_v<T,double>)
            cblas_dgemm(CblasRowMajor,a,b,m,n,k,1.,x,A?m:k,y,B?k:n,accumulate?1.:0.,result,n);
        else
            cblas_sgemm(CblasRowMajor,a,b,m,n,k,1.f,x,A?m:k,y,B?k:n,accumulate?1.f:0.f,result,n);
        return;
    }
#elif defined(NEXDE_GLIBC_VEC)
    if (linux_gemm(A,B,m,n,k,x,y,result,accumulate)) return;
#endif
    if (!accumulate) std::fill_n(result,m*n,T(0));
    for (int i=0;i<m;++i) {
        for (int l=0;l<k;++l) {
            T value=x[A ? l*m+i : i*k+l];
            for (int j=0;j<n;++j) result[i*n+j]+=value*y[B ? j*k+l : l*n+j];
        }
    }
}

template<class T>
void activate(T* dst,const T* src,int size) {
#if defined(__APPLE__) && defined(__aarch64__)
    if constexpr (std::is_same_v<T,double>) vvtanh(dst,src,&size);
    else vvtanhf(dst,src,&size);
#else
#ifdef NEXDE_GLIBC_VEC
    auto* symbol=sizeof(T)==8 ? linux_math().tanh64 : linux_math().tanh32;
    if (symbol) return linux_tanh(dst,src,size,symbol);
#endif
    for (int i=0;i<size;++i) dst[i]=std::tanh(src[i]);
#endif
}

// Release Python during numerical work. Ordered evaluations can use the
// original NumPy tanh primitive where libmvec differs by a few ulps. Even
// that small difference can alter subsequent L-BFGS line-search decisions.
struct Execution {
    PyObject* tanh;
    PyThreadState* saved;

    explicit Execution(PyObject* fn): tanh(fn), saved(PyEval_SaveThread()) {}
    ~Execution() { if (saved) PyEval_RestoreThread(saved); }

    template<class T>
    void activation(T* dst,const T* src,int n) {
        if (tanh==Py_None) return activate(dst,src,n);
        PyEval_RestoreThread(saved);
        saved=nullptr;
        {
            // Python receives an owned copy. No workspace pointer can escape
            // through a retained array, a callback or an exception traceback.
            const auto bytes=Py_ssize_t(n)*sizeof(T);
            auto* value=PyObject_CallFunction(tanh,"y#",reinterpret_cast<const char*>(src),Py_ssize_t(bytes));
            if (!value) throw Invalid{};
            Buffer out;
            bool acquired=out.get(value);
            Py_DECREF(value);
            require(acquired && out.has_type(sizeof(T)==8 ? 'd' : 'f',sizeof(T),alignof(T))
                    && out.view.len==Py_ssize_t(bytes));
            std::memcpy(dst,out.view.buf,bytes);
        }
        saved=PyEval_SaveThread();
    }
};

struct Layer {
    int inputs, width, offset;
    int bias() const { return offset+inputs*width; }
};

template<class T>
struct Group {
    Buffer points;
    int rows, order, first, planes, mask;
    unsigned active=0;
    std::vector<std::pair<int,int>> spans;
    std::vector<int> axes;
    Pairs pairs;
    std::deque<Objective<T>> objectives;

    void bind(PyObject* spec, const std::vector<Layer>& layers, int coefficients, const Buffer& state) {
        PyObject *cloud, *keys, *pairs_obj, *terms;
        require(PyArg_ParseTuple(spec,"OOOiO",&cloud,&keys,&pairs_obj,&order,&terms));
        matrix<T>(points,cloud,layers.front().inputs);
        require(!points.overlaps(state));
        rows=int(points.view.shape[0]);
        require(rows>0);
        first=count(keys,0,63);
        for (int i=0;i<first;++i)
            axes.push_back(integer(PyTuple_GET_ITEM(keys,i),0,layers.front().inputs-1));
        count(pairs_obj,0,63);
        if (first) require(read_pairs(pairs_obj,first,pairs));
        else require(PyTuple_GET_SIZE(pairs_obj)==0);
        planes=1+first+int(pairs.size());
        if (order) {
            require((order==3 || order==4) && first==1 && pairs.size()==1);
            planes=order+1;
        }
        require(planes<=64);
        mask=first && first<=2 && !order ? second_order_mask(pairs) : -1;
        const int length=count(terms,1,65536);
        for (int i=0;i<length;++i) {
            objectives.emplace_back();
            objectives.back().bind(PyTuple_GET_ITEM(terms,i),rows,planes*layers.back().width,coefficients,state);
            if (planes<=32) {
                for (const auto& op: objectives.back().code)
                    if (op.op==Field) active |= 1u << (op.left/layers.back().width);
            }
        }
        // Only project the partials read by at least one residual.
        for (int s=0; s<planes; ++s) {
            if (planes<=32 && !(active & (1u<<s))) continue;
            spans.emplace_back(s,1);
        }
        if (int(spans.size())==planes)
            spans.assign(1,{0,planes});
    }
};

template<class T>
struct Tape {
    std::vector<T> linear, output, slope, value;
    void prepare(int size, int planes, bool readout) {
        linear.resize(size*planes);
        if (readout) return;
        output.resize(size*planes);
        slope.resize(size);
        value.resize(size);
    }
};

// Each execution has its own scratch space, reused across groups, tiles and
// optimizer steps. No borrowed model pointer is retained across Python calls.
template<class T>
struct Workspace {
    std::vector<Tape<T>> tape;
    std::vector<T> bars, linear_bar, values, adjoints, slopes, slope_bar, partial;
    int tile;

    void prepare(const std::vector<Layer>& layers,const std::deque<Group<T>>& groups,bool ordered) {
        int planes=1,rows=1,width=1,nodes=1;
        for (auto& group:groups) {
            planes=std::max(planes,group.planes);
            rows=std::max(rows,group.rows);
            for (auto& eq:group.objectives) nodes=std::max(nodes,int(eq.code.size()));
        }
        for (auto& layer:layers) width=std::max(width,layer.width);
        tile=std::min(rows,std::max(1,std::min(2048,262144/(planes*width))));
        if (ordered && rows<=1048576/(planes*width)) tile=rows;
        tape.resize(layers.size());
        for (std::size_t i=0;i<layers.size();++i)
            tape[i].prepare(tile*layers[i].width,planes,i+1==layers.size());
        bars.resize(tile*planes*width);
        linear_bar.resize(bars.size());
        values.resize(tile*nodes);
        adjoints.resize(values.size());
        slopes.resize(planes*layers.front().width);
        slope_bar.resize(slopes.size());
        partial.resize(layers.back().bias()-layers.back().offset);
    }

    template<bool Reverse>
    void hidden(Tape<T>& t,const Group<T>& g,int size) {
        T* out=Reverse ? linear_bar.data() : t.output.data();
        if (!g.first) {
            if constexpr (Reverse) {
                for (int i=0;i<size;++i) out[i]=bars[i]*(1-t.value[i]*t.value[i]);
            } else std::copy_n(t.value.data(),size,out);
        } else if (g.order==3) {
            univariate<T,3,Reverse>(t.linear.data(),t.value.data(),bars.data(),out,size);
        } else if (g.order==4) {
            univariate<T,4,Reverse>(t.linear.data(),t.value.data(),bars.data(),out,size);
        } else {
            apply_stencil(t.linear.data(),t.value.data(),t.slope.data(),
                          Reverse ? static_cast<const T*>(bars.data()) : nullptr,out,size,g.first,g.pairs,Reverse);
        }
    }

    void forward(const std::vector<Layer>& layers,const Group<T>& g,
                 const T* x, const T* p, int n, Execution& run) {
        for (int l=0;l<int(layers.size());++l) {
            auto& t=tape[l];
            const auto& layer=layers[l];
            const int w=layer.width,k=layer.inputs,size=n*w;
            auto* z=t.linear.data();
            auto* weights=p+layer.offset;
            bool readout=l+1==int(layers.size());
            if (readout) {
                for (auto [a,b]:g.spans)
                    product<false,false>(b*n,w,k,tape[l-1].output.data()+a*n*k,weights,z+a*n*w);
            } else product<false,false>(l==0 ? n : n*g.planes,w,k,l==0 ? x : tape[l-1].output.data(),weights,z);
            if (!readout || g.planes>32 || (g.active&1))
                for (int i=0;i<n;++i)
                    for (int j=0;j<w;++j) z[i*w+j]+=p[layer.bias()+j];
            if (readout) break;
            const bool coordinate=l==0 && g.mask>=0;
            run.activation(coordinate ? t.output.data() : t.value.data(),z,size);
            if (l==0 && g.first) {
                for (int i=0;i<g.first;++i)
                    std::copy_n(weights+g.axes[i]*w,w,slopes.data()+i*w);
                if (g.mask>=0) {
                    coordinate_stencil(g.first,g.mask,[&](auto first,auto... slots) {
                        push_coordinates<T,decltype(first)::value,decltype(slots)::value...>(
                            t.output.data(),slopes.data(),size,w);
                    });
                    continue;
                }
                for (int i=0;i<g.first;++i)
                    for (int row=0;row<n;++row)
                        std::copy_n(slopes.data()+i*w,w,z+(i+1)*size+row*w);
                std::fill(z+(1+g.first)*size,z+g.planes*size,T(0));
            }
            // A final hidden layer only needs to materialize activations
            // consumed by the readout. Its reverse pass uses the affine jet.
            if (g.mask>=0 && l+2==int(layers.size())) {
                coordinate_stencil(g.first,g.mask,[&](auto first,auto... slots) {
                    push_fixed<T,decltype(first)::value,(decltype(slots)::value+1)...>(
                        z,t.value.data(),t.slope.data(),t.output.data(),size,g.active);
                });
            } else hidden<false>(t,g,size);
        }
    }

    void reverse(const std::vector<Layer>& layers,const Group<T>& g,
                 const T* x, const T* p, int n, T* grad) {
        for (int l=int(layers.size())-1;l>=0;--l) {
            auto& layer=layers[l];
            auto& t=tape[l];
            const int w=layer.width,k=layer.inputs,size=n*w;
            const T* dz=bars.data();
            const bool readout=l+1==int(layers.size());
            const bool fuse=g.mask>=0 && layers.size()>2 && layers.back().width==1;
            if (!readout) {
                dz=linear_bar.data();
                if (l==0 && g.mask>=0) {
                    coordinate_stencil(g.first,g.mask,[&](auto first,auto... slots){
                        pull_coordinates<T,decltype(first)::value,decltype(slots)::value...>(
                            t.output.data(),slopes.data(),bars.data(),linear_bar.data(),slope_bar.data(),size,w);
                    });
                } else if (fuse && l+2==int(layers.size())) {
                    coordinate_stencil(g.first,g.mask,[&](auto first, auto... slots) {
                        pull_readout<T,decltype(first)::value,(decltype(slots)::value+1)...>(
                            t.linear.data(),t.value.data(),t.slope.data(),bars.data(),
                            p+layers.back().offset,linear_bar.data(),n,w,g.active);
                    });
                } else hidden<true>(t,g,size);
            }
            T* dw=grad+layer.offset;
            T* db=grad+layer.bias();
            if (w==1) {
                std::fill_n(values.data(),n,T(1));
                db[0]+=dot(values.data(),dz,n);
            } else {
                for (int i=0;i<n;++i)
                    for (int j=0;j<w;++j) db[j]+=dz[i*w+j];
            }
            if (readout) {
                for (auto [a,b]:g.spans) {
                    product<true,false>(k,w,n*b,tape[l-1].output.data()+a*n*k,dz+a*n*w,partial.data());
                    for (int q=0;q<k*w;++q) dw[q]+=partial[q];
                }
                if (fuse) continue;
            } else product<true,false>(k,w,l==0 ? n : n*g.planes,l==0 ? x : tape[l-1].output.data(),dz,dw,true);
            if (l) {
                // The readout bar lives in bars. Its product must not overlap it.
                if (dz==bars.data()) {
                    product<false,true>(g.planes*n,k,w,dz,p+layer.offset,linear_bar.data());
                    bars.swap(linear_bar);
                } else product<false,true>(g.planes*n,k,w,dz,p+layer.offset,bars.data());
            } else {
                for (int s=0;s<g.first;++s) {
                    T* row=dw+w*g.axes[s];
                    if (g.mask>=0) {
                        for (int j=0;j<w;++j) row[j]+=slope_bar[s*w+j];
                    } else {
                        for (int i=0;i<n;++i)
                            for (int j=0;j<w;++j) row[j]+=dz[(s+1)*size+i*w+j];
                    }
                }
            }
        }
    }

    T evaluate(const std::vector<Layer>& layers,const std::deque<Group<T>>& groups,
               int coefficients,int count,const T* p,T* grad,T* local,Execution& run) {
        const int width=layers.back().width;
        std::fill_n(grad,count,T(0));
        T loss=0;
        for (auto& group:groups) {
            T group_loss=0;
            std::fill_n(local,count,T(0));
            for (int base=0;base<group.rows;) {
                const int n=std::min(tile,group.rows-base);
                const T* x=group.points.template data<T>()+base*layers.front().inputs;
                forward(layers,group,x,p,n,run);
                std::fill_n(bars.data(),group.planes*n*width,T(0));
                for (auto& eq:group.objectives)
                    group_loss+=eq.evaluate(base,n,width,tape.back().linear.data(),bars.data(),
                                      p+count-coefficients,local+count-coefficients,values.data(),adjoints.data());
                reverse(layers,group,x,p,n,local);
                base+=n;
            }
            loss+=group_loss;
            for (int j=0;j<count;++j) grad[j]+=local[j];
        }
        return loss;
    }
};

// A program may lend scratch storage across calls. Borrow under the GIL, so
// concurrent evaluations of the same objective always use disjoint buffers.
// No Python or model references go into the cache. Recheck all sizes on reuse.
struct Scratch {
    Workspace<float> single;
    Workspace<double> wide;
};
constexpr char scratch_name[]="nexde.scratch";

PyObject* scratch_python(PyObject*, PyObject*) {
    auto* memory=new(std::nothrow) Scratch{};
    if (!memory) return PyErr_NoMemory();
    auto* cap=PyCapsule_New(memory,scratch_name,[](PyObject* obj) {
        delete static_cast<Scratch*>(PyCapsule_GetPointer(obj,scratch_name));
    });
    if (!cap) delete memory;
    return cap;
}

template<class T>
PyObject* execute(PyObject* widths, int coeff, PyObject* programs, PyObject* packed,
                  PyObject* rates, double beta1,double beta2,T eps, Workspace<T>* cached,PyObject* tanh) {
    const int depth=count(widths,3,64)-1;
    std::vector<Layer> layers;
    int input=integer(PyTuple_GET_ITEM(widths,0),1,4096);
    int length=0;
    for (int i=1;i<=depth;++i) {
        int output=integer(PyTuple_GET_ITEM(widths,i),1,4096);
        layers.push_back({input,output,length});
        length+=(input+1)*output;
        input=output;
    }
    require(coeff>=0 && coeff<=65536);
    length+=coeff;
    Buffer state,corrections;
    T* parameters=matrix<T>(state,packed,length,true);
    const T* schedule=matrix<T>(corrections,rates,2);
    int steps=int(corrections.view.shape[0]);
    require(state.view.shape[0]==(steps ? 4 : 2) && (!steps || !state.overlaps(corrections)));
    int num=count(programs,1,65536);
    std::deque<Group<T>> groups(num);
    for (int i=0;i<num;++i)
        groups[i].bind(PyTuple_GET_ITEM(programs,i),layers,coeff,state);
    Workspace<T> workspace{};
    if (cached) std::swap(*cached,workspace);
    workspace.prepare(layers,groups,!steps);
    std::vector<T> local(length);
    T* gradient=parameters+(steps ? 3 : 1)*length;
    T loss=0;
    int done=0;
    {
        Execution run(tanh);
        do {
            loss=workspace.evaluate(layers,groups,coeff,length,parameters,gradient,local.data(),run);
            if (!steps || !std::isfinite(loss)) break;
            T* m=parameters+length;
            T* v=m+length;
            const T a=schedule[2*done], b=schedule[2*done+1];
            for (int i=0;i<length;++i) {
                T g=gradient[i];
                m[i]=T(beta1)*m[i]+T(1.-beta1)*g;
                v[i]=T(beta2)*v[i]+T(1.-beta2)*(g*g);
                parameters[i]-=a*m[i]/(std::sqrt(v[i])/b+eps);
            }
            ++done;
        } while (done<steps);
    }
    if (cached) std::swap(*cached,workspace);
    return Py_BuildValue("di",double(loss),done);
}

PyObject* execute_python(PyObject*,PyObject* args) {
    PyObject *widths,*programs,*packed,*rates,*cache=nullptr,*tanh=Py_None;
    int coeff;
    double b1,b2,epsilon;
    if (!PyArg_ParseTuple(args,"OiOOOddd|OO",&widths,&coeff,&programs,&packed,&rates,&b1,&b2,&epsilon,&cache,&tanh))
        return nullptr;
    try {
        auto* scratch=cache ? static_cast<Scratch*>(PyCapsule_GetPointer(cache,scratch_name)) : nullptr;
        require(!cache || scratch);
        Buffer layout;
        require(layout.get(packed));
        if (layout.view.itemsize==8)
            return execute(widths,coeff,programs,packed,rates,b1,b2,epsilon,scratch ? &scratch->wide : nullptr,tanh);
        return execute(widths,coeff,programs,packed,rates,b1,b2,float(epsilon),scratch ? &scratch->single : nullptr,tanh);
    } catch (Invalid&) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,"invalid native graph or state buffer");
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::length_error&) {
        PyErr_SetString(PyExc_OverflowError,"native workspace is too large");
    }
    return nullptr;
}
} // namespace native
